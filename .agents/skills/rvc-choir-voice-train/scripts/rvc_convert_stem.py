"""Convert a DiffSinger dry vocal stem using a trained Mandarin RVC v2 model (GPU or CPU).

Aligns exact sample rate (44100 Hz) and sample length to the input stem, applies a gentle
rest noise gate from the source envelope, and writes a drop-in *_dry.wav for postprocess_choir.py.
"""
import argparse
import math
import os
import sys
import tempfile
import time
import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

_orig_load = torch.load
def _compat_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load(*args, **kwargs)
torch.load = _compat_load


def infer_via_rvc_webui(input_wav: str, model_pth: str, index_path: str, device: str,
                        f0up_key: int, index_rate: float, filter_radius: int,
                        rms_mix_rate: float, protect: float, rvc_root: str):
    """Run fast GPU/CPU inference directly via RVC WebUI's VC module."""
    sys.path.insert(0, rvc_root)
    old_cwd = os.getcwd()
    os.chdir(rvc_root)
    try:
        os.environ["weight_root"] = os.path.dirname(model_pth)
        os.environ["index_root"] = os.path.dirname(index_path) if index_path else ""
        os.environ["outside_index_root"] = ""
        os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
        os.environ.setdefault("RVC_CUDA_GRAPH", "0")
        os.environ.setdefault("rmvpe_root", os.path.join(rvc_root, "assets", "rmvpe"))
        from configs.config import Config
        from infer.vc.modules import VC

        cfg = Config()
        if device.startswith("cuda") and torch.cuda.is_available():
            cfg.device = device
            cfg.is_half = True
            # Keep chunk length modest on <=10GB GPUs so HuBERT/RMVPE never spills into shared RAM
            gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if gpu_mem_gb <= 10.5:
                cfg.x_pad = 1
                cfg.x_query = 5
                cfg.x_center = 18
                cfg.x_max = 22
        else:
            cfg.device = "cpu"
            cfg.is_half = False
        vc = VC(cfg)
        vc.get_vc(os.path.basename(model_pth))

        wav_in, in_sr = sf.read(input_wav, dtype="float32")
        if wav_in.ndim > 1:
            wav_in = wav_in.mean(axis=1)
        chunk_sec = 25.0
        overlap_sec = 0.5
        if len(wav_in) <= int((chunk_sec + 3.0) * in_sr):
            status, result = vc.vc_single(
                0, input_wav, f0up_key, "rmvpe",
                index_path or "", index_rate, 0, rms_mix_rate, protect,
            )
            if result is None or result[1] is None:
                raise RuntimeError(status)
            tgt_sr, audio_opt = result
            y = audio_opt.astype(np.float32) / 32768.0
            return y, int(tgt_sr)

        # Split long stems at quietest points (~25s chunks) so RMVPE never runs on full 4-min audio
        step = int(chunk_sec * in_sr)
        search = int(3.0 * in_sr)
        ov = int(overlap_sec * in_sr)
        win = max(1, int(0.05 * in_sr))
        cuts = [0]
        pos = step
        while pos + int(5.0 * in_sr) < len(wav_in):
            lo = max(cuts[-1] + int(8.0 * in_sr), pos - search)
            hi = min(len(wav_in) - int(2.0 * in_sr), pos + search)
            seg_abs = np.abs(wav_in[lo:hi])
            # Moving average energy to locate silence/breath boundary
            csum = np.cumsum(np.insert(seg_abs, 0, 0.0))
            energy = (csum[win:] - csum[:-win]) / win
            best = lo + int(np.argmin(energy)) + win // 2
            cuts.append(best)
            pos = best + step
        cuts.append(len(wav_in))

        tgt_sr = None
        out_full = None
        with tempfile.TemporaryDirectory(prefix="rvc_chunks_") as cdir:
            for ci in range(len(cuts) - 1):
                c0, c1 = cuts[ci], cuts[ci + 1]
                s0 = max(0, c0 - ov)
                s1 = min(len(wav_in), c1 + ov)
                cwav = os.path.join(cdir, f"c{ci}.wav")
                sf.write(cwav, wav_in[s0:s1], in_sr)
                status, result = vc.vc_single(
                    0, cwav, f0up_key, "rmvpe",
                    index_path or "", index_rate, 0, rms_mix_rate, protect,
                )
                if result is None or result[1] is None:
                    raise RuntimeError(f"Chunk {ci} failed: {status}")
                cur_sr, audio_opt = result
                seg_y = audio_opt.astype(np.float32) / 32768.0
                if tgt_sr is None:
                    tgt_sr = int(cur_sr)
                    out_len = int(round(len(wav_in) * tgt_sr / in_sr))
                    out_full = np.zeros(out_len, dtype=np.float32)

                # Trim overlap margins and crossfade boundaries
                scale = tgt_sr / in_sr
                pad_l = int(round((c0 - s0) * scale))
                pad_r = int(round((s1 - c1) * scale))
                dst0 = int(round(c0 * scale))
                dst1 = int(round(c1 * scale))
                fade = min(int(0.06 * tgt_sr), pad_l, dst1 - dst0) if ci > 0 else 0
                src0 = max(0, pad_l - fade)
                need = (dst1 - dst0) + fade
                piece = seg_y[src0:src0 + need]
                if len(piece) < need:
                    piece = np.pad(piece, (0, need - len(piece)))
                d_start = max(0, dst0 - fade)
                d_end = min(len(out_full), d_start + len(piece))
                piece = piece[:d_end - d_start]
                if fade > 0 and len(piece) >= fade:
                    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    out_full[d_start:d_start + fade] *= (1.0 - ramp)
                    out_full[d_start:d_start + fade] += piece[:fade] * ramp
                    out_full[d_start + fade:d_end] = piece[fade:]
                else:
                    out_full[d_start:d_end] = piece
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return out_full, int(tgt_sr)
    finally:
        os.chdir(old_cwd)


def infer_via_rvc_python(input_wav: str, tmp_out: str, model_pth: str, index_path: str, device: str,
                         f0up_key: int, index_rate: float, filter_radius: int,
                         rms_mix_rate: float, protect: float):
    from rvc_python.infer import RVCInference

    rvc = RVCInference(device=device)
    rvc.load_model(model_pth)
    rvc.set_params(
        f0method="rmvpe",
        f0up_key=f0up_key,
        index_rate=index_rate if (index_path and os.path.exists(index_path)) else 0.0,
        filter_radius=filter_radius,
        rms_mix_rate=rms_mix_rate,
        protect=protect,
    )
    if index_path and os.path.exists(index_path):
        rvc.models[rvc.current_model]["index"] = index_path
    rvc.infer_file(input_wav, tmp_out)
    y, sr = sf.read(tmp_out, dtype="float32")
    os.remove(tmp_out)
    return y, int(sr)


def main():
    ap = argparse.ArgumentParser(description="RVC v2 timbre conversion for SATBSinger dry stems.")
    ap.add_argument("--input", required=True, help="Source DiffSinger dry stem WAV")
    ap.add_argument("--output", required=True, help="Output converted dry stem WAV")
    ap.add_argument("--model", required=True, help="Path to trained .pth model")
    ap.add_argument("--index", default="", help="Optional path to .index file")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 (fast GPU) or cpu")
    ap.add_argument("--f0up-key", type=int, default=0)
    ap.add_argument("--index-rate", type=float, default=0.45)
    ap.add_argument("--filter-radius", type=int, default=3)
    ap.add_argument("--rms-mix-rate", type=float, default=0.30)
    ap.add_argument("--protect", type=float, default=0.38)
    ap.add_argument("--rvc-root", default=r"D:\Tools\rvc_train\rvc_webui")
    args = ap.parse_args()
    # WebUI's Config parses the process command line again.
    sys.argv = sys.argv[:1]

    ref_wav, ref_sr = sf.read(args.input, dtype="float32")
    if ref_wav.ndim > 1:
        ref_wav = ref_wav.mean(axis=1)
    ref_len = len(ref_wav)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    t0 = time.time()
    try:
        import rvc_python  # noqa: F401
        tmp_out = args.output + ".tmp.wav"
        y, sr = infer_via_rvc_python(
            args.input, tmp_out, args.model, args.index, args.device,
            args.f0up_key, args.index_rate, args.filter_radius, args.rms_mix_rate, args.protect,
        )
    except ImportError:
        y, sr = infer_via_rvc_webui(
            args.input, args.model, args.index, args.device,
            args.f0up_key, args.index_rate, args.filter_radius, args.rms_mix_rate, args.protect, args.rvc_root,
        )

    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != ref_sr:
        g = math.gcd(int(sr), int(ref_sr))
        y = resample_poly(y, ref_sr // g, sr // g).astype(np.float32)

    y = np.pad(y, (0, max(0, ref_len - len(y))))[:ref_len]

    # Gentle rest gate aligned with original dry stem silence
    ref_env = np.sqrt(gaussian_filter1d(ref_wav ** 2, sigma=int(ref_sr * 0.02)) + 1e-12)
    mask = np.clip((ref_env - 0.002) / 0.006, 0.0, 1.0).astype(np.float32)
    y = y * mask

    pk = float(np.max(np.abs(y)) + 1e-8)
    if pk > 0.95:
        y = y * (0.95 / pk)

    sf.write(args.output, y, ref_sr)
    rms = float(np.sqrt(np.mean(y ** 2)))
    print(f"Saved {args.output} ({len(y)/ref_sr:.2f}s, rms={rms:.4f}, peak={np.max(np.abs(y)):.4f}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
