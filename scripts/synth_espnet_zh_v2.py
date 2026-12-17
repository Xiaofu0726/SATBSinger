"""Synthesize SATB choir audio using the zh_v2 ESPnet M4Singer voice pack."""
import argparse
import json
import os
import sys
import numpy as np
import soundfile as sf
import torch
import yaml
import scipy.signal
import scipy.signal.windows
if not hasattr(scipy.signal, "kaiser"):
    scipy.signal.kaiser = scipy.signal.windows.kaiser
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

# PyTorch 2.6+ defaults torch.load(..., weights_only=True), which breaks legacy ESPnet/PWG checkpoints
_orig_torch_load = torch.load
def _compat_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _compat_torch_load

# M4Singer standard Mandarin pinyin -> (initial, final) phoneme mapping
# Matches token_list in m4singer_svs_xiaoice/config.yaml
INITIALS = [
    "zh", "ch", "sh",
    "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x", "r", "z", "c", "s",
]

ZERO_INITIAL_MAP = {
    "a": "a", "o": "o", "e": "e", "er": "er",
    "ai": "ai", "ei": "ei", "ao": "ao", "ou": "ou",
    "an": "an", "en": "en", "ang": "ang", "eng": "eng",
    "yi": "i", "ya": "ia", "ye": "ie", "yao": "iao", "you": "iou",
    "yan": "ian", "yin": "in", "yang": "iang", "ying": "ing", "yong": "iong",
    "wu": "u", "wa": "ua", "wo": "uo", "wai": "uai", "wei": "uei",
    "wan": "uan", "wen": "uen", "wang": "uang", "weng": "eng",
    "yu": "v", "yue": "ve", "yuan": "van", "yun": "vn",
}

FINAL_NORM = {
    "ui": "uei",
    "iu": "iou",
    "un": "uen",
    "ü": "v",
    "üe": "ve",
    "üan": "van",
    "ün": "vn",
    "ue": "ve",
}


def pinyin_to_m4_phns(py: str, valid_tokens: set) -> list[str]:
    p = (py or "").strip().lower().replace("v", "v")
    if not p or p in ("-", "<sp>", "sp", "pau"):
        return ["<SP>"]
    if p in ZERO_INITIAL_MAP:
        f = ZERO_INITIAL_MAP[p]
        return [f if f in valid_tokens else "a"]

    init = ""
    rest = p
    for cand in INITIALS:
        if p.startswith(cand):
            init = cand
            rest = p[len(cand):]
            break

    # Handle j/q/x + u -> v
    if init in ("j", "q", "x"):
        if rest == "u":
            rest = "v"
        elif rest == "ue":
            rest = "ve"
        elif rest == "uan":
            rest = "van"
        elif rest == "un":
            rest = "vn"

    rest = FINAL_NORM.get(rest, rest)
    if not rest:
        rest = "i"

    phns = []
    if init and init in valid_tokens:
        phns.append(init)
    if rest in valid_tokens:
        phns.append(rest)
    else:
        # fallback to closest vowel
        for v in ("a", "o", "e", "i", "u", "v"):
            if v in rest and v in valid_tokens:
                phns.append(v)
                break
        if not phns:
            phns.append("a")
    return phns


def resolve_voice_cfg(voices_cfg: dict, voice_key: str) -> dict:
    if voice_key in voices_cfg:
        return voices_cfg[voice_key]
    base = voice_key[0].upper()
    if base in voices_cfg:
        return voices_cfg[base]
    raise KeyError(f"Voice '{voice_key}' not found in config")


def build_score_dict(notes: list[dict], bpm: float, valid_tokens: set, total_sec: float, pad_start: float, pad_end: float):
    """Convert SATBSinger notes into ESPnet SVSPreprocessor input with exact phoneme timing."""
    seq = []
    lab_timeseq = []
    all_phns = []
    cur_t = 0.0
    last_vowel = "a"

    for n in notes:
        st = float(n["start_sec"]) + pad_start
        et = float(n["end_sec"]) + pad_start
        if et <= st + 0.01:
            continue
        if st > cur_t + 0.02:
            seq.append((cur_t, st, "<SP>", 0, "<SP>"))
            lab_timeseq.append((cur_t, st))
            all_phns.append("<SP>")
        midi = int(n["midi"])
        is_slur = bool(n.get("is_slur", False)) or str(n.get("pinyin", "")).strip() == "-"
        if is_slur:
            phns = [last_vowel]
            lyric = "—"  # ESPnet SVSPreprocessor checks syb == "—" for slur=1
        else:
            phns = pinyin_to_m4_phns(str(n.get("pinyin", "")), valid_tokens)
            last_vowel = phns[-1] if phns[-1] != "<SP>" else last_vowel
            lyric = n.get("hanzi", "a") or "a"
        seq.append((st, et, lyric, midi, "_".join(phns)))
        dur = et - st
        if len(phns) == 1:
            lab_timeseq.append((st, et))
            all_phns.append(phns[0])
        else:
            # Initial consonant gets ~80ms (capped at 28% of note duration), vowel gets the rest
            c_dur = min(0.08, dur * 0.28)
            mid_t = st + c_dur
            lab_timeseq.append((st, mid_t))
            lab_timeseq.append((mid_t, et))
            all_phns.extend(phns)
        cur_t = et

    end_target = max(total_sec + pad_start + pad_end, cur_t + pad_end)
    if end_target > cur_t + 0.02:
        seq.append((cur_t, end_target, "<SP>", 0, "<SP>"))
        lab_timeseq.append((cur_t, end_target))
        all_phns.append("<SP>")

    return {
        "score": (int(round(bpm)), seq),
        "label": (lab_timeseq, all_phns),
    }


def compress_vocal(w: np.ndarray, sr: int = 44100, threshold_db: float = -18.0, ratio: float = 2.5) -> np.ndarray:
    w = np.asarray(w, dtype=np.float32)
    rms = np.sqrt(np.mean(w ** 2)) + 1e-8
    norm = w / rms * 0.10
    win = max(1, int(sr * 0.025))
    env = np.sqrt(gaussian_filter1d(norm ** 2, sigma=win) + 1e-12)
    env_db = 20.0 * np.log10(env + 1e-8)
    over_db = np.maximum(env_db - threshold_db, 0.0)
    gain_db = -over_db * (1.0 - 1.0 / ratio)
    gain = 10.0 ** (gain_db / 20.0)
    return (norm * gain).astype(np.float32)


def simple_hall_reverb(stereo: np.ndarray, sr: int = 44100, wet: float = 0.22) -> np.ndarray:
    rng = np.random.default_rng(42)
    ir_len = int(sr * 1.5)
    t = np.arange(ir_len, dtype=np.float32) / sr
    decay = np.exp(-t * 3.8)
    ir = np.zeros((ir_len, 2), dtype=np.float32)
    for ch in range(2):
        noise = rng.standard_normal(ir_len).astype(np.float32) * decay
        # Early reflections
        for d_ms, amp in [(18, 0.45), (31, 0.35), (47, 0.28), (68, 0.22)]:
            idx = int(sr * (d_ms + ch * 3) / 1000.0)
            if idx < ir_len:
                noise[idx] += amp
        noise = gaussian_filter1d(noise, sigma=1.2)
        ir[:, ch] = noise / (np.sqrt(np.sum(noise ** 2)) + 1e-8)

    out = np.zeros((len(stereo) + ir_len - 1, 2), dtype=np.float32)
    n_fft = 1 << int(np.ceil(np.log2(len(out))))
    for ch in range(2):
        dry_f = np.fft.rfft(stereo[:, ch], n=n_fft)
        ir_f = np.fft.rfft(ir[:, ch], n=n_fft)
        conv = np.fft.irfft(dry_f * ir_f, n=n_fft)[:len(out)]
        out[:len(stereo), ch] += stereo[:, ch] * (1.0 - wet)
        out[:, ch] += conv * wet
    peak = np.max(np.abs(out)) + 1e-8
    if peak > 0.92:
        out = out * (0.92 / peak)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline", required=True)
    ap.add_argument("--config", default=r"D:\Codes\SATBSinger\configs\voices\zh_v2.yaml")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vocoder-tag", default="csmsc_hifigan.v1")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.timeline, "r", encoding="utf-8") as f:
        tl = json.load(f)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    models_root = cfg["models_root"]
    target_sr = int(cfg.get("sample_rate", 44100))
    pad_start = float(cfg.get("pad_start_sec", 0.25))
    pad_end = float(cfg.get("pad_end_sec", 0.5))
    bpm = float(tl.get("bpm", 100.0))
    total_sec = float(tl.get("total_seconds", 20.5))

    # Load M4Singer ESPnet2 model + ParallelWaveGAN vocoder once
    v_any = next(iter(cfg["voices"].values()))
    model_dir = os.path.join(models_root, v_any["model_dir_rel"])
    ckpt_path = os.path.join(models_root, v_any["checkpoint_rel"])
    cfg_path = os.path.join(models_root, v_any["config_rel"])

    with open(cfg_path, "r", encoding="utf-8") as f:
        m4_cfg = yaml.safe_load(f)
    valid_tokens = set(m4_cfg["token_list"])
    m4_sr = int(m4_cfg.get("fs", 24000))

    # Fix relative stats paths by temporarily chdir to model_dir when loading
    old_cwd = os.getcwd()
    os.chdir(model_dir)
    try:
        from espnet2.bin.svs_inference import SingingGenerate
        from parallel_wavegan.utils import download_pretrained_model, load_model

        print(f"Downloading/loading vocoder {args.vocoder_tag}...", flush=True)
        voc_ckpt = download_pretrained_model(args.vocoder_tag)
        voc_cfg = os.path.join(os.path.dirname(voc_ckpt), "config.yml")
        print(f"Vocoder loaded: {voc_ckpt}", flush=True)

        svs = SingingGenerate(
            train_config=cfg_path,
            model_file=ckpt_path,
            vocoder_checkpoint=voc_ckpt,
            vocoder_config=voc_cfg,
            device="cpu",
        )
    finally:
        os.chdir(old_cwd)

    target_samples = int(round((pad_start + total_sec + pad_end) * target_sr))
    wavs = {}

    for v_key, v_data in tl["voices"].items():
        vcfg = resolve_voice_cfg(cfg["voices"], v_key)
        sid = int(vcfg["speaker_id"])
        spk_name = vcfg["speaker"]
        notes = v_data["notes"]
        score = build_score_dict(notes, bpm, valid_tokens, total_sec, pad_start, pad_end)
        print(f"[{v_key}] Synthesizing with {spk_name} (sid={sid}, {len(notes)} notes)...", flush=True)

        with torch.no_grad():
            out = svs(score, sids=np.array([sid], dtype=np.int64))
        wav_24k = out["wav"].cpu().numpy().astype(np.float32)

        # Resample 24000 -> 44100 (gcd(24000, 44100) = 300 -> up=147, down=80)
        wav_44k = resample_poly(wav_24k, 147, 80).astype(np.float32)

        # Align length cleanly to target_samples
        if len(wav_44k) < target_samples:
            wav_44k = np.pad(wav_44k, (0, target_samples - len(wav_44k)))
        else:
            wav_44k = wav_44k[:target_samples]

        peak = np.max(np.abs(wav_44k)) + 1e-8
        if peak > 0.95:
            wav_44k = wav_44k * (0.95 / peak)

        out_path = os.path.join(args.out_dir, f"{v_key}_{vcfg['tag']}_dry.wav")
        sf.write(out_path, wav_44k, target_sr)
        print(f"[{v_key}] Saved {out_path} ({len(wav_44k)/target_sr:.2f}s)", flush=True)
        wavs[v_key] = wav_44k

    # Mix dry + hall reverb with exact same logic as SATBSinger
    max_len = max(len(w) for w in wavs.values())
    dry_mix = np.zeros((max_len, 2), dtype=np.float32)
    use_compress = bool(cfg.get("vocal_compress", True))
    comp_thresh = float(cfg.get("compress_threshold_db", -18.0))
    comp_ratio = float(cfg.get("compress_ratio", 2.5))
    reverb_wet = float(cfg.get("reverb_wet", 0.22))

    for v_key, w in wavs.items():
        vcfg = resolve_voice_cfg(cfg["voices"], v_key)
        if len(w) < max_len:
            w = np.pad(w, (0, max_len - len(w)))
        if use_compress:
            w = compress_vocal(w, target_sr, threshold_db=comp_thresh, ratio=comp_ratio)
        rms = np.sqrt(np.mean(w ** 2)) + 1e-8
        w = w * (0.10 / rms) * float(vcfg.get("gain", 1.0))
        pan = float(vcfg.get("pan", 0.0))
        dry_mix[:, 0] += w * np.cos((pan + 1.0) * np.pi / 4.0)
        dry_mix[:, 1] += w * np.sin((pan + 1.0) * np.pi / 4.0)

    peak = np.max(np.abs(dry_mix)) + 1e-8
    if peak > 0.92:
        dry_mix = dry_mix * (0.92 / peak)

    dry_path = os.path.join(args.out_dir, "SATB_dry_mix.wav")
    sf.write(dry_path, dry_mix, target_sr)
    print(f"Saved {dry_path}", flush=True)

    rev_mix = simple_hall_reverb(dry_mix, target_sr, wet=reverb_wet)
    rev_path = os.path.join(args.out_dir, "SATB_hall_reverb_mix.wav")
    sf.write(rev_path, rev_mix, target_sr)
    print(f"Saved {rev_path}", flush=True)


if __name__ == "__main__":
    main()
