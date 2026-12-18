#!/usr/bin/env python3
"""Per-voice vocal post-processing (warm EQ / de-harsh) and warm hall choir mixing."""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, sosfilt


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from satb_singer.postprocess import highpass_sos, lowpass_sos, process_voice


DEFAULT_PAN = {
    "S": -0.45, "S1": -0.55, "S2": -0.35,
    "A":  0.45, "A1":  0.55, "A2":  0.35,
    "T": -0.18, "T1": -0.22, "T2": -0.10,
    "B":  0.18, "B1":  0.22, "B2":  0.10,
}

# Relative choir balance in dB after Active-RMS normalization
DEFAULT_BALANCE_DB = {
    "S": +1.5, "S1": +1.5, "S2": +1.2,
    "A": -0.5, "A1": -0.5, "A2": -0.5,
    "T": -1.5, "T1": -1.5, "T2": -1.5,
    "B": -2.0, "B1": -2.5, "B2": -2.5,
}


def make_warm_hall_ir(sr: int, rt60: float = 1.8, damp_hz: float = 4200.0) -> np.ndarray:
    """Stereo warm concert hall IR with early reflections and high-frequency damping."""
    rng = np.random.default_rng(42)
    n_samples = int(sr * rt60)
    t = np.arange(n_samples, dtype=np.float64) / sr
    decay = np.exp(-6.9078 * t / rt60)  # -60 dB at rt60

    ir = np.zeros((n_samples, 2), dtype=np.float64)
    for ch in range(2):
        noise = rng.standard_normal(n_samples) * decay
        # High-frequency damping so reverb tail is warm and never sibilant
        noise = sosfilt(lowpass_sos(damp_hz, sr), noise)
        noise = sosfilt(highpass_sos(120.0, sr), noise)
        # Subtle early reflections (18ms - 65ms)
        for delay_ms, amp in [(18 + ch * 3, 0.35), (31 + ch * 4, 0.25), (47 + ch * 5, 0.18), (64 + ch * 3, 0.12)]:
            idx = int(sr * delay_ms / 1000.0)
            if idx < n_samples:
                noise[idx] += amp
        ir[:, ch] = noise

    ir /= (np.sqrt(np.mean(ir ** 2)) * 18.0 + 1e-12)
    return ir


def main():
    ap = argparse.ArgumentParser(description="Per-voice warm EQ post-processing and warm hall choir mix")
    ap.add_argument("--in-dir", required=True, help="Directory containing *_dry.wav stems")
    ap.add_argument("--out-dir", default=None, help="Output directory (defaults to --in-dir)")
    ap.add_argument("--wet", type=float, default=0.0, help="Warm hall reverb wet ratio (default: 0.0, dry warm mix)")
    ap.add_argument("--rt60", type=float, default=1.8, help="Hall reverb decay time in seconds (default: 1.8)")
    ap.add_argument("--damp-hz", type=float, default=4200.0, help="Reverb high-frequency damping cutoff Hz")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir) if args.out_dir else in_dir
    wav_dir = out_dir / "wav"
    mp3_dir = out_dir / "mp3"
    wav_dir.mkdir(parents=True, exist_ok=True)
    mp3_dir.mkdir(parents=True, exist_ok=True)

    dry_files = sorted(
        p for p in in_dir.glob("*_dry.wav")
        if not p.name.startswith("SATB_")
    )
    if not dry_files:
        raise SystemExit(f"No *_dry.wav voice stems found in {in_dir}")

    processed = {}
    sr = None
    max_len = 0
    for p in dry_files:
        v_code = p.name.split("_")[0]
        wav, cur_sr = sf.read(str(p), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        sr = cur_sr
        y = process_voice(wav, sr, v_code)
        out_wav = wav_dir / f"{v_code}.wav"
        out_mp3 = mp3_dir / f"{v_code}.mp3"
        sf.write(str(out_wav), y, sr)
        sf.write(str(out_mp3), y, sr, format="MP3", subtype="MPEG_LAYER_III")
        processed[v_code] = y
        max_len = max(max_len, len(y))
        print(f"[{v_code}] Saved -> {out_wav} & {out_mp3}")

    # Stereo mix of post-processed stems
    stereo = np.zeros((max_len, 2), dtype=np.float64)
    for v_code, y in processed.items():
        pan = DEFAULT_PAN.get(v_code, 0.0)
        gain_db = DEFAULT_BALANCE_DB.get(v_code, 0.0)
        gain = 10.0 ** (gain_db / 20.0)
        angle = (pan + 1.0) * math.pi / 4.0
        g_l = math.cos(angle) * gain
        g_r = math.sin(angle) * gain
        stereo[:len(y), 0] += y * g_l
        stereo[:len(y), 1] += y * g_r

    peak = float(np.max(np.abs(stereo)) + 1e-12)
    stereo = stereo / peak * 0.89

    if args.wet > 0.0:
        ir = make_warm_hall_ir(sr, rt60=args.rt60, damp_hz=args.damp_hz)
        wet_l = fftconvolve(stereo[:, 0], ir[:, 0], mode="full")
        wet_r = fftconvolve(stereo[:, 1], ir[:, 1], mode="full")
        out_len = max(len(stereo), len(wet_l))
        hall = np.zeros((out_len, 2), dtype=np.float64)
        hall[:len(stereo)] += stereo * (1.0 - args.wet)
        hall[:len(wet_l), 0] += wet_l * args.wet
        hall[:len(wet_r), 1] += wet_r * args.wet
        h_peak = float(np.max(np.abs(hall)) + 1e-12)
        out_mix = hall / h_peak * 0.89
    else:
        out_mix = stereo

    mix_wav = wav_dir / "SATB_mix.wav"
    mix_mp3 = mp3_dir / "SATB_mix.mp3"
    mix_f32 = out_mix.astype(np.float32)
    sf.write(str(mix_wav), mix_f32, sr)
    sf.write(str(mix_mp3), mix_f32, sr, format="MP3", subtype="MPEG_LAYER_III")
    print(f"Saved -> {mix_wav} & {mix_mp3}")


if __name__ == "__main__":
    main()
