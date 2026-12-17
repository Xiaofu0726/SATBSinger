#!/usr/bin/env python3
"""Per-voice vocal post-processing (warm EQ / de-harsh) and warm hall choir mixing."""
import argparse
import glob
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, sosfilt


# --- Audio EQ Cookbook Biquad Filters (returns 1x6 SOS section) ---

def _biquad_sos(b0, b1, b2, a0, a1, a2):
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def highpass_sos(fc: float, sr: int, q: float = 0.7071):
    w0 = 2.0 * math.pi * fc / sr
    c, s = math.cos(w0), math.sin(w0)
    alpha = s / (2.0 * q)
    b0 = (1.0 + c) / 2.0
    b1 = -(1.0 + c)
    b2 = (1.0 + c) / 2.0
    a0 = 1.0 + alpha
    a1 = -2.0 * c
    a2 = 1.0 - alpha
    return _biquad_sos(b0, b1, b2, a0, a1, a2)


def lowpass_sos(fc: float, sr: int, q: float = 0.7071):
    w0 = 2.0 * math.pi * fc / sr
    c, s = math.cos(w0), math.sin(w0)
    alpha = s / (2.0 * q)
    b0 = (1.0 - c) / 2.0
    b1 = 1.0 - c
    b2 = (1.0 - c) / 2.0
    a0 = 1.0 + alpha
    a1 = -2.0 * c
    a2 = 1.0 - alpha
    return _biquad_sos(b0, b1, b2, a0, a1, a2)


def peaking_sos(fc: float, gain_db: float, q: float, sr: int):
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    c, s = math.cos(w0), math.sin(w0)
    alpha = s / (2.0 * q)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * c
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * c
    a2 = 1.0 - alpha / A
    return _biquad_sos(b0, b1, b2, a0, a1, a2)


def highshelf_sos(fc: float, gain_db: float, sr: int, slope: float = 0.7):
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    c, s = math.cos(w0), math.sin(w0)
    alpha = s / 2.0 * math.sqrt((A + 1.0 / A) * (1.0 / slope - 1.0) + 2.0)
    t = 2.0 * math.sqrt(A) * alpha
    b0 = A * ((A + 1.0) + (A - 1.0) * c + t)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * c)
    b2 = A * ((A + 1.0) + (A - 1.0) * c - t)
    a0 = (A + 1.0) - (A - 1.0) * c + t
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * c)
    a2 = (A + 1.0) - (A - 1.0) * c - t
    return _biquad_sos(b0, b1, b2, a0, a1, a2)


# Per-voice-group EQ profiles to tame DiffSinger 3.5-8kHz harshness while keeping choir warmth
VOICE_EQ_PROFILES = {
    "S": {
        "hpf": 140.0,
        "peaks": [(4200.0, -3.5, 1.1), (6500.0, -2.0, 1.2)],
        "highshelf": (7500.0, -4.0),
    },
    "A": {
        "hpf": 120.0,
        "peaks": [(4000.0, -2.5, 1.1), (6200.0, -1.5, 1.2)],
        "highshelf": (8000.0, -3.0),
    },
    "T": {
        "hpf": 100.0,
        "peaks": [(3500.0, -2.2, 1.1)],
        "highshelf": (8500.0, -2.5),
    },
    "B": {
        "hpf": 70.0,
        "peaks": [(160.0, +1.0, 0.9), (4500.0, -1.5, 1.1)],
        "highshelf": (9000.0, -2.0),
    },
}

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
    "B": +0.5, "B1": +0.5, "B2": +0.5,
}


def process_voice(wav: np.ndarray, sr: int, voice_code: str, target_active_db: float = -22.0) -> np.ndarray:
    group = voice_code[0].upper()
    prof = VOICE_EQ_PROFILES.get(group, VOICE_EQ_PROFILES["A"])
    x = wav.astype(np.float64)

    sections = [highpass_sos(prof["hpf"], sr)]
    for fc, g_db, q in prof["peaks"]:
        sections.append(peaking_sos(fc, g_db, q, sr))
    hs_fc, hs_db = prof["highshelf"]
    sections.append(highshelf_sos(hs_fc, hs_db, sr))
    sos = np.vstack(sections)

    y = sosfilt(sos, x)
    # Normalize active vocal segments to a uniform target loudness so all voices sit evenly
    active = y[np.abs(y) > 0.008]
    cur_rms = float(np.sqrt(np.mean(active ** 2)) + 1e-12) if len(active) else float(np.sqrt(np.mean(y ** 2)) + 1e-12)
    target_rms = 10.0 ** (target_active_db / 20.0)
    y = y * (target_rms / cur_rms)
    # Gentle soft limiter to round off harsh transients
    peak = float(np.max(np.abs(y)) + 1e-12)
    if peak > 0.92:
        y = np.tanh(y / 0.92) * 0.92
    return y.astype(np.float32)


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
    out_dir.mkdir(parents=True, exist_ok=True)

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
        out_stem = out_dir / f"{v_code}.wav"
        sf.write(str(out_stem), y, sr)
        processed[v_code] = y
        max_len = max(max_len, len(y))
        print(f"[{v_code}] Saved -> {out_stem}")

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

    mix_path = out_dir / "SATB_mix.wav"
    sf.write(str(mix_path), out_mix.astype(np.float32), sr)
    print(f"Saved -> {mix_path}")


if __name__ == "__main__":
    main()
