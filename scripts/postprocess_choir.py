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


# Per-voice-group studio warm EQ profiles (lighter HF attenuation to preserve natural air & RVC clarity)
VOICE_EQ_PROFILES = {
    "S": {
        "hpf": 130.0,
        "lpf": 13500.0,
        "peaks": [(280.0, +1.0, 0.9), (3800.0, -1.8, 1.2), (6200.0, -1.2, 1.2)],
        "highshelf": (8000.0, -1.8),
    },
    "A": {
        "hpf": 110.0,
        "lpf": 13000.0,
        "peaks": [(240.0, +1.2, 0.9), (3600.0, -1.6, 1.2), (6000.0, -1.0, 1.2)],
        "highshelf": (8000.0, -1.5),
    },
    "T": {
        "hpf": 90.0,
        "lpf": 12500.0,
        "peaks": [(200.0, +1.5, 0.9), (3300.0, -1.4, 1.2), (5800.0, -0.8, 1.2)],
        "highshelf": (8200.0, -1.4),
    },
    "B": {
        "hpf": 65.0,
        "lpf": 12000.0,
        "peaks": [(150.0, +2.0, 0.85), (3200.0, -1.2, 1.2), (5500.0, -0.8, 1.2)],
        "highshelf": (8500.0, -1.2),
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
    "B": -2.0, "B1": -2.5, "B2": -2.5,
}


def deess_signal(y: np.ndarray, sr: int, lo_hz: float = 4800.0, hi_hz: float = 9500.0,
                 thresh_db: float = -26.0, ratio: float = 2.6, max_cut_db: float = 4.5) -> np.ndarray:
    """Gentle split-band de-esser to tame digital sibilance and 5-9kHz harshness."""
    sib = sosfilt(np.vstack([highpass_sos(lo_hz, sr), lowpass_sos(hi_hz, sr)]), y)
    # Fast RMS envelope (~10 ms window)
    win = max(1, int(sr * 0.010))
    env = np.sqrt(np.convolve(sib ** 2, np.ones(win) / win, mode="same") + 1e-12)
    env_db = 20.0 * np.log10(env)
    over_db = np.maximum(env_db - thresh_db, 0.0)
    cut_db = np.minimum(over_db * (1.0 - 1.0 / ratio), max_cut_db)
    gain = 10.0 ** (-cut_db / 20.0)
    return (y - sib) + sib * gain


def soft_optical_compress(y: np.ndarray, sr: int, thresh_db: float = -22.0,
                          ratio: float = 2.2, attack_ms: float = 15.0, release_ms: float = 120.0) -> np.ndarray:
    """LA-2A style smooth optical vocal compressor for natural studio cohesion."""
    # Downsample envelope calculation to ~1ms blocks for speed & smoothness
    hop = max(1, int(sr * 0.001))
    n_blocks = (len(y) + hop - 1) // hop
    pad_len = n_blocks * hop - len(y)
    y_pad = np.pad(y, (0, pad_len)) if pad_len > 0 else y
    blk_rms = np.sqrt(np.mean(y_pad.reshape(n_blocks, hop) ** 2, axis=1) + 1e-12)
    atk = math.exp(-1.0 / max(1.0, attack_ms))
    rel = math.exp(-1.0 / max(1.0, release_ms))
    env = np.empty_like(blk_rms)
    cur = blk_rms[0]
    for i, val in enumerate(blk_rms):
        coeff = atk if val > cur else rel
        cur = coeff * cur + (1.0 - coeff) * val
        env[i] = cur
    env_db = 20.0 * np.log10(env + 1e-12)
    over_db = np.maximum(env_db - thresh_db, 0.0)
    gain_db = -over_db * (1.0 - 1.0 / ratio)
    gain_blk = 10.0 ** (gain_db / 20.0)
    gain = np.repeat(gain_blk, hop)[:len(y)]
    return y * gain


def apply_tube_warmth(y: np.ndarray, drive: float = 1.35, bias: float = 0.04) -> np.ndarray:
    """Subtle asymmetric tube-preamp saturation (even harmonics) for warm, organic tone."""
    if drive <= 1.0:
        return y
    shaped = (np.tanh((y + bias) * drive) - math.tanh(bias * drive)) / math.tanh(drive)
    # Remove any tiny DC offset introduced by asymmetry
    return shaped - np.mean(shaped)


def apply_phrase_end_taper(y: np.ndarray, sr: int, silence_thresh_db: float = -42.0,
                           min_gap_ms: float = 120.0, taper_ms: float = 200.0) -> np.ndarray:
    """Apply a smooth cosine fade-out at the end of every vocal phrase (and track end)
    to prevent abrupt cutoffs that sound like shouting then suddenly stopping."""
    hop = max(1, int(sr * 0.005))  # 5ms frame
    n_blk = (len(y) + hop - 1) // hop
    pad = n_blk * hop - len(y)
    yp = np.pad(y, (0, pad)) if pad > 0 else y
    rms = np.sqrt(np.mean(yp.reshape(n_blk, hop) ** 2, axis=1) + 1e-12)
    thresh = 10.0 ** (silence_thresh_db / 20.0)
    voiced = rms > thresh

    min_gap_blk = max(1, int(min_gap_ms / 5.0))
    taper_samples = int(sr * taper_ms / 1000.0)
    out = y.copy()

    # Find phrase endings: voiced block followed by >= min_gap_blk silent blocks (or end of track)
    i = 0
    while i < n_blk:
        if voiced[i]:
            while i < n_blk and voiced[i]:
                i += 1
            end_blk = i  # first silent block (or n_blk)
            # Check how long the following silence is
            j = end_blk
            while j < n_blk and not voiced[j]:
                j += 1
            if (j - end_blk) >= min_gap_blk or j == n_blk:
                end_sample = min(len(out), end_blk * hop)
                start_sample = max(0, end_sample - taper_samples)
                seg_len = end_sample - start_sample
                if seg_len > 16:
                    # Smooth half-cosine taper from 1.0 down to 0.12 (natural breathy release)
                    t = np.linspace(0.0, 1.0, seg_len, dtype=np.float64)
                    curve = 0.12 + 0.88 * 0.5 * (1.0 + np.cos(math.pi * (t ** 1.35)))
                    out[start_sample:end_sample] *= curve
            i = j
        else:
            i += 1
    return out


def process_voice(wav: np.ndarray, sr: int, voice_code: str, target_active_db: float = -22.0) -> np.ndarray:
    group = voice_code[0].upper()
    prof = VOICE_EQ_PROFILES.get(group, VOICE_EQ_PROFILES["A"])
    x = wav.astype(np.float64)

    sections = [highpass_sos(prof["hpf"], sr), lowpass_sos(prof.get("lpf", 12000.0), sr)]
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
    # Step 4 studio vocal channel strip (pure dry, zero reverb):
    # 1) Split-band de-esser -> 2) Gentle optical compression -> 3) Subtle tube warmth -> 4) Natural phrase-end taper
    y = deess_signal(y, sr, lo_hz=4600.0, hi_hz=9800.0, thresh_db=-30.0, ratio=3.5, max_cut_db=7.0)
    y = soft_optical_compress(y, sr, thresh_db=-18.0, ratio=1.6, attack_ms=18.0, release_ms=140.0)
    y = apply_tube_warmth(y, drive=1.25, bias=0.03)
    y = apply_phrase_end_taper(y, sr, silence_thresh_db=-42.0, min_gap_ms=120.0, taper_ms=220.0)
    # Re-normalize active RMS after dynamics so balance stays exact
    active2 = y[np.abs(y) > 0.008]
    cur_rms2 = float(np.sqrt(np.mean(active2 ** 2)) + 1e-12) if len(active2) else float(np.sqrt(np.mean(y ** 2)) + 1e-12)
    y = y * (target_rms / cur_rms2)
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
