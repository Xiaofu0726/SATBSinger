#!/usr/bin/env python3
"""Parse per-voice Gold MIDI files into a measure-aligned note grid."""
import argparse
import json
import os
import re
from pathlib import Path
import mido

NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

VOICE_LABELS = {
    "S": "Soprano (女高音)",
    "S1": "Soprano 1 (女高音一)",
    "S2": "Soprano 2 (女高音二)",
    "A": "Alto (女低音)",
    "A1": "Alto 1 (女低音一)",
    "A2": "Alto 2 (女低音二)",
    "T": "Tenor (男高音)",
    "T1": "Tenor 1 (男高音一)",
    "T2": "Tenor 2 (男高音二)",
    "B": "Bass (男低音)",
    "B1": "Bass 1 (男低音一)",
    "B2": "Bass 2 (男低音二)",
}

VOICE_ORDER = ["S", "S1", "S2", "A", "A1", "A2", "T", "T1", "T2", "B", "B1", "B2"]


def midi_to_pitch(note: int) -> str:
    octave = note // 12 - 1
    return f"{NOTE_NAMES[note % 12]}{octave}"


def detect_voice_midis(midi_dir: Path, explicit_voices=None):
    found = {}
    for p in sorted(midi_dir.glob("*.mid")):
        stem = p.stem
        # Match exact voice name like S1, S2, A1, B1, or prefix like S_m1-4
        m = re.match(r"^(S1|S2|A1|A2|T1|T2|B1|B2|S|A|T|B)(?:_.*)?$", stem)
        if m:
            v = m.group(1)
            if explicit_voices is None or v in explicit_voices:
                found[v] = p
    ordered = {}
    for v in VOICE_ORDER:
        if v in found:
            ordered[v] = found[v]
    for v, p in found.items():
        if v not in ordered:
            ordered[v] = p
    return ordered


def parse_tempo_and_ts(mid: mido.MidiFile):
    tpb = mid.ticks_per_beat
    tempos = []
    time_sigs = []
    for tr in mid.tracks:
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == "set_tempo":
                tempos.append((t, msg.tempo))
            elif msg.type == "time_signature":
                time_sigs.append((t, msg.numerator, msg.denominator))
    tempos.sort()
    time_sigs.sort()
    if not tempos or tempos[0][0] > 0:
        tempos.insert(0, (0, 500000))
    if not time_sigs or time_sigs[0][0] > 0:
        time_sigs.insert(0, (0, 4, 4))
    # Deduplicate same-tick events keeping last
    dedup_t = []
    for tick, val in tempos:
        if dedup_t and dedup_t[-1][0] == tick:
            dedup_t[-1] = (tick, val)
        else:
            dedup_t.append((tick, val))
    dedup_ts = []
    for tick, num, den in time_sigs:
        if dedup_ts and dedup_ts[-1][0] == tick:
            dedup_ts[-1] = (tick, num, den)
        else:
            dedup_ts.append((tick, num, den))
    return tpb, dedup_t, dedup_ts


def tick_to_sec(tick: int, tpb: int, tempos):
    sec = 0.0
    prev_tick = 0
    prev_tempo = tempos[0][1]
    for t_tick, tempo in tempos[1:]:
        if tick <= t_tick:
            break
        sec += (t_tick - prev_tick) / tpb * (prev_tempo / 1e6)
        prev_tick = t_tick
        prev_tempo = tempo
    sec += (tick - prev_tick) / tpb * (prev_tempo / 1e6)
    return sec


def build_measures(max_beat: float, tpb: int, time_sigs):
    ts_beats = [(t / tpb, num, den) for t, num, den in time_sigs]
    measures = []
    cur_beat = 0.0
    m_num = 1
    ts_idx = 0
    while cur_beat < max_beat - 1e-6:
        while ts_idx + 1 < len(ts_beats) and ts_beats[ts_idx + 1][0] <= cur_beat + 1e-6:
            ts_idx += 1
        _, num, den = ts_beats[ts_idx]
        m_len = num * (4.0 / den)
        measures.append({
            "measure": m_num,
            "start_beat": round(cur_beat, 4),
            "end_beat": round(cur_beat + m_len, 4),
            "time_signature": f"{num}/{den}",
        })
        cur_beat += m_len
        m_num += 1
    return measures


def beat_to_measure(b: float, measures):
    for m in measures:
        if m["start_beat"] - 1e-4 <= b < m["end_beat"] - 1e-4:
            return m["measure"], round(b - m["start_beat"], 4)
    last = measures[-1]
    return last["measure"], round(b - last["start_beat"], 4)


def extract_voice_notes(midi_path: Path, tpb_ref: int, tempos_ref, measures):
    mid = mido.MidiFile(midi_path)
    tpb = mid.ticks_per_beat
    raw_notes = []
    for tr in mid.tracks:
        t = 0
        active = {}
        for msg in tr:
            t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                if msg.note in active:
                    st = active.pop(msg.note)
                    if t > st:
                        raw_notes.append((st, t, msg.note))
                active[msg.note] = t
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note in active:
                    st = active.pop(msg.note)
                    if t > st:
                        raw_notes.append((st, t, msg.note))
    raw_notes.sort(key=lambda x: (x[0], x[2]))
    notes = []
    for idx, (st_tick, en_tick, pitch) in enumerate(raw_notes, 1):
        st_beat = st_tick / tpb
        en_beat = en_tick / tpb
        st_sec = tick_to_sec(int(round(st_beat * tpb_ref)), tpb_ref, tempos_ref)
        en_sec = tick_to_sec(int(round(en_beat * tpb_ref)), tpb_ref, tempos_ref)
        m_num, beat_in_m = beat_to_measure(st_beat, measures)
        notes.append({
            "index": idx,
            "measure": m_num,
            "beat_in_measure": beat_in_m,
            "start_beat": round(st_beat, 4),
            "end_beat": round(en_beat, 4),
            "dur_beat": round(en_beat - st_beat, 4),
            "start_sec": round(st_sec, 4),
            "end_sec": round(en_sec, 4),
            "dur_sec": round(en_sec - st_sec, 4),
            "midi": pitch,
            "pitch": midi_to_pitch(pitch),
        })
    return notes


def main():
    ap = argparse.ArgumentParser(description="Inspect per-voice Gold MIDIs and dump measure grid")
    ap.add_argument("--midi-dir", required=True, help="Directory containing per-voice Gold MIDIs")
    ap.add_argument("--out", default=None, help="Optional path to save midi_grid.json")
    ap.add_argument("--voices", nargs="*", default=None, help="Optional subset of voice names")
    ap.add_argument("--detail-voices", nargs="*", default=None, help="Print per-measure pitch(dur) for these voices")
    args = ap.parse_args()

    midi_dir = Path(args.midi_dir)
    voice_files = detect_voice_midis(midi_dir, args.voices)
    if not voice_files:
        raise SystemExit(f"No per-voice MIDI files found in {midi_dir}")

    first_mid = mido.MidiFile(next(iter(voice_files.values())))
    tpb, tempos, time_sigs = parse_tempo_and_ts(first_mid)

    # Find max beat across all voices
    max_beat = 0.0
    for p in voice_files.values():
        mid = mido.MidiFile(p)
        for tr in mid.tracks:
            t = sum(m.time for m in tr)
            max_beat = max(max_beat, t / mid.ticks_per_beat)

    measures = build_measures(max_beat, tpb, time_sigs)
    total_sec = tick_to_sec(int(round(max_beat * tpb)), tpb, tempos)

    grid = {
        "midi_dir": str(midi_dir),
        "bpm": round(mido.tempo2bpm(tempos[0][1]), 2),
        "time_signature": f"{time_sigs[0][1]}/{time_sigs[0][2]}",
        "total_measures": len(measures),
        "total_beats": round(max_beat, 4),
        "total_seconds": round(total_sec, 4),
        "tempos": [{"beat": round(t / tpb, 4), "bpm": round(mido.tempo2bpm(val), 2)} for t, val in tempos],
        "time_signatures": [{"beat": round(t / tpb, 4), "ts": f"{n}/{d}"} for t, n, d in time_sigs],
        "measures": measures,
        "voices": {},
    }

    counts = {v: {} for v in voice_files}
    for v, p in voice_files.items():
        notes = extract_voice_notes(p, tpb, tempos, measures)
        grid["voices"][v] = {
            "label": VOICE_LABELS.get(v, v),
            "midi_file": p.name,
            "note_count": len(notes),
            "notes": notes,
        }
        for n in notes:
            counts[v][n["measure"]] = counts[v].get(n["measure"], 0) + 1

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(grid, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved grid to {out_path}")

    v_list = list(voice_files.keys())
    header = "M  TS   | " + " ".join(f"{v:>3s}" for v in v_list)
    print(header)
    print("-" * len(header))
    for m in measures:
        mn = m["measure"]
        ts = m["time_signature"]
        row = f"{mn:2d} {ts:<4s} | " + " ".join(f"{counts[v].get(mn, 0):3d}" for v in v_list)
        print(row)

    if args.detail_voices:
        for v in args.detail_voices:
            if v not in grid["voices"]:
                continue
            vc = grid["voices"][v]["note_count"]
            print(f"\n=== {v} ({vc} notes) ===")
            by_m = {}
            for n in grid["voices"][v]["notes"]:
                by_m.setdefault(n["measure"], []).append(n)
            for m in sorted(by_m):
                durs = ",".join(f"{n['pitch']}({n['dur_beat']:g})" for n in by_m[m])
                print(f"  m{m:02d} [{len(by_m[m]):2d}]: {durs}")


if __name__ == "__main__":
    main()
