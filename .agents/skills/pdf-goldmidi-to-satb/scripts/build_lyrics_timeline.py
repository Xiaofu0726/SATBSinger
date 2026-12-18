#!/usr/bin/env python3
"""Build SATBSinger lyrics_timeline.json and lyrics_timeline.csv from midi_grid.json + lyrics_spec.json."""
import argparse
import csv
import json
from pathlib import Path
from pypinyin import lazy_pinyin, Style


DEFAULT_VOCAL_PINYIN = {
    "的": "di",
}


def hanzi_to_pinyin(ch: str) -> str:
    if ch == "-":
        return "-"
    if ch in DEFAULT_VOCAL_PINYIN:
        return DEFAULT_VOCAL_PINYIN[ch]
    py = lazy_pinyin(ch, style=Style.NORMAL, errors="ignore")
    if py and py[0]:
        return py[0].lower().replace("v", "v")
    return "a"


def normalize_tokens(tokens):
    out = []
    for item in tokens:
        if isinstance(item, str):
            ch = item.strip()
            if not ch:
                continue
            phrase_end = ch.endswith("|")
            if phrase_end:
                ch = ch[:-1].strip()
            if ch == "-":
                out.append(("-", "-", True, phrase_end))
            else:
                out.append((ch, hanzi_to_pinyin(ch), False, phrase_end))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            ch = str(item[0]).strip()
            phrase_end = ch.endswith("|")
            if phrase_end:
                ch = ch[:-1].strip()
            py = str(item[1]).strip().lower()
            is_slur = (ch == "-") or (len(item) >= 3 and bool(item[2]))
            if len(item) >= 4:
                phrase_end = phrase_end or bool(item[3])
            out.append((ch, py, is_slur, phrase_end))
        else:
            raise ValueError(f"Unsupported token: {item!r}")
    return out


def flatten_measure_spec(v_name: str, v_spec, notes):
    """Accept a flat token list, per-system dict {'systems': {'p01_s1': [...]}}, or per-measure dict {'measures': {'1': [...]}}."""
    if isinstance(v_spec, list):
        tokens = normalize_tokens(v_spec)
        if len(tokens) != len(notes):
            return None, [f"{v_name}: flat spec has {len(tokens)}, MIDI has {len(notes)}"]
        return tokens, []
    if isinstance(v_spec, dict) and "systems" in v_spec:
        s_dict = v_spec["systems"]
        by_s = {}
        s_order = []
        for n in notes:
            sk = n.get("system", f"p{n.get('page', n['measure']):02d}_s1")
            if sk not in by_s:
                by_s[sk] = []
                s_order.append(sk)
            by_s[sk].append(n)
        tokens = []
        errors = []
        for sk in s_order:
            if sk not in s_dict:
                errors.append(f"{v_name} {sk}: missing (MIDI has {len(by_s[sk])} notes)")
                continue
            raw_sys = s_dict[sk]
            if isinstance(raw_sys, dict):
                indexed = {}
                bad_keys = []
                for k, v in raw_sys.items():
                    ks = str(k).strip().lstrip("#")
                    if ks.isdigit():
                        indexed[int(ks)] = v
                    else:
                        bad_keys.append(k)
                expected_ids = [n["index"] for n in by_s[sk]]
                missing_ids = [i for i in expected_ids if i not in indexed]
                extra_ids = [i for i in indexed if i not in set(expected_ids)]
                if bad_keys or missing_ids or extra_ids:
                    pitches = " ".join(f"#{n['index']}:{n['pitch']}({n['dur_sec']:.2f}s)" for n in by_s[sk])
                    errors.append(
                        f"{v_name} {sk}: index map mismatch (missing={missing_ids}, extra={extra_ids}, bad_keys={bad_keys}) | {pitches}"
                    )
                else:
                    s_toks = normalize_tokens([indexed[i] for i in expected_ids])
                    tokens.extend(s_toks)
            else:
                s_toks = normalize_tokens(raw_sys)
                if len(s_toks) != len(by_s[sk]):
                    pitches = " ".join(f"#{n['index']}:{n['pitch']}({n['dur_sec']:.2f}s)" for n in by_s[sk])
                    errors.append(f"{v_name} {sk}: spec has {len(s_toks)}, MIDI has {len(by_s[sk])} | {pitches}")
                else:
                    tokens.extend(s_toks)
        return (None, errors) if errors else (tokens, [])
    if isinstance(v_spec, dict) and "measures" in v_spec:
        m_dict = v_spec["measures"]
        by_m = {}
        for n in notes:
            by_m.setdefault(n["measure"], []).append(n)
        tokens = []
        errors = []
        for m in sorted(by_m.keys()):
            key = str(m)
            if key not in m_dict:
                errors.append(f"{v_name} m{m:02d}: missing (MIDI has {len(by_m[m])} notes)")
                continue
            m_toks = normalize_tokens(m_dict[key])
            if len(m_toks) != len(by_m[m]):
                errors.append(f"{v_name} m{m:02d}: spec has {len(m_toks)}, MIDI has {len(by_m[m])}")
            else:
                tokens.extend(m_toks)
        return (None, errors) if errors else (tokens, [])
    return None, [f"Unsupported spec format for voice {v_name}"]


def align_child_from_parent(parent_notes, child_notes, beat_tol=0.05):
    """Map lyrics from a parent voice (e.g. S1) to a divisi voice (e.g. S2) by start_beat."""
    parent_by_beat = [(n["start_beat"], n["hanzi"], n["pinyin"], n["is_slur"], n.get("phrase_end", False)) for n in parent_notes]
    aligned = []
    for cn in child_notes:
        sb = cn["start_beat"]
        best = None
        best_dist = beat_tol + 1.0
        for pb, h, p, sl, pe in parent_by_beat:
            d = abs(pb - sb)
            if d <= beat_tol and d < best_dist:
                best = (h, p, sl, pe)
                best_dist = d
        if best is not None:
            h, p, sl, pe = best
        else:
            # Extra passing/ornamental note in divisi voice -> treat as slur
            h, p, sl, pe = "-", "-", True, False
        aligned.append({**cn, "hanzi": h, "pinyin": p, "is_slur": sl, "phrase_end": pe})
    return aligned


def main():
    ap = argparse.ArgumentParser(description="Build lyrics_timeline.json & .csv")
    ap.add_argument("--grid", required=True, help="Path to midi_grid.json")
    ap.add_argument("--spec", required=True, help="Path to lyrics_spec.json")
    ap.add_argument("--out-dir", required=True, help="Output directory for lyrics_timeline.json and .csv")
    args = ap.parse_args()

    grid = json.loads(Path(args.grid).read_text(encoding="utf-8"))
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))

    lang = str(spec.get("language") or "zh").strip().lower()
    voice_pack = str(spec.get("voice_pack") or lang).strip().lower()

    timeline = {
        "title": spec.get("title", "Untitled"),
        "language": lang,
        "voice_pack": voice_pack,
        "bpm": grid["bpm"],
        "time_signature": grid["time_signature"],
        "measures": f"1-{grid['total_measures']}",
        "total_beats": grid["total_beats"],
        "total_seconds": grid["total_seconds"],
        "voices": {},
    }

    voice_specs = spec["voices"]
    all_errors = []
    # First pass: voices with explicit tokens
    for v_name, v_data in grid["voices"].items():
        v_spec = voice_specs.get(v_name)
        if isinstance(v_spec, dict) and "inherit" in v_spec:
            continue
        if v_spec is None:
            all_errors.append(f"Missing spec for voice {v_name}")
            continue
        notes = v_data["notes"]
        tokens, errs = flatten_measure_spec(v_name, v_spec, notes)
        if errs:
            all_errors.extend(errs)
            continue
        out_notes = []
        for n, (h, p, sl, pe) in zip(notes, tokens):
            out_notes.append({
                "index": n["index"],
                "measure": n["measure"],
                "start_beat": n["start_beat"],
                "end_beat": n["end_beat"],
                "dur_beat": n["dur_beat"],
                "start_sec": n["start_sec"],
                "end_sec": n["end_sec"],
                "dur_sec": n["dur_sec"],
                "midi": n["midi"],
                "pitch": n["pitch"],
                "hanzi": h,
                "pinyin": p,
                "is_slur": sl,
                "phrase_end": pe,
            })
        timeline["voices"][v_name] = {
            "label": v_data["label"],
            "midi_file": v_data["midi_file"],
            "note_count": len(out_notes),
            "notes": out_notes,
        }

    if all_errors:
        raise SystemExit("Alignment mismatches found (fix the listed systems/measures and re-run):\n  " + "\n  ".join(all_errors))

    # Second pass: voices inheriting from a parent voice
    for v_name, v_data in grid["voices"].items():
        v_spec = voice_specs.get(v_name)
        if not (isinstance(v_spec, dict) and "inherit" in v_spec):
            continue
        parent = v_spec["inherit"]
        if parent not in timeline["voices"]:
            raise SystemExit(f"Voice {v_name} inherits from unknown/unbuilt voice {parent}")
        raw_aligned = align_child_from_parent(timeline["voices"][parent]["notes"], v_data["notes"])
        out_notes = []
        for n in raw_aligned:
            out_notes.append({
                "index": n["index"],
                "measure": n["measure"],
                "start_beat": n["start_beat"],
                "end_beat": n["end_beat"],
                "dur_beat": n["dur_beat"],
                "start_sec": n["start_sec"],
                "end_sec": n["end_sec"],
                "dur_sec": n["dur_sec"],
                "midi": n["midi"],
                "pitch": n["pitch"],
                "hanzi": n["hanzi"],
                "pinyin": n["pinyin"],
                "is_slur": n["is_slur"],
                "phrase_end": n.get("phrase_end", False),
            })
        timeline["voices"][v_name] = {
            "label": v_data["label"],
            "midi_file": v_data["midi_file"],
            "note_count": len(out_notes),
            "notes": out_notes,
        }

    # Preserve grid voice order
    ordered_voices = {v: timeline["voices"][v] for v in grid["voices"] if v in timeline["voices"]}
    timeline["voices"] = ordered_voices

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "lyrics_timeline.json"
    json_path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "lyrics_timeline.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["voice", "index", "measure", "start_beat", "end_beat", "dur_beat",
                    "start_sec", "end_sec", "dur_sec", "midi", "pitch", "hanzi", "pinyin", "is_slur"])
        for v_name, v_obj in ordered_voices.items():
            for n in v_obj["notes"]:
                w.writerow([
                    v_name, n["index"], n["measure"], n["start_beat"], n["end_beat"], n["dur_beat"],
                    n["start_sec"], n["end_sec"], n["dur_sec"], n["midi"], n["pitch"],
                    n["hanzi"], n["pinyin"], n["is_slur"],
                ])

    print(f"Wrote {json_path} and {csv_path}")
    print(f"  Language: {lang} | VoicePack: {voice_pack}")
    for v_name, v_obj in ordered_voices.items():
        slurs = sum(1 for n in v_obj["notes"] if n["is_slur"])
        print(f"  {v_name}: {v_obj['note_count']} notes ({v_obj['note_count'] - slurs} syllables, {slurs} slurs)")


if __name__ == "__main__":
    main()
