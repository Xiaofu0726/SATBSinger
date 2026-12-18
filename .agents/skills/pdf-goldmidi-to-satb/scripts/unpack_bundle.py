#!/usr/bin/env python3
"""Unpack a PDF Player .lgscore bundle (or .zip / directory) and build midi_grid.json."""
import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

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


def midi_to_pitch(note: int) -> str:
    return f"{NOTE_NAMES[note % 12]}{note // 12 - 1}"


def page_for_ms(ms: float, page_spans):
    for p_idx, (s_ms, e_ms) in enumerate(page_spans, 1):
        if s_ms <= ms < e_ms:
            return p_idx
    return len(page_spans) if page_spans else 1


def parse_lgscore(bundle_path: Path, work_dir: Path, detail_voices):
    extract_dir = work_dir / "unpacked"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_path, "r") as zf:
        zf.extractall(extract_dir)

    manifest_raw = json.loads((extract_dir / "manifest.json").read_text(encoding="utf-8"))
    pages = sorted(
        (extract_dir / "pages").glob("*.jpg"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else 9999,
    )
    if not pages:
        pages = sorted((extract_dir / "pages").glob("*.png"))

    # Estimate page time spans from cursor if available
    page_spans = []
    cursor = manifest_raw.get("cursor", [])
    if isinstance(cursor, list) and cursor:
        by_page = {}
        for item in cursor:
            pg = item.get("page")
            t = item.get("t") or item.get("ms") or item.get("start_ms")
            if pg is not None and t is not None:
                by_page.setdefault(int(pg), []).append(float(t))
        if by_page:
            sorted_pgs = sorted(by_page.keys())
            for i, pg in enumerate(sorted_pgs):
                s_ms = min(by_page[pg])
                e_ms = min(by_page[sorted_pgs[i + 1]]) if i + 1 < len(sorted_pgs) else float("inf")
                page_spans.append((s_ms, e_ms))

    total_sec = float(manifest_raw.get("duration", 0.0))
    if total_sec > 10000:  # ms -> sec
        total_sec = total_sec / 1000.0

    voices = {}
    for tr in manifest_raw.get("tracks", []):
        if tr.get("fullScore"):
            continue
        v_name = str(tr.get("label", "")).strip()
        if not v_name:
            continue
        events = tr.get("events", [])
        note_boxes = tr.get("notes", [])
        # Index note boxes by start_ms for coordinate lookup
        box_by_ms = {}
        for nb in note_boxes:
            box_by_ms.setdefault(int(round(nb.get("start_ms", 0))), []).append(nb)

        out_notes = []
        prev_pg = None
        prev_x = -1.0
        sys_idx = 1
        for idx, ev in enumerate(events, 1):
            st_ms, dur_ms, pitch = float(ev[0]), float(ev[1]), int(ev[2])
            en_ms = st_ms + dur_ms
            st_sec = round(st_ms / 1000.0, 4)
            en_sec = round(en_ms / 1000.0, 4)
            dur_sec = round(dur_ms / 1000.0, 4)
            total_sec = max(total_sec, en_sec)

            # Match nearest box by start_ms
            box = None
            pg = page_for_ms(st_ms, page_spans) if page_spans else 1
            cand_boxes = box_by_ms.get(int(round(st_ms)))
            if cand_boxes:
                nb = cand_boxes[0]
                box = nb.get("headBox") or nb.get("box")
                if "page" in nb:
                    pg = int(nb["page"])

            cur_x = float(box[0]) if box else prev_x
            if prev_pg != pg:
                sys_idx = 1
                prev_pg = pg
            elif box and prev_x >= 0 and cur_x < prev_x - 0.15:
                sys_idx += 1
            if box:
                prev_x = cur_x

            out_notes.append({
                "index": idx,
                "measure": pg,  # grouped by page when using .lgscore
                "page": pg,
                "system": f"p{pg:02d}_s{sys_idx}",
                "start_beat": round(st_sec, 4),
                "end_beat": round(en_sec, 4),
                "dur_beat": round(dur_sec, 4),
                "start_sec": st_sec,
                "end_sec": en_sec,
                "dur_sec": dur_sec,
                "midi": pitch,
                "pitch": midi_to_pitch(pitch),
                "box": [round(float(x), 4) for x in box] if box else None,
            })

        voices[v_name] = {
            "label": VOICE_LABELS.get(v_name, v_name),
            "midi_file": f"{v_name}.mid",
            "note_count": len(out_notes),
            "notes": out_notes,
        }

    grid = {
        "source_type": "lgscore",
        "title": manifest_raw.get("project", bundle_path.stem),
        "bpm": 100.0,
        "time_signature": "4/4",
        "total_measures": len(pages),
        "total_beats": round(total_sec, 4),
        "total_seconds": round(total_sec, 4),
        "voices": voices,
    }
    grid_path = work_dir / "midi_grid.json"
    grid_path.write_text(json.dumps(grid, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "source_type": "lgscore",
        "title": grid["title"],
        "bundle_source": str(bundle_path),
        "bundle_root": str(extract_dir),
        "midi_grid": str(grid_path),
        "score_pages": [str(p) for p in pages],
        "voices": {v: obj["note_count"] for v, obj in voices.items()},
    }
    manifest_path = work_dir / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Unpacked .lgscore: {bundle_path.name} -> {extract_dir}")
    print(f"Saved midi_grid.json -> {grid_path}")
    print(f"Saved bundle_manifest.json -> {manifest_path}")
    print(f"Pages: {len(pages)}, Duration: {total_sec:.2f}s")
    print("Voices:", ", ".join(f"{v}({obj['note_count']})" for v, obj in voices.items()))

    if detail_voices:
        # Render one merged color-coded overlay page per score page (S=red, A=blue, T=green, B=purple)
        try:
            from PIL import Image, ImageDraw
            ann_dir = work_dir / "annotated_pages"
            ann_dir.mkdir(parents=True, exist_ok=True)
            page_img_map = {int(p.stem): p for p in pages if p.stem.isdigit()}
            voice_colors = {
                "S": (220, 40, 40),
                "A": (30, 100, 220),
                "T": (20, 155, 70),
                "B": (145, 50, 200),
            }
            dense_dir = ann_dir / "dense"
            dense_pages = []
            by_pg_all = {}
            for v in detail_voices:
                if v not in voices:
                    continue
                for n in voices[v]["notes"]:
                    if n.get("box"):
                        by_pg_all.setdefault(n["page"], []).append((v, n))
            for pg, items in sorted(by_pg_all.items()):
                src_img = page_img_map.get(pg)
                if not src_img:
                    continue
                im = Image.open(src_img).convert("RGB")
                w, h = im.size
                draw = ImageDraw.Draw(im)
                # Group per voice for alternating label stagger
                voice_counts = {}
                for v, n in items:
                    idx_i = voice_counts.get(v, 0)
                    voice_counts[v] = idx_i + 1
                    color = voice_colors.get(v[0].upper(), (200, 0, 0))
                    x1, y1, x2, y2 = n["box"]
                    cx = int(((x1 + x2) * 0.5) * w)
                    cy = int(((y1 + y2) * 0.5) * h)
                    # Point down to just above the lyric line without crossing the character strokes
                    y_top = max(0, cy - 12)
                    y_bot = min(h - 1, cy + int(0.022 * h))
                    draw.line([(cx, y_top), (cx, y_bot)], fill=color, width=1)
                    draw.ellipse([(cx - 2, y_bot - 2), (cx + 2, y_bot + 2)], fill=color)
                    ly = max(0, y_top - 11 - (idx_i % 2) * 10)
                    draw.text((cx - 8, ly), f"{n['index']}", fill=color)
                im.save(ann_dir / f"all_p{pg:02d}.jpg", quality=90)

                # Crop high-res zoom images directly from the already-annotated page for dense systems
                # (drawing first then cropping guarantees 100% identical coordinate mapping).
                sys_groups = {}
                for v, n in items:
                    sk = n.get("system", f"p{pg:02d}_s1")
                    sys_groups.setdefault(sk, []).append((v, n))
                for sk, s_items in sorted(sys_groups.items()):
                    per_v = {}
                    for v, n in s_items:
                        per_v.setdefault(v, []).append(n)
                    is_dense = False
                    for v_notes in per_v.values():
                        cxs = sorted((n["box"][0] + n["box"][2]) * 0.5 for n in v_notes)
                        min_dx = min((cxs[i + 1] - cxs[i] for i in range(len(cxs) - 1)), default=1.0)
                        if min_dx < 0.026 or len(v_notes) >= 18:
                            is_dense = True
                            break
                    if not is_dense:
                        continue
                    dense_dir.mkdir(parents=True, exist_ok=True)
                    min_x1 = min(n["box"][0] for _, n in s_items)
                    max_x2 = max(n["box"][2] for _, n in s_items)
                    min_y1 = min(n["box"][1] for _, n in s_items)
                    max_y2 = max(n["box"][3] for _, n in s_items)
                    cx1 = max(0, int((min_x1 - 0.04) * w))
                    cx2 = min(w, int((max_x2 + 0.04) * w))
                    cy1 = max(0, int((min_y1 - 0.035) * h))
                    cy2 = min(h, int((max_y2 + 0.048) * h))
                    crop_path = dense_dir / f"{sk}.jpg"
                    im.crop((cx1, cy1, cx2, cy2)).save(crop_path, quality=94)
                    dense_pages.append(str(crop_path))
            print(f"Saved merged annotated overlay pages -> {ann_dir}")
            if dense_pages:
                print(f"Saved {len(dense_pages)} dense-system zoom crops -> {dense_dir}: "
                      + ", ".join(Path(p).name for p in dense_pages))
                manifest["dense_zoom_pages"] = dense_pages
                (work_dir / "bundle_manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        except Exception as exc:
            raise RuntimeError(f"Failed to render annotated overlay pages (Pillow required): {exc}") from exc

        for v in detail_voices:
            if v not in voices:
                continue
            print(f"\n=== {v} ({voices[v]['note_count']} notes) ===")
            by_sys = {}
            sys_order = []
            for n in voices[v]["notes"]:
                sk = n.get("system", f"p{n['page']:02d}_s1")
                if sk not in by_sys:
                    by_sys[sk] = []
                    sys_order.append(sk)
                by_sys[sk].append(n)
            for sk in sys_order:
                items = [
                    f"#{n['index']}:{n['pitch']}({n['dur_sec']:.2f}s"
                    + (f",x={n['box'][0]:.2f}" if n["box"] else "")
                    + ")"
                    for n in by_sys[sk]
                ]
                print(f"  {sk} [{len(by_sys[sk]):2d}]: " + " ".join(items))


def find_midi_dir(root: Path) -> Path:
    for cand in [root / "midi", root]:
        if cand.is_dir() and any(cand.glob("*.mid")):
            return cand
    for sub in root.rglob("midi"):
        if sub.is_dir() and any(sub.glob("*.mid")):
            return sub
    raise SystemExit(f"No MIDI directory with *.mid found under {root}")


def find_score_assets(root: Path):
    pages = sorted(root.rglob("original-*.png"))
    pdfs = sorted(p for p in root.rglob("*.pdf") if "reconstructed" not in p.name.lower())
    recon = next(root.rglob("reconstruction.json"), None)
    return pages, pdfs, recon


def main():
    ap = argparse.ArgumentParser(description="Unpack .lgscore or PDF+MIDI bundle and prepare midi_grid.json")
    ap.add_argument("--bundle", required=True, help="Path to .lgscore file, .zip bundle, or directory")
    ap.add_argument("--work-dir", required=True, help="Working directory for unpacked files and midi_grid.json")
    ap.add_argument("--detail-voices", nargs="*", default=["S1", "A1", "T1", "B1"],
                    help="Voices to print note details for")
    args = ap.parse_args()

    bundle_path = Path(args.bundle).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    if bundle_path.is_file() and bundle_path.suffix.lower() == ".lgscore":
        parse_lgscore(bundle_path, work_dir, args.detail_voices)
        return

    if bundle_path.is_file() and bundle_path.suffix.lower() == ".zip":
        extract_dir = work_dir / "unpacked"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bundle_path, "r") as zf:
            zf.extractall(extract_dir)
        root = extract_dir
        print(f"Unpacked {bundle_path.name} -> {extract_dir}")
    elif bundle_path.is_dir():
        root = bundle_path
    else:
        raise SystemExit(f"Unsupported bundle path: {bundle_path}")

    midi_dir = find_midi_dir(root)
    pages, pdfs, recon = find_score_assets(root)

    grid_path = work_dir / "midi_grid.json"
    grid_script = Path(__file__).resolve().parent / "midi_measure_grid.py"
    cmd = [
        sys.executable, str(grid_script),
        "--midi-dir", str(midi_dir),
        "--out", str(grid_path),
    ]
    if args.detail_voices:
        cmd += ["--detail-voices", *args.detail_voices]
    subprocess.run(cmd, check=True)

    manifest = {
        "source_type": "directory",
        "bundle_source": str(bundle_path),
        "bundle_root": str(root),
        "midi_dir": str(midi_dir),
        "midi_grid": str(grid_path),
        "score_pages": [str(p) for p in pages],
        "score_pdfs": [str(p) for p in pdfs],
        "reconstruction_json": str(recon) if recon else None,
    }
    manifest_path = work_dir / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
