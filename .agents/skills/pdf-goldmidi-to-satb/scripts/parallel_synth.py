#!/usr/bin/env python3
"""Adaptive real-time scheduled parallel per-voice SATBSinger dry stem synthesis."""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml


# --- Zero-dependency Windows CPU & RAM monitor ---
class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _ft_to_int(ft: _FILETIME) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


def _get_system_times():
    idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    )
    return _ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user)


class SystemMonitor:
    """Samples real-time CPU utilization (%) and available RAM (GB) on Windows."""

    def __init__(self):
        self._is_win = os.name == "nt"
        self._prev = _get_system_times() if self._is_win else None

    def sample(self):
        if not self._is_win:
            return 0.0, 16.0
        cur = _get_system_times()
        d_idle = cur[0] - self._prev[0]
        d_kernel = cur[1] - self._prev[1]
        d_user = cur[2] - self._prev[2]
        self._prev = cur
        total = d_kernel + d_user
        cpu_pct = (1.0 - d_idle / total) * 100.0 if total > 0 else 0.0

        mem = _MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
        avail_gb = mem.ullAvailPhys / (1024 ** 3)
        return max(0.0, min(100.0, cpu_pct)), avail_gb


def spawn_voice(py_exe, repo_root, timeline, config, out_dir, voice, threads_per_worker):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")
    env["OMP_NUM_THREADS"] = str(threads_per_worker)
    env["MKL_NUM_THREADS"] = str(threads_per_worker)
    env["ORT_NUM_THREADS"] = str(threads_per_worker)
    cmd = [
        py_exe, "-m", "satb_singer.cli", "synth",
        "--timeline", str(timeline),
        "--config", str(config),
        "--out-dir", str(out_dir),
        "--voices", voice,
    ]
    return subprocess.Popen(
        cmd, cwd=str(repo_root), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )


def main():
    ap = argparse.ArgumentParser(
        description="Real-time CPU/RAM-aware adaptive parallel synthesizer for SATBSinger"
    )
    ap.add_argument("--timeline", required=True, help="Path to lyrics_timeline.json")
    ap.add_argument("--config", required=True, help="Path to satb_voices.yaml / satb_8voices.yaml")
    ap.add_argument("--out-dir", required=True, help="Output directory for WAV files")
    ap.add_argument("--max-workers", "--workers", dest="max_workers", type=int, default=0,
                    help="Upper bound of concurrent voice workers (0 = auto based on CPU cores)")
    ap.add_argument("--cpu-high", type=float, default=82.0,
                    help="Pause dispatching new voices when CPU usage >= this %% (default: 82)")
    ap.add_argument("--min-free-ram-gb", type=float, default=2.5,
                    help="Minimum free RAM in GB required to launch an additional worker (default: 2.5)")
    ap.add_argument("--poll-sec", type=float, default=3.0,
                    help="Scheduler polling interval in seconds (default: 3.0)")
    ap.add_argument("--ramp-delay-sec", type=float, default=4.0,
                    help="Cooldown seconds between launching consecutive workers so RAM/CPU settles (default: 4.0)")
    ap.add_argument("--skip-existing", action="store_true", help="Skip voices whose dry WAV already exists")
    ap.add_argument("--voices", nargs="*", default=None, help="Optional subset of voices")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[4]
    timeline_path = Path(args.timeline).resolve()
    config_path = Path(args.config).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    all_voices = list(timeline["voices"].keys())
    target_voices = args.voices if args.voices else all_voices

    pending = []
    for v in target_voices:
        v_cfg = cfg["voices"].get(v) or cfg["voices"][v[0].upper()]
        tag = v_cfg["tag"]
        dry_path = out_dir / f"{v}_{tag}_dry.wav"
        if args.skip_existing and dry_path.exists() and dry_path.stat().st_size > 1000:
            print(f"[{v}] Skipping existing {dry_path.name}", flush=True)
        else:
            pending.append(v)

    cpu_cnt = os.cpu_count() or 8
    max_workers = args.max_workers if args.max_workers > 0 else max(1, min(len(pending) or 1, cpu_cnt // 2))
    threads_per_worker = max(1, cpu_cnt // max(1, min(max_workers, 4)))

    mon = SystemMonitor()
    time.sleep(0.3)  # warm up CPU delta

    running = {}  # voice -> (Popen, start_time)
    failed = []
    last_launch = 0.0
    t_start = time.time()

    if pending:
        print(
            f"Adaptive scheduler started: {len(pending)} voices queued, "
            f"max_workers={max_workers}, cpu_high={args.cpu_high}%, "
            f"min_free_ram={args.min_free_ram_gb}GB, threads/worker={threads_per_worker}",
            flush=True,
        )

    while pending or running:
        # 1. Reap finished workers
        for v in list(running.keys()):
            proc, st = running[v]
            rc = proc.poll()
            if rc is not None:
                out, err = proc.communicate()
                dt = time.time() - st
                del running[v]
                if rc != 0:
                    print(f"[{v}] FAILED (rc={rc}, {dt:.1f}s):\n{out}\n{err}", flush=True)
                    failed.append(v)
                else:
                    print(f"[{v}] Done in {dt:.1f}s (remaining: {len(pending)} queued, {len(running)} running)", flush=True)

        # 2. Sample real-time CPU & RAM and decide whether to dispatch next voice
        if pending and len(running) < max_workers:
            cpu_pct, avail_gb = mon.sample()
            now = time.time()
            can_launch = False
            if len(running) == 0:
                can_launch = True  # always keep at least 1 worker running
            elif (
                (now - last_launch) >= args.ramp_delay_sec
                and cpu_pct < args.cpu_high
                and avail_gb >= args.min_free_ram_gb
            ):
                can_launch = True

            if can_launch:
                v = pending.pop(0)
                proc = spawn_voice(
                    sys.executable, repo_root, timeline_path, config_path, out_dir, v, threads_per_worker
                )
                running[v] = (proc, now)
                last_launch = now
                print(
                    f"[{v}] Launched (active={len(running)}/{max_workers}, "
                    f"CPU={cpu_pct:.1f}%, FreeRAM={avail_gb:.1f}GB)",
                    flush=True,
                )

        if pending or running:
            time.sleep(args.poll_sec)

    if failed:
        raise SystemExit(f"Synthesis failed for voices: {failed}")

    print(f"All done in {time.time() - t_start:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
