#!/usr/bin/env python3
"""Two-stage adaptive real-time scheduled synthesizer (Stage 1: DiffSinger dry stems, Stage 2: RVC conversion)."""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml


# --- Zero-dependency Windows CPU, RAM & NVIDIA VRAM monitor ---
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
    """Samples real-time CPU (%), available RAM (GB), and free GPU VRAM (GB)."""

    def __init__(self):
        self._is_win = os.name == "nt"
        self._prev = _get_system_times() if self._is_win else None
        self._has_nvidia = True

    def _sample_free_vram_gb(self):
        if not self._has_nvidia:
            return None
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            )
            first = out.strip().splitlines()[0].strip()
            return float(first) / 1024.0
        except Exception:
            self._has_nvidia = False
            return None

    def sample(self):
        if not self._is_win:
            return 0.0, 16.0, self._sample_free_vram_gb()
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
        avail_ram_gb = mem.ullAvailPhys / (1024 ** 3)
        free_vram_gb = self._sample_free_vram_gb()
        return max(0.0, min(100.0, cpu_pct)), avail_ram_gb, free_vram_gb


def _resolve_voice_cfg(cfg, voice):
    return cfg["voices"].get(voice) or cfg["voices"][voice[0].upper()]


def spawn_diffsinger_voice(py_exe, repo_root, timeline, config, out_dir, voice, threads_per_worker):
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
        "--skip-rvc",
    ]
    return subprocess.Popen(
        cmd, cwd=str(repo_root), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )


def build_rvc_job(repo_root, config_path, cfg, out_dir, voice):
    """Build command and file paths for an optional RVC conversion job, or return None."""
    v_cfg = _resolve_voice_cfg(cfg, voice)
    rvc = v_cfg.get("rvc")
    if not rvc or not rvc.get("model"):
        return None
    rvc_script = repo_root / ".agents" / "skills" / "rvc-choir-voice-train" / "scripts" / "rvc_convert_stem.py"
    dry_path = out_dir / f"{voice}_{v_cfg['tag']}_dry.wav"
    if not dry_path.is_file():
        raise FileNotFoundError(f"[{voice}] Dry stem missing for RVC step: {dry_path}")
    py_rvc = rvc.get("python", r"D:\Tools\rvc_train_venv\Scripts\python.exe")
    cmd = [
        py_rvc, str(rvc_script),
        "--device", rvc.get("device", "cuda:0"),
        "--index-rate", str(rvc.get("index_rate", 0.30) if rvc.get("index") else 0),
    ]
    for key in ("model", "index"):
        if rvc.get(key):
            p = (config_path.parent / rvc[key]).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"[{voice}] RVC {key} missing: {p}")
            cmd.extend(["--" + key, str(p)])
    tmp_out = out_dir / f".{dry_path.name}.rvc_tmp.wav"
    cmd.extend(["--input", str(dry_path), "--output", str(tmp_out)])
    return {"voice": voice, "cmd": cmd, "dry_path": dry_path, "tmp_out": tmp_out, "model": rvc["model"]}


def spawn_rvc_job(repo_root, job):
    return subprocess.Popen(
        job["cmd"], cwd=str(repo_root), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )


def run_adaptive_stage(
    stage_name,
    items,
    spawn_fn,
    mon,
    max_workers,
    cpu_high,
    min_free_ram_gb,
    min_free_vram_gb,
    poll_sec,
    ramp_delay_sec,
    on_success=None,
    on_failure=None,
):
    """Run a batch stage with real-time CPU, RAM & GPU VRAM aware concurrency scheduling."""
    pending = list(items)
    if not pending:
        return

    max_workers = max(1, min(max_workers, len(pending)))
    running = {}  # key -> (Popen, start_time, item)
    failed = []
    last_launch = 0.0

    print(
        f"[{stage_name}] Adaptive scheduler started: {len(pending)} queued, "
        f"max_workers={max_workers}, cpu_high={cpu_high}%, "
        f"min_free_ram={min_free_ram_gb}GB, min_free_vram={min_free_vram_gb}GB, "
        f"ramp_delay={ramp_delay_sec}s",
        flush=True,
    )

    while pending or running:
        # 1. Reap finished workers
        for key in list(running.keys()):
            proc, st, item = running[key]
            rc = proc.poll()
            if rc is not None:
                out, err = proc.communicate()
                dt = time.time() - st
                del running[key]
                if rc != 0:
                    if on_failure:
                        on_failure(item)
                    print(f"[{stage_name}:{key}] FAILED (rc={rc}, {dt:.1f}s):\n{out}\n{err}", flush=True)
                    failed.append(key)
                else:
                    if on_success:
                        on_success(item)
                    print(
                        f"[{stage_name}:{key}] Done in {dt:.1f}s "
                        f"(remaining: {len(pending)} queued, {len(running)} running)",
                        flush=True,
                    )

        # 2. Sample real-time CPU, RAM & VRAM and decide whether to dispatch next item
        if pending and len(running) < max_workers:
            cpu_pct, avail_ram_gb, free_vram_gb = mon.sample()
            now = time.time()
            vram_ok = (free_vram_gb is None) or (free_vram_gb >= min_free_vram_gb)
            can_launch = False
            if len(running) == 0:
                can_launch = True  # always keep at least 1 worker running
            elif (
                (now - last_launch) >= ramp_delay_sec
                and cpu_pct < cpu_high
                and avail_ram_gb >= min_free_ram_gb
                and vram_ok
            ):
                can_launch = True

            if can_launch:
                key, item = pending.pop(0)
                proc = spawn_fn(item)
                running[key] = (proc, now, item)
                last_launch = now
                vram_str = f", FreeVRAM={free_vram_gb:.1f}GB" if free_vram_gb is not None else ""
                print(
                    f"[{stage_name}:{key}] Launched (active={len(running)}/{max_workers}, "
                    f"CPU={cpu_pct:.1f}%, FreeRAM={avail_ram_gb:.1f}GB{vram_str})",
                    flush=True,
                )

        if pending or running:
            time.sleep(poll_sec)

    if failed:
        raise SystemExit(f"[{stage_name}] Failed for: {failed}")


def main():
    ap = argparse.ArgumentParser(
        description="Two-stage CPU/RAM/VRAM-aware adaptive parallel synthesizer for SATBSinger"
    )
    ap.add_argument("--timeline", required=True, help="Path to lyrics_timeline.json")
    ap.add_argument("--config", default="auto", help="Path to voice config yaml or 'auto'")
    ap.add_argument("--out-dir", required=True, help="Output directory for WAV files")
    ap.add_argument("--max-workers", "--workers", dest="max_workers", type=int, default=0,
                    help="Upper bound of concurrent DiffSinger workers (0 = auto)")
    ap.add_argument("--rvc-max-workers", type=int, default=0,
                    help="Upper bound of concurrent RVC workers (0 = auto, uses same cap as --max-workers)")
    ap.add_argument("--cpu-high", type=float, default=82.0,
                    help="Pause dispatching new workers when CPU usage >= this %% (default: 82)")
    ap.add_argument("--min-free-ram-gb", type=float, default=2.5,
                    help="Minimum free RAM in GB required to launch an additional worker (default: 2.5)")
    ap.add_argument("--min-free-vram-gb", type=float, default=2.2,
                    help="Minimum free GPU VRAM in GB required to launch an additional worker (default: 2.2)")
    ap.add_argument("--poll-sec", type=float, default=2.5,
                    help="Scheduler polling interval in seconds (default: 2.5)")
    ap.add_argument("--ramp-delay-sec", type=float, default=4.0,
                    help="Cooldown seconds between launching DiffSinger workers (default: 4.0)")
    ap.add_argument("--rvc-ramp-delay-sec", type=float, default=6.0,
                    help="Cooldown seconds between launching RVC workers so VRAM settles (default: 6.0)")
    ap.add_argument("--skip-existing", action="store_true", help="Skip voices whose dry WAV already exists")
    ap.add_argument("--voices", nargs="*", default=None, help="Optional subset of voices")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repo_root / "src"))
    from satb_singer.synthesizer import resolve_voice_config

    timeline_path = Path(args.timeline).resolve()
    config_path = Path(resolve_voice_config(str(timeline_path), args.config)).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    all_voices = list(timeline["voices"].keys())
    target_voices = args.voices if args.voices else all_voices

    pending_voices = []
    for v in target_voices:
        v_cfg = _resolve_voice_cfg(cfg, v)
        dry_path = out_dir / f"{v}_{v_cfg['tag']}_dry.wav"
        if args.skip_existing and dry_path.exists() and dry_path.stat().st_size > 1000:
            print(f"[{v}] Skipping existing {dry_path.name}", flush=True)
        else:
            pending_voices.append(v)

    cpu_cnt = os.cpu_count() or 8
    ds_max_workers = args.max_workers if args.max_workers > 0 else max(1, min(len(pending_voices) or 1, cpu_cnt // 2))
    threads_per_worker = max(1, cpu_cnt // max(1, min(ds_max_workers, 4)))

    mon = SystemMonitor()
    time.sleep(0.3)  # warm up CPU delta
    t_start = time.time()

    # Stage 1: Batch DiffSinger dry stem synthesis (--skip-rvc), wait until all exit and free DirectML VRAM
    if pending_voices:
        run_adaptive_stage(
            stage_name="DiffSinger",
            items=[(v, v) for v in pending_voices],
            spawn_fn=lambda v: spawn_diffsinger_voice(
                sys.executable, repo_root, timeline_path, config_path, out_dir, v, threads_per_worker
            ),
            mon=mon,
            max_workers=ds_max_workers,
            cpu_high=args.cpu_high,
            min_free_ram_gb=args.min_free_ram_gb,
            min_free_vram_gb=args.min_free_vram_gb,
            poll_sec=args.poll_sec,
            ramp_delay_sec=args.ramp_delay_sec,
        )

    # Stage 2: Batch RVC timbre conversion with the same CPU/RAM/VRAM adaptive scheduler
    rvc_jobs = []
    for v in pending_voices:
        job = build_rvc_job(repo_root, config_path, cfg, out_dir, v)
        if job is not None:
            rvc_jobs.append((v, job))

    if rvc_jobs:
        rvc_max = args.rvc_max_workers if args.rvc_max_workers > 0 else ds_max_workers

        def _commit_rvc(job):
            job["tmp_out"].replace(job["dry_path"])

        def _cleanup_rvc(job):
            if job["tmp_out"].exists():
                job["tmp_out"].unlink()

        run_adaptive_stage(
            stage_name="RVC",
            items=rvc_jobs,
            spawn_fn=lambda job: spawn_rvc_job(repo_root, job),
            mon=mon,
            max_workers=rvc_max,
            cpu_high=args.cpu_high,
            min_free_ram_gb=args.min_free_ram_gb,
            min_free_vram_gb=args.min_free_vram_gb,
            poll_sec=args.poll_sec,
            ramp_delay_sec=args.rvc_ramp_delay_sec,
            on_success=_commit_rvc,
            on_failure=_cleanup_rvc,
        )

    print(f"All done in {time.time() - t_start:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
