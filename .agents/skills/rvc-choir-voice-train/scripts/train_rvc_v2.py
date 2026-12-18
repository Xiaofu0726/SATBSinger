"""Reusable RVC v2 (40k, RMVPE, GPU) training pipeline tuned for RTX 4060 8GB."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import faiss
import numpy as np
import torch


def run_step(cmd: list[str], cwd: str, desc: str):
    print(f"\n================ {desc} ================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONPATH"] = cwd + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")
    p = subprocess.run(cmd, cwd=cwd, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"{desc} failed with exit code {p.returncode}")
    print(f"DONE {desc} in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Train a pure Mandarin RVC v2 40k model on RTX 4060.")
    ap.add_argument("--exp-name", required=True, help="Experiment / model name, e.g. m4_zh_bass1")
    ap.add_argument("--dataset-dir", required=True, help="Directory of clean training WAV files")
    ap.add_argument("--rvc-root", default=r"D:\Tools\rvc_train\rvc_webui")
    ap.add_argument("--export-root", default=r"D:\Tools\rvc_models")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4, help="Keep 4 for 8GB VRAM (prevents WDDM spill)")
    ap.add_argument("--save-every", type=int, default=30)
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()

    py = sys.executable
    rvc_root = args.rvc_root
    exp_dir = os.path.join(rvc_root, "logs", args.exp_name)
    sr = "40k"
    sr_num = 40000

    print(f"PyTorch {torch.__version__}, CUDA={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(rvc_root, "assets", "weights"), exist_ok=True)

    # Step 1: Preprocess
    gt_dir = os.path.join(exp_dir, "0_gt_wavs")
    if not (os.path.isdir(gt_dir) and len(os.listdir(gt_dir)) > 20):
        run_step([
            py, "-m", "train.preprocess",
            args.dataset_dir, str(sr_num), "4", exp_dir, "False", "3.0",
        ], rvc_root, "Step 1: Audio Preprocess")
    else:
        print(f"Step 1 skipped ({len(os.listdir(gt_dir))} slices exist)", flush=True)

    # Step 2: RMVPE F0 on GPU
    f0_dir = os.path.join(exp_dir, "2a_f0")
    if not (os.path.isdir(f0_dir) and len(os.listdir(f0_dir)) > 20):
        run_step([
            py, "-m", "train.dataset.extract_f0",
            "cuda", "1", "0", args.gpu, exp_dir, "True",
        ], rvc_root, "Step 2: Extract F0 (RMVPE GPU)")
    else:
        print(f"Step 2 skipped ({len(os.listdir(f0_dir))} f0 files exist)", flush=True)

    # Step 3: HuBERT v2 768-dim features on GPU
    feat_dir = os.path.join(exp_dir, "3_feature768")
    if not (os.path.isdir(feat_dir) and len(os.listdir(feat_dir)) > 20):
        run_step([
            py, "-m", "train.dataset.extract_hubert_feature",
            f"cuda:{args.gpu}", "1", "0", args.gpu, exp_dir, "v2", "True",
        ], rvc_root, "Step 3: Extract HuBERT v2 Features (GPU)")
    else:
        print(f"Step 3 skipped ({len(os.listdir(feat_dir))} feature files exist)", flush=True)

    # Step 4: filelist.txt, config.json & FAISS index
    print("\n================ Step 4: Build filelist, config & FAISS index ================", flush=True)
    f0nsf_dir = os.path.join(exp_dir, "2b-f0nsf")
    names = (
        set(n.split(".")[0] for n in os.listdir(gt_dir))
        & set(n.split(".")[0] for n in os.listdir(feat_dir))
        & set(n.split(".")[0] for n in os.listdir(f0_dir))
        & set(n.split(".")[0] for n in os.listdir(f0nsf_dir))
    )
    opt = [
        f"{gt_dir}/{n}.wav|{feat_dir}/{n}.npy|{f0_dir}/{n}.wav.npy|{f0nsf_dir}/{n}.wav.npy|0"
        for n in sorted(names)
    ]
    mute_dir = os.path.join(rvc_root, "logs", "mute")
    if os.path.exists(os.path.join(mute_dir, "0_gt_wavs", f"mute{sr}.wav")):
        for _ in range(2):
            opt.append(
                f"{mute_dir}/0_gt_wavs/mute{sr}.wav|{mute_dir}/3_feature768/mute.npy|{mute_dir}/2a_f0/mute.wav.npy|{mute_dir}/2b-f0nsf/mute.wav.npy|0"
            )
    np.random.default_rng(42).shuffle(opt)
    with open(os.path.join(exp_dir, "filelist.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(line.replace("\\", "/") for line in opt))

    cfg_src = os.path.join(rvc_root, "configs", "v1", f"{sr}.json")
    with open(cfg_src, "r", encoding="utf-8") as f:
        cfg_data = json.load(f)
    cfg_data["train"]["fp16_run"] = True
    with open(os.path.join(exp_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_data, f, indent=2)

    npys = [np.load(os.path.join(feat_dir, n)) for n in sorted(os.listdir(feat_dir))]
    big_npy = np.concatenate(npys, axis=0).astype("float32")
    n_ivf = max(1, min(int(16 * np.sqrt(big_npy.shape[0])), big_npy.shape[0] // 39))
    index = faiss.index_factory(768, f"IVF{n_ivf},Flat")
    faiss.extract_index_ivf(index).nprobe = 1
    index.train(big_npy)
    for i in range(0, big_npy.shape[0], 8192):
        index.add(big_npy[i:i + 8192])
    idx_path = os.path.join(exp_dir, f"added_IVF{n_ivf}_Flat_nprobe_1_{args.exp_name}_v2.index")
    faiss.write_index(index, idx_path)
    print(f"FAISS index saved: {idx_path} ({big_npy.shape[0]} vectors)", flush=True)

    # Step 5: Train
    run_step([
        py, "-m", "train.train",
        "-e", args.exp_name,
        "-sr", sr,
        "-f0", "1",
        "-bs", str(args.batch_size),
        "-g", args.gpu,
        "-te", str(args.epochs),
        "-se", str(args.save_every),
        "-pg", os.path.join("assets", "pretrained_v2", "f0G40k.pth"),
        "-pd", os.path.join("assets", "pretrained_v2", "f0D40k.pth"),
        "-l", "0",
        "-c", "0",
        "-sw", "1",
        "-v", "v2",
    ], rvc_root, f"Step 5: Train RVC v2 ({args.epochs} epochs, bs={args.batch_size})")

    dst_dir = os.path.join(args.export_root, args.exp_name)
    os.makedirs(dst_dir, exist_ok=True)
    w_src = os.path.join(rvc_root, "assets", "weights", f"{args.exp_name}.pth")
    if os.path.exists(w_src):
        shutil.copy2(w_src, os.path.join(dst_dir, f"{args.exp_name}.pth"))
    shutil.copy2(idx_path, os.path.join(dst_dir, f"{args.exp_name}.index"))
    print(f"\nALL DONE! Exported model & index to {dst_dir}", flush=True)


if __name__ == "__main__":
    main()
