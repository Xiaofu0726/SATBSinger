---
name: rvc-choir-voice-train
description: >-
  Use whenever the user wants to train a pure Mandarin serious-choir RVC v2 voice model (S/A/T/B) on local
  RTX 4060 GPU from M4Singer or custom clean dry vocals, convert DiffSinger dry stems to realistic choral timbres
  while preserving exact pitch/timing/Mandarin diction, and feed the converted stems into SATBSinger's
  postprocess_choir.py pipeline.
---

# 纯中文严肃合唱 RVC v2 训练与换声后处理 Skill

本 Skill 固化了一套已在本地 **NVIDIA RTX 4060 (8GB)** 验证通过的**「DiffSinger 精准唱谱 + 纯中文专业真人 RVC v2 音色重塑 + 原项目 `postprocess_choir.py` 后处理」**全流程。

核心定位：
- **不改动主项目源码与原 `diffsinger_demo\venv`**，全部训练与推理隔离在独立目录。
- **严格按语言隔离配套**：训练流程（脚本）跨语言通用，但**模型权重必须按语言独立训练与存放**，并只挂载到对应语言的声库配置下（例如中文模型仅配给 `configs/voices/zh.yaml`，存放于 `D:\Tools\rvc_models\zh\` 或明确带 `zh_` 前缀；未来英文/日语声库分别用纯英/纯日干声独立训练并挂到 `en.yaml` / `ja.yaml`）。严禁跨语种混用 RVC 模型，否则咬字会发糊或带口音。

---

## 独立目录与环境约定

| 资产 | 路径 | 说明 |
| --- | --- | --- |
| CUDA 训练与 GPU 推理环境 | `D:\Tools\rvc_train_venv\Scripts\python.exe` | Python 3.10 + `torch 2.6.0+cu124` + `fairseq` + `faiss-cpu` + `transformers` + `imageio-ffmpeg` |
| RVC WebUI 源码与底模 | `D:\Tools\rvc_train\rvc_webui\` | 含 `assets/pretrained_v2/f0G40k.pth`、`f0D40k.pth`、`assets/hubert_base/`、`assets/rmvpe/rmvpe.pt` |
| 训练集目录 | `D:\Tools\rvc_train\datasets\<name>\` | 44.1kHz 干净单声道/立体声清唱 WAV（推荐 8–15 分钟） |
| 成品 RVC 权重目录 | `D:\Tools\rvc_models\<exp_name>\` | 导出 `<exp_name>.pth` + `<exp_name>.index` |
| 兼容 CPU 推理环境（备选） | `D:\Tools\rvc_venv\Scripts\python.exe` | 预装 `rvc-python==0.1.5` |

---

## 标准 3 步工作流

### 第 1 步：准备纯中文干声素材（M4Singer 远程按需抽取，免下 9.5GB 整包）

如需从 HuggingFace `umoubuton/m4singer` 仅抽取指定专业声部（默认走本机代理 `http://127.0.0.1:7897`）：

```powershell
D:\Tools\diffsinger_demo\venv\Scripts\python.exe `
  D:\Codes\SATBSinger\.agents\skills\rvc-choir-voice-train\scripts\extract_m4singer_speaker.py `
  --speaker m4_bass_1 `
  --count 120 `
  --out-dir D:\Tools\rvc_train\datasets\m4_bass1
```

可用 M4Singer 声部前缀示例：`m4_soprano_1`..`3`、`m4_alto_1`..`7`、`m4_tenor_1`..`7`、`m4_bass_1`..`3`（120 条约 9–12 分钟，正好是 RVC v2 微调黄金时长）。若用户自有干声，直接放入 `D:\Tools\rvc_train\datasets\<name>\` 即可。

### 第 2 步：在 RTX 4060 (8GB) 上一键训练 RVC v2 (40k, RMVPE)

```powershell
D:\Tools\rvc_train_venv\Scripts\python.exe `
  D:\Codes\SATBSinger\.agents\skills\rvc-choir-voice-train\scripts\train_rvc_v2.py `
  --exp-name m4_zh_bass1 `
  --dataset-dir D:\Tools\rvc_train\datasets\m4_bass1 `
  --epochs 60 `
  --batch-size 4 `
  --save-every 30
```

脚本自动执行：
1. `python -m train.preprocess`：40kHz 重采样与自动切片
2. `python -m train.dataset.extract_f0 cuda ...`：RTX 4060 RMVPE 基频提取
3. `python -m train.dataset.extract_hubert_feature cuda:0 ... v2 True`：768 维 ContentVec 特征提取
4. 生成 `filelist.txt`（不强依赖 `logs/mute`）、写入 `config.json`、构建纯中文 FAISS 索引
5. `python -m train.train`：从 `f0G40k.pth` / `f0D40k.pth` 微调，最终导出权重与索引至 `D:\Tools\rvc_models\<exp_name>\`

### 第 3 步：对 DiffSinger 干声执行 RVC 音色转换 + 接入原项目后处理

```powershell
# 1) RVC 音色转换（推荐使用 CUDA GPU，整首 4 分钟仅需数秒；若需 CPU 则传 --device cpu）
D:\Tools\rvc_train_venv\Scripts\python.exe `
  D:\Codes\SATBSinger\.agents\skills\rvc-choir-voice-train\scripts\rvc_convert_stem.py `
  --input D:\Codes\SATBSinger\output\huanghun\B1_AlemonB1_dry.wav `
  --output D:\Codes\SATBSinger\output\huanghun_rvc_dry\B1_RVCM4ZHBass1_dry.wav `
  --model D:\Tools\rvc_models\m4_zh_bass1\m4_zh_bass1.pth `
  --index D:\Tools\rvc_models\m4_zh_bass1\m4_zh_bass1.index `
  --device cuda:0 `
  --index-rate 0.30 `
  --protect 0.38 `
  --rms-mix-rate 0.30

# 2) 接入原项目标准后处理（自动输出 wav/ 与 mp3/）
D:\Tools\diffsinger_demo\venv\Scripts\python.exe `
  D:\Codes\SATBSinger\scripts\postprocess_choir.py `
  --in-dir D:\Codes\SATBSinger\output\huanghun_rvc_dry `
  --out-dir D:\Codes\SATBSinger\output\huanghun_rvc_post `
  --wet 0.0
```

---

## 已踩坑与硬性避坑清单（务必遵守）

1. **RTX 4060 8GB 显存黄金参数**：必须使用 **`--batch-size 4` 且关闭显存缓存（`-c 0`）**。实测 `bs=8` 会在第 17 轮触碰 8GB 上限触发 WDDM 溢出降速 6 倍；`-c 1` 会直接吃爆 8GB 显存。`bs=4, -c 0` 稳定占用 4.8 GB、约 35 秒/轮、60 轮（~3240 steps）约 35 分钟完成且收敛极佳（`loss_mel ≈ 15.5`, `loss_kl ≈ 1.0`）。
2. **PyTorch 2.6 `weights_only` 兼容**：`D:\Tools\rvc_train_venv\Lib\site-packages\sitecustomize.py` 已全局默认 `torch.load(..., weights_only=False)`，勿删。
3. **依赖版本锁死**：`setuptools<81`（保留 `pkg_resources` 供 `librosa 0.9.2` 使用）、`numpy==1.23.5`、`soxr`、`matplotlib`、`transformers`、`imageio-ffmpeg`（已复制为 `D:\Tools\rvc_train_venv\Scripts\ffmpeg.exe`）。
4. **新版 RVC WebUI 启动约定**：
   - 必须用 `python -m train.preprocess` / `-m train.dataset.extract_f0` / `-m train.dataset.extract_hubert_feature` / `-m train.train` 启动（避免 `train/train.py` 循环导入）；
   - `extract_f0.py` 的 GPU RMVPE 模式参数为 `cuda`（不是 `rmvpe`）；
   - `assets/hubert_base/` 需使用 HuggingFace `lengyue233/content-vec-best` 并附带 `preprocessor_config.json`（`do_normalize: false`）；
   - 40kHz v2 配置文件位于 `configs/v1/40k.json`（v2 目录仅含 32k/48k）。
5. **静音门限与帧对齐**：推理脚本自动对齐输入干声精确采样数（44100 Hz），并基于原干声平滑包络施加轻度静音门限，防止休止符处产生 RVC 底噪，保证四声部混音零漂移。
6. **慢歌超长音（≥3 秒）防二次起音**：`index_rate` 建议控制在 `0.25–0.35`（过高时 FAISS 逐帧检索容易在超长持续元音中跳簇，造成 `yu---yu---en` 式重起音）；此外鼻音韵母（如 `ian`、`yun`）若超长音提前归韵，需在上游 DiffSinger 延音拆分阶段解决。
