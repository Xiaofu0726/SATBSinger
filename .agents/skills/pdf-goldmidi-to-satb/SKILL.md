---
name: pdf-goldmidi-to-satb
description: >-
  Use whenever the user provides a PDF Player .lgscore bundle (or PDF + per-voice Gold MIDIs) and asks to
  convert/extract it into SATBSinger input (lyrics_timeline.json & .csv / Choir Synth Bundle / 合唱合成包)
  and/or synthesize multi-voice choir audio. Supports a clean 2-stage flow: Stage 1 outputs only the
  intermediate SATBSinger input bundle (stop here if the user only asks for the input); Stage 2 runs
  real-time CPU/RAM-aware parallel synthesis to produce dry stems and choir harmony mixes.
---

# `.lgscore` 资源包 → SATBSinger 两阶段工作流

本 Skill 分为清晰的**两个独立阶段**，且严格分离**确定性脚本（0 token）**与**大模型视觉识别**：
- **阶段一：生成中间产物（合唱合成包：`lyrics_timeline.json` + `lyrics_timeline.csv`）**
  - 脚本解包 `.lgscore` → AI 视觉识别对应汉字 → 脚本校验生成标准输入。
  - **若用户只要求转出输入/中间产物（或未要求合成音频），在阶段一完成后即停止并交付文件。**
- **阶段二：运行 SATBSinger 合成音频（按需执行）**
  - 当用户要求出音频时，调用实时 CPU/内存自适应调度脚本 `parallel_synth.py` 并行合成各声部干声与合唱混音。

## 目录与依赖

- Python 环境：`D:\Tools\diffsinger_demo\venv\Scripts\python.exe`
- 配套脚本（`scripts/`）：
  - `scripts/unpack_bundle.py`：解压 `.lgscore`（也兼容 `.zip` 或 PDF+MIDI 目录），提取 `pages/*.jpg` 与 `manifest.json`，生成 `midi_grid.json`（含精确 `start_sec/end_sec/midi/pitch/box`）和 `bundle_manifest.json`
  - `scripts/build_lyrics_timeline.py`：校验并对齐歌词，生成标准 `lyrics_timeline.json` 与 `lyrics_timeline.csv`
  - `scripts/parallel_synth.py`：实时 CPU/内存自适应调度脚本，将所有声部投入队列动态控制并发量，仅输出各声部原始干声（不混音，交由后处理阶段统一混音）
- 声库配置（按语言隔离，每种语言仅维护唯一一份 `S/A/T/B` 四声部配置，任意子声部如 `S1/S2/A1/B1/B2` 自动按前缀继承；注册表见 `configs/voice_registry.yaml`）：
  - 默认自动路由：`--config auto`（根据 `lyrics_timeline.json` 中的 `language` / `voice_pack` 自动选择对应语言声库组）
  - **非标准/未明确声部名（如 `Solo`、`Lead` 等）**：严禁仅凭首字母前缀猜测（例如 `Solo` 以 `S` 开头但可能是男声），必须根据该声部的**实际 MIDI 音域**（最低/最高/中位音高，结合谱号）决定路由到 `S`、`A`、`T` 或 `B` 声库（参考音域中位数：`S` ≥ C5/G4~A5、`A` ≈ G3~E5、`T` ≈ C3~G4、`B` ≤ E3/F2~D4），并在自定义配置中显式指定对应声库。
  - 中文普通话（`zh`）：`configs/voices/zh.yaml`
  - 其他语言（如 `en` / `ja`）：`configs/voices/<lang>.yaml`

---

## 标准执行步骤

### 第 1 步（脚本，0 token）：解压 `.lgscore` 并生成音符与坐标网格

```powershell
D:\Tools\diffsinger_demo\venv\Scripts\python.exe `
  .agents\skills\pdf-goldmidi-to-satb\scripts\unpack_bundle.py `
  --bundle <曲目.lgscore 路径> `
  --work-dir <工作目录> `
  --detail-voices S1 A1 T1 B1
```

产出：
- `<工作目录>\unpacked\pages\1.jpg ...`（原谱高清页图）
- `<工作目录>\bundle_manifest.json`（页图列表与各声部音符数）
- `<工作目录>\midi_grid.json`（所有声部音符的精确 `start_sec`、`end_sec`、`dur_sec`、`midi`、`pitch`、`page`、`box`）

> 若为四声部输入，将 `--detail-voices` 改为 `S A T B1`。

---

### 第 2 步（大模型 AI 视觉识别）：看图对齐每个 MIDI 音符的汉字

1. **只读取有音符的页（密集行必看高清放大图）**：先看第 1 步输出的 `midi_grid.json` / 控制台明细中实际包含音符的页码，**跳过没有音符的页**（如封面、目录、尾页曲目介绍等纯文字页，不要白白读图浪费时间与 token）；再使用 `read_file` 逐页读取 `<工作目录>\annotated_pages\all_p<页码>.jpg`。凡脚本自动生成的密集行放大图 `<工作目录>\annotated_pages\dense\<system>.jpg`（如 `p06_s1.jpg`），**必须**直接读取对应高清放大图核对连音弧与引导线落点，杜绝整页缩放下看错位。
2. 对照第 1 步打印的每页音符序号、音高与 `x` 坐标，**只需判断每个 MIDI 音符对应哪个汉字或连音 `"-"`**（实际时值与休止符 100% 以 `.lgscore` 里的 MIDI 事件为准，无需估算时值）。
3. 编写 `<工作目录>\lyrics_spec.json`（**强烈推荐按“页+行（system）”分段** `"systems": {"p01_s1": {...}}`；**复调或含连音的声部必须使用带 `#序号` 的键值映射** `{"7": "系", "8": "舟", "9": "-"}`，强制逐号眼盯图上对应引导竖线填写，严禁写纯数组时靠随手补 `"-"` 凑行内总数；简单齐唱行也兼容纯数组 `["疑", "惑", ...]`）：

```json
{
  "title": "曲目名称",
  "language": "zh",
  "voice_pack": "zh",
  "voices": {
    "S1": {
      "systems": {
        "p01_s1": {"1": "疑", "2": "惑", "3": "的", "4": "帆", "5": "-|"},
        "p01_s2": ["..."]
      }
    },
    "S2": { "inherit": "S1" },
    "A1": { "systems": { "p01_s1": {"1": "..."} } },
    "A2": { "inherit": "A1" },
    "T1": { "systems": { "p01_s1": {"1": "..."} } },
    "T2": { "inherit": "T1" },
    "B1": { "systems": { "p01_s1": {"1": "..."} } },
    "B2": { "inherit": "B1" }
  }
}
```

- 连音线 / 一字多音的后续音符标 `"-"`（自动设为 `is_slur: true`）。
- **自动按歌词拆分乐句（`phrase_end`）**：识别歌词后，根据歌词语义自动拆分成完整句子（并结合谱面换气记号/休止符），在每句最后一个音符（若句尾有连音则标在最后一个连音 `"-"` 上）末尾加 `"|"`（例如 `"日|"` 或 `"-|"`），脚本会自动剥离 `"|"` 并在 `lyrics_timeline.json` 对应音符写入 `"phrase_end": true`，供后续句尾柔收与乐句表情处理使用。
- 多音字/特殊读音可用 `["字", "pinyin"]` 显式指定无声调普通话拼音。
- 同组声部（如 `S2`）共用歌词时直接 `{ "inherit": "S1" }`，按 `start_beat` 自动继承。

---

### 第 3 步（脚本，0 token）：校验并生成合唱合成包

```powershell
D:\Tools\diffsinger_demo\venv\Scripts\python.exe `
  .agents\skills\pdf-goldmidi-to-satb\scripts\build_lyrics_timeline.py `
  --grid <工作目录>\midi_grid.json `
  --spec <工作目录>\lyrics_spec.json `
  --out-dir <输出目录>
```

产出标准合唱合成包：`<输出目录>\lyrics_timeline.json`（含顶层 `"language"` 与 `"voice_pack"` 字段，明确告知下一阶段该曲目的语言及应使用的声库组）与 `<输出目录>\lyrics_timeline.csv`。
阶段一交付时，必须在回复中明确说明：**歌曲语言**与**推荐/指定的声库组（`voice_pack`）**。

> **强制纵向核查（防止页内/行内漏连音）**：生成后必须按 `start_sec` 对主声部（如 `S1 / A1 / T1 / B1`）做**全曲纵向比对**（不可跳过复调段落，因为复调中常夹杂齐唱小节）。凡同一时间点上多数声部为同一汉字、少数声部不同或提前/错位 1 拍的，必须对照原谱复核连音并修正，确认 0 异常错位后再交付或合成音频。

---

### 第 4 步（脚本，0 token）：实时自适应并行合成原始干声（归档保留）

```powershell
D:\Tools\diffsinger_demo\venv\Scripts\python.exe `
  .agents\skills\pdf-goldmidi-to-satb\scripts\parallel_synth.py `
  --timeline <输出目录>\lyrics_timeline.json `
  --config configs\satb_8voices.yaml `
  --out-dir output\<曲目名> `
  --max-workers 2 `
  --skip-existing
```

> 四声部曲目使用 `--config configs\satb_voices.yaml`；若已安装 `onnxruntime-directml` / `onnxruntime-gpu`，`synthesizer.py` 会自动启用显卡加速（8GB 显存推荐 `--max-workers 2`）。原始干声永久归档保留在 `output\<曲目名>`，不做覆盖。

---

### 第 5 步（脚本，0 token）：分声部独立后处理与统一合唱混音

```powershell
D:\Tools\diffsinger_demo\venv\Scripts\python.exe `
  scripts\postprocess_choir.py `
  --in-dir output\<曲目名> `
  --out-dir output\<曲目名>_final
```

输出目录 `output\<曲目名>_final` 下自动按格式分目录产出：
- **`wav/`**（无损 WAV 成品）：分声部后处理干声（`S.wav`、`A1.wav`、`A2.wav`、`T.wav`、`B.wav` 等）与统一合唱混音版（`SATB_mix.wav`）
- **`mp3/`**（MP3 成品）：与 `wav/` 一一对应的 MP3 版本（`S.mp3`、`A1.mp3`、`A2.mp3`、`T.mp3`、`B.mp3`、`SATB_mix.mp3`）
