---
name: lgscore-to-choir-bundle
description: >-
  Use whenever the user provides a PDF Player .lgscore bundle (or PDF + per-voice Gold MIDIs) and wants to
  read the score and generate a standard SATBSinger Choir Bundle (合唱包: lyrics_timeline.json & lyrics_timeline.csv)
  with song language, voice_pack, and semantic phrase_end tags. Stops cleanly after generating and verifying the bundle
  so downstream synthesis/mixing can be driven by external automation scripts.
---

# `.lgscore` 资源包 → 标准合唱包（纯识谱提取 Skill）

本 Skill 只负责**上游识谱与合唱包生成**，不执行音频合成与混音（下游交由自动化脚本或 `satb-singer` CLI 独立处理）：
- **输入**：PDF Player 导出的 `.lgscore` 资源包（或 PDF + 分声部 Gold MIDI 目录）
- **输出**：标准合唱包目录（`lyrics_timeline.json` + `lyrics_timeline.csv`），包含歌曲语言 `language`、声库组 `voice_pack`、每音符精确时值/音高/汉字/拼音/连音标记以及按歌词语义拆分的句尾标记 `phrase_end`。

## 依赖与脚本

- Python 环境：`D:\Tools\diffsinger_demo\venv\Scripts\python.exe`
- 独立脚本（`scripts/`）：
  - `scripts/unpack_bundle.py`：解压 `.lgscore`，提取高清页图、生成 `midi_grid.json` 与带 `#序号` 引导线的 `annotated_pages/*.jpg`
  - `scripts/build_lyrics_timeline.py`：校验对齐歌词与句尾标记，生成标准 `lyrics_timeline.json` 与 `lyrics_timeline.csv`

---

## 执行步骤

### 第 1 步（脚本，0 token）：解包并生成音符网格与序号叠加图

```powershell
D:\Tools\diffsinger_demo\venv\Scripts\python.exe `
  .agents\skills\lgscore-to-choir-bundle\scripts\unpack_bundle.py `
  --bundle <曲目.lgscore 路径> `
  --work-dir <工作目录> `
  --detail-voices S1 A1 T1 B1
```

> 四声部曲目将 `--detail-voices` 改为 `S A T B1`。

---

### 第 2 步（AI 视觉识别）：看图对齐歌词、拆分乐句并标注语言

1. **只读有音符的页（密集行必看高清放大图）**：根据第 1 步输出的 `midi_grid.json` 跳过无音符页，用 `read_file` 逐页读取 `<工作目录>\annotated_pages\all_p<页码>.jpg`。凡脚本自动生成的密集行放大图 `<工作目录>\annotated_pages\dense\<system>.jpg`，**必须**直接读取对应高清放大图核对连音弧与引导线落点，杜绝整页缩放下看错位。
2. 编写 `<工作目录>\lyrics_spec.json`（按 `"systems"` 分行对齐；**复调或含连音的声部必须使用带 `#序号` 的键值映射** `{"1": "疑", "2": "惑", ...}`，强制逐号对照图上引导竖线填写，严禁写纯数组时靠随手补 `"-"` 凑总数；简单齐唱行也兼容纯数组）：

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
    "S2": { "inherit": "S1" }
  }
}
```

- **歌曲语言与声库组**：必须识别歌曲语言并写入 `"language"`（如 `"zh"` / `"en"` / `"ja"`）和 `"voice_pack"`（默认与 `language` 一致），供下游自动化脚本自动路由到 `configs/voices/<lang>.yaml`。若存在非标准/未明确声部名（如 `Solo`、`Lead`），严禁仅凭首字母前缀猜测，需根据其**实际 MIDI 音域**（结合谱号）在交付说明中明确建议路由的声库（`S` / `A` / `T` / `B`）。
- **连音线**：一字多音的后续音符标 `"-"`（自动设为 `is_slur: true`）。
- **自动按歌词拆分乐句（`phrase_end`）**：根据识别到的歌词语义自动拆分成完整句子（并结合谱面换气记号/休止符），在每句最后一个音符（若句尾有连音则标在最后一个连音 `"-"` 上）末尾加 `"|"`（例如 `"日|"` 或 `"-|"`），脚本会自动写入 `"phrase_end": true`。
- **多音字/特殊读音**：可用 `["字", "pinyin"]` 显式指定无声调普通话拼音。
- **同组声部继承**：共用歌词的子声部直接 `{ "inherit": "S1" }`，按 `start_beat` 自动继承歌词与 `phrase_end`。

---

### 第 3 步（脚本，0 token）：校验并生成标准合唱包

```powershell
D:\Tools\diffsinger_demo\venv\Scripts\python.exe `
  .agents\skills\lgscore-to-choir-bundle\scripts\build_lyrics_timeline.py `
  --grid <工作目录>\midi_grid.json `
  --spec <工作目录>\lyrics_spec.json `
  --out-dir <输出目录>
```

产出：
- `<输出目录>\lyrics_timeline.json`
- `<输出目录>\lyrics_timeline.csv`

### 第 4 步（强制纵向核查与交付）

1. 按 `start_sec` 对主声部做全曲纵向比对，确认无漏标连音或声部错位；如有异常对照原谱修正后重跑第 3 步。
2. **到此结束并交付**：在回复中给出 `lyrics_timeline.json` 与 `lyrics_timeline.csv` 的路径，并明确说明 **歌曲语言（`language`）** 与 **声库组（`voice_pack`）**，供下游自动化脚本直接消费。
