# SATBSinger 协作与开发约定

## 项目定位

`SATBSinger` 是一个**离线中文普通话 SATB 四声部合唱歌声合成工具**（基于 DiffSinger ONNX 生态），负责将「分声部 MIDI + 歌词时间线」合成为四声部干声 WAV 与合唱混音 WAV。

本项目独立于任何上游识谱/工作台项目，通过**标准输入/输出目录契约**解耦协作。

## 上游素材来源（PDF Player 工作台）

- **PDF Player 工作台用户数据路径**：`C:\Users\Administrator\AppData\Local\PdfPlayer\ScoreWorkbench`
- **曲目工程与 `.lgscore` 素材目录**：`C:\Users\Administrator\AppData\Local\PdfPlayer\ScoreWorkbench\Projects`
- 当用户提到某首曲目但本仓库 `examples/` 下尚未放置其 `.lgscore` 资源包时，优先到上述工作台用户路径的 `Projects` 下查找对应曲目素材。

---

## 标准输入契约（Input Specification）

一次合成任务的输入目录（如 `examples/songbie_m1_4/`）应包含：

1. **`lyrics_timeline.json`（必需，主入口）**
   ```json
   {
     "title": "曲目名称",
     "language": "zh",
     "voice_pack": "zh",
     "bpm": 68.0,
     "time_signature": "4/4",
     "measures": "1-4",
     "total_beats": 16.0,
     "total_seconds": 14.1176,
     "voices": {
       "S": {
         "label": "Soprano (女高音)",
         "midi_file": "S_m1-4.mid",
         "note_count": 14,
         "notes": [
           {
             "index": 1,
             "measure": 1,
             "start_beat": 0.0,
             "end_beat": 1.0,
             "dur_beat": 1.0,
             "start_sec": 0.0,
             "end_sec": 0.8824,
             "dur_sec": 0.8824,
             "midi": 70,
             "pitch": "Bb4",
             "hanzi": "长",
             "pinyin": "chang",
             "is_slur": false
           }
         ]
       }
     }
   }
   ```
   - `voices` 键名固定使用标准声部代号：`S`、`A`、`T`、`B1`（可扩展 `B2`）。
   - 一字多音（连音线）的后续音符标记为 `"hanzi": "-", "pinyin": "-", "is_slur": true`。
2. **分声部短 MIDI（推荐配套提供）**：`S_*.mid`、`A_*.mid`、`T_*.mid`、`B1_*.mid`，包含 UTF-8 `lyrics` meta-event，便于人工核对或导入 OpenUtau/DAW。
3. **`lyrics_timeline.csv`（可选）**：与 JSON 同构的表格版，便于人工校对歌词与时值。

---

## 标准输出契约（Output Specification）

合成任务输出到指定 `--out-dir` 目录。先归档各声部原始干声，按配置换声，再逐轨后处理，全部完成后才做响度平衡和无混响混音。WAV 为 44.1 kHz、32-bit float，所有声部严格帧对齐。

| 文件名 | 说明 |
| --- | --- |
| `raw/<声部>_<tag>_dry.wav` | 换声前的原始分轨 |
| `<声部>_<tag>_dry.wav` | 后处理输入，未配置换声时沿用原始分轨 |
| `wav/<声部>.wav` | 逐声部后处理后的无损留档 |
| `mp3/<声部>.mp3` | 逐声部成品 |
| `SATB_dry_mix.wav` | 两个及以上声部的无混响立体声合唱，使用后处理后的无损信号 |
| `mp3/SATB_mix.mp3` | 合唱成品 |

---

## 核心技术约定与避坑指南

1. **必须先跑 `dsvariance` 模型**
   - DiffSinger `acoustic.onnx` 的 `breathiness` / `voicing` 单位为 dB（典型值 -70 ~ -15 dB），**严禁**传 `0.0` 占位，否则会产生满格气声爆音。
   - `dsvariance` 输入 `pitch` 单位为 **MIDI 音高值**，`acoustic.onnx` 和 `vocoder.onnx` 输入 `f0` 单位为 **Hz**。
2. **只选用纯中文普通话母语声库**
   - 避免使用日语/英语母语多语种声库唱中文（易出现 `ian → iE + N` 等异语口音）。
   - 优先使用 2 音素制（声母 + 韵母）纯中文声库；若兼容 3~4 音素拆分制，必须保留全部音素并对介音（≤70ms）与鼻音韵尾（≤140ms）设时长上限。
3. **连音线（Slur）合并单音节**
   - 连续的 `is_slur: true` 音符必须与前一个字合并为**同一个音素序列**，仅让 `f0` 音高曲线随音符变化，避免 2 音素制声库在连音处重复起音（如把“连-”唱成“连-烟”）。
4. **已知待优化项**
   - 2 音素制声库在慢歌长音（≥2 拍）唱 `ian` 韵母（如“边”“天”）时，模型会等比拉长鼻音收尾导致发闷，后续可在 `synthesizer.py` 中接入「长音元音延音拆分」或 `dsdur` 时长模型。
5. **模型与环境隔离**
   - 大体积 ONNX 声库和独立 Python 虚拟环境不提交到 Git；通过 `configs/satb_voices.yaml` 中的 `models_root` 指定本地模型路径（默认兼容 `D:\Tools\diffsinger_demo\models`）。
6. **中文声乐默认咬字约定**
   - 歌词中的“的”字默认按声乐合唱习惯读作 `di`（而非口语 `de`）；如个别曲目或语境确需读 `de`，在 `lyrics_spec.json` 中显式指定 `["的", "de"]`。
