# SATBSinger

离线中文普通话 **SATB 四声部合唱歌声合成**工具，基于 OpenVPI DiffSinger ONNX 推理管线。

## 目录结构

```text
SATBSinger/
├── AGENTS.md                 # 协作规范、输入/输出契约与声学避坑指南
├── README.md                 # 本说明文档
├── requirements.txt          # Python 依赖
├── configs/
│   ├── voice_registry.yaml   # 按合唱包选择声库配置
│   └── voices/zh.yaml        # 中文声库、换声与混音配置
├── src/
│   └── satb_singer/
│       ├── cli.py            # 命令行入口
│       ├── synthesizer.py    # DiffSinger ONNX 推理、换声调度与合唱混音
│       └── postprocess.py    # 分声部后处理
└── examples/
    └── songbie_m1_4/         # 《送别》前 4 小节 SATB 示例输入
```

## 快速开始

1. 准备独立 Python 环境（或复用已建好的 `D:\Tools\diffsinger_demo\venv`）：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. 确认 `configs/voices/zh.yaml` 中的 `models_root` 指向已下载的 DiffSinger ONNX 声库目录（默认指向 `D:\Tools\diffsinger_demo\models`）。中文男高音和男低音默认启用 RVC，未部署换声环境时可将 `voices.T.rvc` 和 `voices.B.rvc` 都设为 `null`。
3. 运行《送别》前 4 小节示例合成：
   ```powershell
   $env:PYTHONPATH = "src"
   D:\Tools\diffsinger_demo\venv\Scripts\python.exe -m satb_singer.cli synth `
     --timeline examples\songbie_m1_4\lyrics_timeline.json `
     --config auto `
     --out-dir output\songbie_m1_4
   ```

## 中文合成流程

默认入口为 `python -m satb_singer.cli synth`。上游负责把乐谱、歌词和 MIDI 整理为 `lyrics_timeline.json`。合成器直接读其中的拼音、音高、起止时间、连音和句末标记。配套 MIDI、CSV 供校对。

```mermaid
flowchart TD
    IN["歌词时间线 lyrics_timeline.json"] --> CFG["按 voice_pack 选声库，逐声部处理"]
    CFG --> SEG["处理句末换气，按休止分句，合并一字多音"]
    SEG --> PH["中文音素词典 + 每字总帧数"]
    PH --> HAS{"启用且具备 dsdur 文件？"}
    HAS -->|是| DUR["预测声母和韵母时长，限制字头，提前准备声母"]
    HAS -->|否| OLD["原分配规则及声部 onset_ms"]
    DUR --> PLAN["共用音素时间表，保留男低音长 ian 归韵"]
    OLD --> PLAN
    SEG --> PITCH["谱面 MIDI 音高，音间平滑及原有长音微颤"]
    PLAN --> VAR["dsvariance 预测气声、发声强度和张力"]
    PITCH -->|MIDI| VAR
    VAR --> AC["按声部修饰表达，声学模型生成梅尔频谱"]
    PLAN --> AC
    PITCH -->|Hz| AC
    AC --> VOC["声码器生成单声道波形"]
    PITCH -->|Hz| VOC
    VOC --> JOIN["逐句放回时间线，统一整轨采样数，原始分轨存入 raw/"]
    JOIN --> RVC{"配置 RVC 且未跳过？"}
    RVC -->|默认 T 和 B| CONVERT["整轨换声一次，恢复原采样率和长度"]
    RVC -->|默认 S 和 A| WAV["分声部干声 WAV"]
    CONVERT --> WAV
    WAV --> POST["逐轨均衡、去齿音、轻压缩、饱和、句尾渐弱和电平控制"]
    POST --> SOLO["归档 wav/ 分轨，导出 mp3/ 分轨成品"]
    SOLO -->|所有分轨完成且至少两轨| MIX["从无损信号做有效 RMS 平衡、声部增益、声像和峰值控制"]
    MIX --> DRY["无混响立体声 SATB_dry_mix.wav"]
    MIX --> MP3["合唱成品 mp3/SATB_mix.mp3"]
```

### DSDur 字头限制（cap12）

`configs/voices/zh.yaml` 为 S、A、T、B 和分部默认开启。S/A 使用 Shisakune 自带的时长模型，T/B 使用 Alemon 自带的模型。每段只预测一次。一个连音组用首音的 MIDI 值预测音素时长，实际音高曲线仍走过组内全部音符。当前主流程没有启用 `dspitch`。

| 配置项 | 默认帧数 | 44.1 kHz、每帧 512 个采样点 |
| --- | ---: | --- |
| `onset_cap` | 3 | 常规字头最多约 35 ms |
| `extended_cap` | 4 | ch、sh、q、f、k、m 最多约 46 ms |
| `vowel_delay` | 1 | 目标韵母起点在拍点后约 12 ms |

先按该字的谱面时长归一化预测值，再用对数曲线压缩过长的字头。字头按需从前一字的元音或前置静音借帧，至少保留一帧，时间不足时优先保留音素及总帧数。表中时间是模型输入边界，实际波形的音量恢复时间会有差别。单音素及其他非双音素拼法保留原分配。女高音原有的 `onset_ms` 只用于未取到新分配的字。

如需回到旧规则，在对应声部条目下设 `dsdur: false`，或把顶层 `dsdur` 整段替换为 `dsdur: false`。旧配置未声明此项时沿用原流程。模型文件缺失时日志提示并回退，模型损坏、帧率不匹配或推理失败会报错。`--skip-rvc` 仅关闭换声，仍会后处理和导出成品。

### 留档和成品

一次 `synth` 完成全部处理。以下路径均相对 `--out-dir`，WAV 使用 32 位浮点。

| 文件 | 内容 |
| --- | --- |
| `raw/<声部>_<标签>_dry.wav` | 每个声部换声前的原始合成干声 |
| `<声部>_<标签>_dry.wav` | 换声后、后处理前的干声，无换声时与原始轨相同 |
| `wav/<声部>.wav` | 逐轨后处理后的无损留档 |
| `mp3/<声部>.mp3` | 逐轨成品 |
| `SATB_dry_mix.wav` | 平衡后的无混响立体声合唱留档 |
| `mp3/SATB_mix.mp3` | 同一合唱的 MP3 成品 |

合唱直接使用本次处理完成的浮点分轨，不使用 MP3 作为混音输入。仅合成一个声部时只导出分轨。主流程不加混响，不额外压缩混音输入，不读取旧配置中的 `reverb_wet` 和 `vocal_compress`。多次使用同一输出目录会覆盖同名文件，保留历史版本时请分目录。

如需单独重做旧干声的后处理，仍可运行 `scripts/postprocess_choir.py`，该工具有独立的混音参数。正常合成无需再跑一次。

## 按声库自动换声

`.lgscore` 转成合唱包后，运行上述 `synth` 命令并指定对应的时间线。默认按 `voice_pack` 或 `language` 选择配置。中文 `zh` 的 T、T1、T2 等共用 T 的 `m4_zh_tenor1`，B、B1、B2 等共用 B 的 `m4_zh_bass1`。有独立条目的子声部只使用自己的配置。S、A 默认不换声。

每个声库条目可绑定一个 `rvc.model`（.pth），可选填 `index`（.index）和 `index_rate`（默认 0.30）。相对模型路径以 YAML 所在目录为准。换声调用 `.agents/skills/rvc-choir-voice-train/scripts/rvc_convert_stem.py`，默认使用 `D:\Tools\rvc_train_venv\Scripts\python.exe` 和 `cuda:0`，可在同一条目的 `rvc` 下设置 `python` 和 `device`。

未填写模型时直接用原干声进入后处理，无需 RVC 环境。已指定的模型或索引缺失、换声失败时会报错。整轨拼接、原始干声留档后，每个已配置声部只换声一次。显式选择旧配置时只读取该文件，不会自动套用中文配置。

## 调整合唱中的声部响度

DiffSinger 在分句前自动处理长音之间的换气。歌词里的句末标记 `|` 由时间线生成器写成 `phrase_end: true`。当上一乐句有辅音或介音起音，句末和下一音都至少持续 1.5 秒、首尾相接，且下一音以纯元音起唱时，句末提前 150 毫秒收声，下一音仍按原拍进入。连续的纯元音吟唱、已有休止和连音延续音保持原样。规则按声库音素表判断，所有声部共用，只调整合成时的音符副本。

混音时先按有效 RMS 平衡后处理分轨，再应用各声部的 `gain` 和等功率声像 `pan`。立体声峰值超过 0.92 时左右声道等比例衰减。这些参数只影响合唱，独唱文件保持原样。将某声部的 `gain` 乘以 0.708，可让该声部相对其他声部降低约 3 dB。中文默认男低音的 `gain` 为 0.78。
