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
│       └── synthesizer.py    # DiffSinger ONNX 推理与合唱混音核心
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

## 按声库自动换声

`.lgscore` 转成合唱包后，运行上述 `synth` 命令并指定对应的时间线。默认按 `voice_pack` 或 `language` 选择配置。中文 `zh` 的 T、T1、T2 等共用 T 的 `m4_zh_tenor1`，B、B1、B2 等共用 B 的 `m4_zh_bass1`。有独立条目的子声部只使用自己的配置。S、A 默认不换声。

每个声库条目可绑定一个 `rvc.model`（.pth），可选填 `index`（.index）和 `index_rate`（默认 0.30）。相对模型路径以 YAML 所在目录为准。换声调用 `.agents/skills/rvc-choir-voice-train/scripts/rvc_convert_stem.py`，默认使用 `D:\Tools\rvc_train_venv\Scripts\python.exe` 和 `cuda:0`，可在同一条目的 `rvc` 下设置 `python` 和 `device`。

未填写模型时直接使用原干声，无需 RVC 环境。已指定的模型或索引缺失、换声失败时会报错。换声在整轨拼接后执行一次，保留原干声文件名，干声混音和混响混音都使用换声后的轨道。后续运行 `postprocess_choir.py` 无需再次换声。显式选择旧配置时只读取该文件，不会自动套用中文配置。

## 调整合唱中的声部响度

合成器读取 `lyrics_timeline.json` 中的音符和歌词，生成四条独唱干声，再做立体声混音。配套 MIDI 用于校对，无需另行导入。

DiffSinger 在分句前自动处理长音之间的换气。歌词里的句末标记 `|` 由时间线生成器写成 `phrase_end: true`。当上一乐句有辅音或介音起音，句末和下一音都至少持续 1.5 秒、首尾相接，且下一音以纯元音起唱时，句末提前 150 毫秒收声，下一音仍按原拍进入。连续的纯元音吟唱、已有休止和连音延续音保持原样。规则按声库音素表判断，所有声部共用，只调整合成时的音符副本。

混音时先按 RMS 平衡各轨，再应用所选配置中各声部的 `gain` 和 `pan`。这些参数只影响干声混音和混响混音，独唱文件保持原样。将某声部的 `gain` 乘以 0.708，可让该声部相对其他声部降低约 3 dB。中文默认男低音的 `gain` 为 0.78。
