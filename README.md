# SATBSinger

离线中文普通话 **SATB 四声部合唱歌声合成**工具，基于 OpenVPI DiffSinger ONNX 推理管线。

## 目录结构

```text
SATBSinger/
├── AGENTS.md                 # 协作规范、输入/输出契约与声学避坑指南
├── README.md                 # 本说明文档
├── requirements.txt          # Python 依赖
├── configs/
│   └── satb_voices.yaml      # SATB 四声部声库与混音参数配置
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
2. 确认 `configs/satb_voices.yaml` 中的 `models_root` 指向已下载的 DiffSinger ONNX 声库目录（默认指向 `D:\Tools\diffsinger_demo\models`）。
3. 运行《送别》前 4 小节示例合成：
   ```powershell
   $env:PYTHONPATH = "src"
   D:\Tools\diffsinger_demo\venv\Scripts\python.exe -m satb_singer.cli synth `
     --timeline examples\songbie_m1_4\lyrics_timeline.json `
     --config configs\satb_voices.yaml `
     --out-dir output\songbie_m1_4
   ```

## 调整合唱中的声部响度

合成器读取 `lyrics_timeline.json` 中的音符和歌词，生成四条独唱干声，再做立体声混音。配套 MIDI 用于校对，无需另行导入。

混音时先按 RMS 平衡各轨，再应用 `configs/satb_voices.yaml` 中各声部的 `gain` 和 `pan`。这些参数只影响干声混音和混响混音，独唱文件保持原样。将某声部的 `gain` 乘以 0.708，可让该声部相对其他声部降低约 3 dB。当前男低音的 `gain` 为 0.74。
