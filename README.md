# VoiceClone

VoiceClone 是一个独立的本地语音复刻 WebUI：基于 CosyVoice2 做语音生成，使用 faster-whisper `small` 或 `medium` 自动识别 prompt 音频文本，不依赖 OmniVoice 后端。

## 功能

- 3s 极速复刻
- 跨语种复刻
- 自然语言控制
- prompt 音频最长 60 秒
- 自动识别 prompt 文本，支持 `small` 和 `medium` 两档识别模型
- 模型默认放在外置硬盘 `/Volumes/MACDATA/AI_Models`

## 推荐模型

- 语音生成：`/Volumes/MACDATA/AI_Models/CosyVoice/pretrained_models/CosyVoice2-0.5B`
- 语音识别：`faster-whisper small` 默认，`medium` 可选

`small` 通常已经够用，速度更快，占用更小；`medium` 识别更稳一些，但会更慢。

## 安装

先准备 CosyVoice 原始环境和模型。本项目默认复用本机的 CosyVoice 源码目录：

```bash
/Users/mofacejojo/CosyVoice
```

在 `cosyvoice` conda 环境里补装独立识别模块：

```bash
conda activate cosyvoice
cd /Users/mofacejojo/voiceclone
pip install -r requirements-asr.txt
```

## 启动

```bash
conda activate cosyvoice
cd /Users/mofacejojo/voiceclone
python voiceclone_webui.py
```

默认打开：

```text
http://127.0.0.1:8010
```

第一次点击“自动识别prompt文本”时，会下载或加载 faster-whisper 模型到：

```text
/Volumes/MACDATA/AI_Models/ASR/faster-whisper
```

## 可选参数

```bash
python voiceclone_webui.py \
  --port 8010 \
  --cosyvoice_root /Users/mofacejojo/CosyVoice \
  --model_dir /Volumes/MACDATA/AI_Models/CosyVoice/pretrained_models/CosyVoice2-0.5B \
  --asr_model_dir /Volumes/MACDATA/AI_Models/ASR/faster-whisper \
  --asr_device cpu \
  --asr_compute_type int8
```

Mac 上建议保持 `--asr_device cpu --asr_compute_type int8`，稳定优先。

## 说明

仓库不包含模型权重。CosyVoice2 和 faster-whisper 模型建议统一放在外置硬盘，避免占用系统盘。
