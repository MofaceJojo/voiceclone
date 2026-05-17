#!/bin/zsh
set -e

export NO_PROXY="localhost,127.0.0.1,::1"
export no_proxy="localhost,127.0.0.1,::1"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

if [ ! -d "/Volumes/MACDATA" ]; then
  echo "没有找到外置硬盘 /Volumes/MACDATA，请先连接 MACDATA。"
  read -r "?按回车退出..."
  exit 1
fi

if [ ! -d "/Users/mofacejojo/CosyVoice" ]; then
  echo "没有找到 /Users/mofacejojo/CosyVoice，请先准备 CosyVoice 源码。"
  read -r "?按回车退出..."
  exit 1
fi

if [ ! -d "/Volumes/MACDATA/AI_Models/CosyVoice/pretrained_models/CosyVoice2-0.5B" ]; then
  echo "没有找到 CosyVoice2 模型目录。"
  read -r "?按回车退出..."
  exit 1
fi

source "/Users/mofacejojo/miniforge3/etc/profile.d/conda.sh"
conda activate cosyvoice

cd "/Users/mofacejojo/voiceclone"

(sleep 5 && open "http://127.0.0.1:8010") &

python voiceclone_webui.py \
  --host 127.0.0.1 \
  --port 8010 \
  --cosyvoice_root "/Users/mofacejojo/CosyVoice" \
  --model_dir "/Volumes/MACDATA/AI_Models/CosyVoice/pretrained_models/CosyVoice2-0.5B" \
  --asr_model_dir "/Volumes/MACDATA/AI_Models/ASR/faster-whisper" \
  --asr_device cpu \
  --asr_compute_type int8
