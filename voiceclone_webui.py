# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Liu Yue)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import os
import random
import sys

for proxy_key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
    os.environ.pop(proxy_key, None)
os.environ['NO_PROXY'] = 'localhost,127.0.0.1,::1'
os.environ['no_proxy'] = 'localhost,127.0.0.1,::1'


def add_cosyvoice_paths(cosyvoice_root):
    if not os.path.isdir(cosyvoice_root):
        raise FileNotFoundError(
            'CosyVoice源码目录不存在：{}。请用 --cosyvoice_root 指定，或设置 COSYVOICE_ROOT。'.format(cosyvoice_root)
        )
    matcha_root = os.path.join(cosyvoice_root, 'third_party', 'Matcha-TTS')
    if cosyvoice_root not in sys.path:
        sys.path.insert(0, cosyvoice_root)
    if matcha_root not in sys.path:
        sys.path.append(matcha_root)


import gradio as gr
import numpy as np
import torch
import torchaudio

inference_mode_list = ['3s极速复刻', '跨语种复刻', '自然语言控制']
instruct_dict = {
    '3s极速复刻': '1. 选择或录入prompt音频，最长60s\n2. 自动识别或手动输入prompt文本\n3. 点击生成音频按钮',
    '跨语种复刻': '1. 选择或录入prompt音频，最长60s\n2. 输入不同语言的合成文本\n3. 点击生成音频按钮',
    '自然语言控制': '1. 选择或录入prompt音频，最长60s\n2. 输入instruct文本，例如“用四川话说这句话<|endofprompt|>”\n3. 点击生成音频按钮',
}
stream_mode_list = [('否', False), ('是', True)]
asr_model_list = ['small', 'medium']
max_prompt_seconds = 60
_asr_models = {}


def generate_seed():
    seed = random.randint(1, 100000000)
    return {
        "__type__": "update",
        "value": seed
    }


def change_instruction(mode_checkbox_group):
    return instruct_dict[mode_checkbox_group]


def blank_audio():
    return (cosyvoice.sample_rate, default_data)


def normalize_text(value):
    return (value or '').strip()


def prompt_sample_rate(prompt_wav):
    try:
        return torchaudio.info(prompt_wav).sample_rate
    except Exception as e:
        logging.warning('failed to read prompt wav info %s: %s', prompt_wav, e)
        return None


def prompt_duration(prompt_wav):
    try:
        info = torchaudio.info(prompt_wav)
        if info.sample_rate <= 0:
            return None
        return info.num_frames / info.sample_rate
    except Exception as e:
        logging.warning('failed to read prompt wav duration %s: %s', prompt_wav, e)
        return None


def selected_prompt_wav(prompt_wav_upload, prompt_wav_record):
    if prompt_wav_upload is not None:
        return prompt_wav_upload
    if prompt_wav_record is not None:
        return prompt_wav_record
    return None


def local_asr_model_path(model_size):
    return os.path.join(args.asr_model_dir, model_size)


def get_asr_model(model_size):
    model_size = model_size if model_size in asr_model_list else 'small'
    key = (model_size, args.asr_device, args.asr_compute_type, args.asr_model_dir)
    if key in _asr_models:
        return _asr_models[key]

    try:
        from faster_whisper import WhisperModel
    except Exception as e:
        raise RuntimeError('缺少 faster-whisper，请先安装：pip install -r requirements-asr.txt。原始错误：{}'.format(e))

    os.makedirs(args.asr_model_dir, exist_ok=True)
    model_name_or_path = local_asr_model_path(model_size)
    if not os.path.isdir(model_name_or_path):
        model_name_or_path = model_size

    logging.info(
        'loading faster-whisper model %s, device=%s, compute_type=%s, download_root=%s',
        model_name_or_path,
        args.asr_device,
        args.asr_compute_type,
        args.asr_model_dir,
    )
    _asr_models[key] = WhisperModel(
        model_name_or_path,
        device=args.asr_device,
        compute_type=args.asr_compute_type,
        download_root=args.asr_model_dir,
    )
    return _asr_models[key]


def transcribe_prompt_text(prompt_wav_upload, prompt_wav_record, asr_model_size):
    prompt_wav = selected_prompt_wav(prompt_wav_upload, prompt_wav_record)
    if prompt_wav is None:
        gr.Warning('请先选择或录制prompt音频，再自动识别。')
        return ''

    duration = prompt_duration(prompt_wav)
    if duration is not None and duration > max_prompt_seconds:
        gr.Warning('prompt音频时长 {:.1f}s，超过 {}s。请先裁剪后再识别。'.format(duration, max_prompt_seconds))
        return ''

    try:
        model = get_asr_model(asr_model_size)
        segments, _ = model.transcribe(prompt_wav, beam_size=5, vad_filter=True)
        text = normalize_text(''.join(segment.text for segment in segments))
    except Exception as e:
        gr.Warning('自动识别失败：{}'.format(e))
        return ''

    if text == '':
        gr.Warning('没有识别到文本，请换一段更清晰的prompt音频。')
    else:
        gr.Info('已自动识别prompt文本。')
    return text


def generate_audio(tts_text, mode_checkbox_group, prompt_text, prompt_wav_upload, prompt_wav_record, instruct_text,
                   seed, stream, speed):
    tts_text = normalize_text(tts_text)
    prompt_text = normalize_text(prompt_text)
    instruct_text = normalize_text(instruct_text)
    seed = int(seed or 0)
    speed = float(speed or 1.0)
    prompt_wav = selected_prompt_wav(prompt_wav_upload, prompt_wav_record)
    if tts_text == '':
        gr.Warning('合成文本为空，请先输入需要合成的文本')
        yield blank_audio()
        return
    if mode_checkbox_group in ['自然语言控制']:
        if instruct_text == '':
            gr.Warning('您正在使用自然语言控制模式, 请输入instruct文本')
            yield blank_audio()
            return
        if hasattr(cosyvoice, 'inference_instruct2') and prompt_wav is None:
            gr.Warning('CosyVoice2 的自然语言控制需要提供prompt音频')
            yield blank_audio()
            return
    if mode_checkbox_group in ['跨语种复刻']:
        if instruct_text != '':
            gr.Info('您正在使用跨语种复刻模式, instruct文本会被忽略')
        if prompt_wav is None:
            gr.Warning('您正在使用跨语种复刻模式, 请提供prompt音频')
            yield blank_audio()
            return
        gr.Info('您正在使用跨语种复刻模式, 请确保合成文本和prompt文本为不同语言')
    if mode_checkbox_group in ['3s极速复刻', '跨语种复刻', '自然语言控制']:
        if prompt_wav is None:
            gr.Warning('prompt音频为空，您是否忘记输入prompt音频？')
            yield blank_audio()
            return
        sr = prompt_sample_rate(prompt_wav)
        if sr is not None and sr < prompt_sr:
            gr.Warning('prompt音频采样率{}低于{}，请换用16kHz及以上音频'.format(sr, prompt_sr))
            yield blank_audio()
            return
        duration = prompt_duration(prompt_wav)
        if duration is not None and duration > max_prompt_seconds:
            gr.Warning('prompt音频时长 {:.1f}s，超过 {}s，请裁剪后再生成。'.format(duration, max_prompt_seconds))
            yield blank_audio()
            return
    if mode_checkbox_group in ['3s极速复刻']:
        if prompt_text == '':
            gr.Warning('prompt文本为空，您是否忘记输入prompt文本？')
            yield blank_audio()
            return
        if instruct_text != '':
            gr.Info('您正在使用3s极速复刻模式，instruct文本会被忽略！')

    if mode_checkbox_group == '3s极速复刻':
        logging.info('get zero_shot inference request')
        set_all_random_seed(seed)
        for i in cosyvoice.inference_zero_shot(tts_text, prompt_text, prompt_wav, stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())
    elif mode_checkbox_group == '跨语种复刻':
        logging.info('get cross_lingual inference request')
        set_all_random_seed(seed)
        for i in cosyvoice.inference_cross_lingual(tts_text, prompt_wav, stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())
    else:
        logging.info('get instruct inference request')
        set_all_random_seed(seed)
        if hasattr(cosyvoice, 'inference_instruct2'):
            for i in cosyvoice.inference_instruct2(tts_text, instruct_text, prompt_wav, stream=stream, speed=speed):
                yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())
            return
        gr.Warning('当前模型不支持自然语言控制，请使用 CosyVoice2 模型。')
        yield blank_audio()


def main():
    default_mode = '3s极速复刻'
    with gr.Blocks(title='VoiceClone') as demo:
        gr.Markdown("### VoiceClone - 本地语音复刻")
        gr.Markdown("#### 基于 CosyVoice2，内置 faster-whisper small/medium 自动识别prompt文本，不依赖 OmniVoice。")

        tts_text = gr.Textbox(label="输入合成文本", lines=1, value="你好，这是一个独立运行的本地语音复刻版本。")
        with gr.Row():
            mode_checkbox_group = gr.Radio(choices=inference_mode_list, label='选择推理模式', value=default_mode)
            instruction_text = gr.Text(label="操作步骤", value=instruct_dict[default_mode], scale=2)
            stream = gr.Radio(choices=stream_mode_list, label='是否流式推理', value=stream_mode_list[0][1])
            speed = gr.Number(value=1, label="速度调节(仅支持非流式推理)", minimum=0.5, maximum=2.0, step=0.1)
            with gr.Column(scale=1):
                seed_button = gr.Button(value="\U0001F3B2")
                seed = gr.Number(value=0, label="随机推理种子")

        with gr.Row():
            prompt_wav_upload = gr.Audio(sources='upload', type='filepath', label='选择prompt音频文件，注意采样率不低于16kHz，最长60s')
            prompt_wav_record = gr.Audio(sources='microphone', type='filepath', label='录制prompt音频文件，最长60s')
        with gr.Row():
            prompt_text = gr.Textbox(label="输入prompt文本", lines=1, placeholder="可手动输入，也可以先选择prompt音频后点击右侧按钮自动识别...", value='', scale=4)
            asr_model_size = gr.Dropdown(choices=asr_model_list, value='small', label='识别模型', scale=1)
            transcribe_prompt_button = gr.Button("自动识别prompt文本", scale=1)
        instruct_text = gr.Textbox(label="输入instruct文本", lines=1, placeholder="请输入instruct文本.", value='')

        generate_button = gr.Button("生成音频")

        audio_output = gr.Audio(label="合成音频", autoplay=True, streaming=True)

        seed_button.click(generate_seed, inputs=[], outputs=seed)
        transcribe_prompt_button.click(transcribe_prompt_text,
                                       inputs=[prompt_wav_upload, prompt_wav_record, asr_model_size],
                                       outputs=[prompt_text])
        generate_button.click(generate_audio,
                              inputs=[tts_text, mode_checkbox_group, prompt_text, prompt_wav_upload, prompt_wav_record, instruct_text,
                                      seed, stream, speed],
                              outputs=[audio_output])
        mode_checkbox_group.change(fn=change_instruction, inputs=[mode_checkbox_group], outputs=[instruction_text])
    demo.queue(max_size=4, default_concurrency_limit=2)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share, show_error=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8010)
    parser.add_argument('--host', type=str, default='127.0.0.1')
    parser.add_argument('--share', action='store_true', help='create a public Gradio share link')
    parser.add_argument(
        '--cosyvoice_root',
        type=str,
        default=os.environ.get('COSYVOICE_ROOT', '/Users/mofacejojo/CosyVoice'),
        help='CosyVoice source directory',
    )
    parser.add_argument(
        '--model_dir',
        type=str,
        default='/Volumes/MACDATA/AI_Models/CosyVoice/pretrained_models/CosyVoice2-0.5B',
        help='local CosyVoice2 model directory or modelscope repo id',
    )
    parser.add_argument(
        '--asr_model_dir',
        type=str,
        default=os.environ.get('VOICECLONE_ASR_MODEL_DIR', '/Volumes/MACDATA/AI_Models/ASR/faster-whisper'),
        help='where faster-whisper small/medium models are cached',
    )
    parser.add_argument(
        '--asr_device',
        type=str,
        default=os.environ.get('VOICECLONE_ASR_DEVICE', 'cpu'),
        help='faster-whisper device, cpu is the safest value on Mac',
    )
    parser.add_argument(
        '--asr_compute_type',
        type=str,
        default=os.environ.get('VOICECLONE_ASR_COMPUTE_TYPE', 'int8'),
        help='faster-whisper compute type, int8 is recommended for Mac CPU',
    )
    args = parser.parse_args()

    add_cosyvoice_paths(args.cosyvoice_root)
    from cosyvoice.cli.cosyvoice import AutoModel
    from cosyvoice.utils.common import set_all_random_seed
    from cosyvoice.utils.file_utils import logging

    cosyvoice = AutoModel(model_dir=args.model_dir)
    prompt_sr = 16000
    default_data = np.zeros(cosyvoice.sample_rate)
    main()
