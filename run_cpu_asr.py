#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
不用显卡！纯 CPU 离线中文语音转文字（支持 SenseVoice / Paraformer-zh / Qwen3-ASR 0.6B）
支持可选 Silero VAD 自动切片：彻底解决长录音(>25s)被腰斩或吞字问题。

依赖：pip install -r requirements.txt
用法：
  # 短录音直接转写
  python3 run_cpu_asr.py sensevoice ./models/sensevoice demo.wav

  # 长录音挂载 Silero VAD 自动分段 + 输出时间戳（强烈推荐）
  python3 run_cpu_asr.py qwen3asr ./models/qwen3asr meeting.wav --vad ./models/silero_vad.onnx
"""
import argparse
import os
import time
import numpy as np
import soundfile as sf
import sherpa_onnx


def load_recognizer(kind: str, model_dir: str, threads: int = 4, hotwords: str = ""):
    if kind == "sensevoice":
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=os.path.join(model_dir, "model.int8.onnx"),
            tokens=os.path.join(model_dir, "tokens.txt"),
            num_threads=threads,
            provider="cpu",
            language="auto",
            use_itn=True,
        )
    if kind == "paraformer":
        return sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=os.path.join(model_dir, "model.int8.onnx"),
            tokens=os.path.join(model_dir, "tokens.txt"),
            num_threads=threads,
            provider="cpu",
        )
    if kind == "qwen3asr":
        return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=os.path.join(model_dir, "conv_frontend.onnx"),
            encoder=os.path.join(model_dir, "encoder.int8.onnx"),
            decoder=os.path.join(model_dir, "decoder.int8.onnx"),
            tokenizer=os.path.join(model_dir, "tokenizer"),
            num_threads=threads,
            provider="cpu",
            max_total_len=1024,
            max_new_tokens=384,
            hotwords=hotwords,
        )
    raise SystemExit("模型类型请填: sensevoice | paraformer | qwen3asr")


def read_mono_16k(wav_path: str):
    samples, sr = sf.read(wav_path, dtype="float32")
    if samples.ndim > 1:
        samples = samples[:, 0]
    if sr != 16000:
        raise SystemExit(
            f"当前音频采样率为 {sr}Hz，请先转为 16kHz 单声道 WAV：\n"
            f"  ffmpeg -i {wav_path} -ar 16000 -ac 1 out_16k.wav"
        )
    return samples, sr


def main():
    ap = argparse.ArgumentParser(description="纯 CPU 离线中文语音转文字（支持 Silero VAD 长录音切片）")
    ap.add_argument("kind", choices=["sensevoice", "paraformer", "qwen3asr"], help="模型类型")
    ap.add_argument("model_dir", help="模型权重目录")
    ap.add_argument("wav", help="16kHz 单声道 WAV 音频路径")
    ap.add_argument("--threads", type=int, default=4, help="CPU 线程数（默认 4）")
    ap.add_argument("--vad", default="", help="silero_vad.onnx 路径（超过 25 秒长录音务必启用）")
    ap.add_argument("--hotwords", default="", help="Qwen3-ASR 逗号分隔热词（可选）")
    args = ap.parse_args()

    rec = load_recognizer(args.kind, args.model_dir, threads=args.threads, hotwords=args.hotwords)
    samples, sr = read_mono_16k(args.wav)
    dur = len(samples) / float(sr)

    t0 = time.perf_counter()
    if args.vad:
        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = args.vad
        vad_cfg.silero_vad.min_silence_duration = 0.4
        vad_cfg.silero_vad.min_speech_duration = 0.25
        vad_cfg.silero_vad.max_speech_duration = 20.0
        vad_cfg.sample_rate = sr
        vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=120)
        win = vad_cfg.silero_vad.window_size
        for i in range(0, len(samples), win):
            chunk = samples[i : i + win]
            if len(chunk) < win:
                chunk = np.pad(chunk, (0, win - len(chunk)))
            vad.accept_waveform(chunk)
        vad.flush()

        lines = []
        while not vad.empty():
            seg = vad.front
            s_sec = seg.start / float(sr)
            e_sec = s_sec + len(seg.samples) / float(sr)
            st = rec.create_stream()
            st.accept_waveform(sr, seg.samples)
            rec.decode_stream(st)
            txt = st.result.text.strip()
            if txt:
                lines.append(f"[{s_sec:6.1f}s -> {e_sec:6.1f}s] {txt}")
            vad.pop()
        dt = time.perf_counter() - t0
        print(f"[{args.kind}+VAD] 音频 {dur:.2f}s | 耗时 {dt:.3f}s | {dur/dt:.1f}x 实时 | 分段 {len(lines)}")
        print("\n".join(lines))
    else:
        st = rec.create_stream()
        st.accept_waveform(sr, samples)
        rec.decode_stream(st)
        dt = time.perf_counter() - t0
        print(f"[{args.kind}] 音频 {dur:.2f}s | 耗时 {dt:.3f}s | {dur/dt:.1f}x 实时")
        print(st.result.text.strip())


if __name__ == "__main__":
    main()
