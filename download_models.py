#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键下载正统官方原版纯 CPU 中文 ASR 模型 + Silero VAD（默认走国内 hf-mirror.com 加速，自动避开方言微调坑）
用法：
  python3 download_models.py sensevoice
  python3 download_models.py paraformer
  python3 download_models.py qwen3asr
  python3 download_models.py vad
  python3 download_models.py all
"""
import concurrent.futures
import gzip
import os
import sys
import time
import urllib.request

MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
OUT_BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# 全部锁定正统官方原版，避开 2025-09-09(粤语微调) 与 2025-10-07(四川话微调)
SPECS = {
    "sensevoice": (
        "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        ["tokens.txt", "model.int8.onnx"],
    ),
    "paraformer": (
        "csukuangfj/sherpa-onnx-paraformer-zh-2023-09-14",
        ["tokens.txt", "model.int8.onnx"],
    ),
    "qwen3asr": (
        "csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
        [
            "conv_frontend.onnx",
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "tokenizer/vocab.json",
            "tokenizer/merges.txt",
            "tokenizer/tokenizer_config.json",
        ],
    ),
    "vad": (
        "TelegramMessenger/TinyASR",
        ["models/silero_vad.onnx.gz"],
    ),
}


def download_file(url: str, dst: str, workers: int = 8):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        final_url = r.geturl()
        total = int(r.headers.get("Content-Length", "0"))
        ar = r.headers.get("Accept-Ranges", "")

    if os.path.exists(dst) and total > 0 and os.path.getsize(dst) == total:
        print(f"[SKIP] {dst} ({total/1024/1024:.1f} MB)")
        return

    t0 = time.time()
    if total < 4 * 1024 * 1024 or "bytes" not in ar.lower():
        req = urllib.request.Request(final_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
            f.write(r.read())
        print(f"[OK] {os.path.basename(dst)} ({os.path.getsize(dst)/1024:.1f} KB, {time.time()-t0:.1f}s)")
        return

    chunk = 4 * 1024 * 1024
    ranges = [(i, min(i + chunk - 1, total - 1)) for i in range(0, total, chunk)]
    tmp = dst + ".part"
    with open(tmp, "wb") as f:
        f.truncate(total)

    def fetch(rng):
        s, e = rng
        for attempt in range(6):
            try:
                req = urllib.request.Request(final_url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={s}-{e}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if len(data) != (e - s + 1):
                    raise IOError("short read")
                return s, data
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(2 * (attempt + 1))

    done = 0
    with open(tmp, "r+b") as f, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for s, data in ex.map(fetch, ranges):
            f.seek(s)
            f.write(data)
            done += len(data)
            if done == total or done // (40 * 1024 * 1024) != (done - len(data)) // (40 * 1024 * 1024):
                print(f"  {os.path.basename(dst)}: {done/1024/1024:.1f}/{total/1024/1024:.1f} MB", flush=True)
    os.replace(tmp, dst)
    print(f"[OK] {os.path.basename(dst)} ({total/1024/1024:.1f} MB, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    pick = sys.argv[1] if len(sys.argv) > 1 else "sensevoice"
    targets = list(SPECS.keys()) if pick == "all" else [pick]
    for name in targets:
        if name not in SPECS:
            raise SystemExit(f"未知模型 {name}，可选: sensevoice | paraformer | qwen3asr | vad | all")
        repo, files = SPECS[name]
        print(f"=== 下载 {name} ({repo}) ===")
        for fn in files:
            url = f"{MIRROR}/{repo}/resolve/main/{fn}"
            if name == "vad" and fn.endswith(".gz"):
                gz_dst = os.path.join(OUT_BASE, os.path.basename(fn))
                final_dst = gz_dst[:-3]
                if os.path.exists(final_dst) and os.path.getsize(final_dst) > 100000:
                    print(f"[SKIP] {final_dst}")
                    continue
                download_file(url, gz_dst)
                with gzip.open(gz_dst, "rb") as f_in, open(final_dst, "wb") as f_out:
                    f_out.write(f_in.read())
                os.remove(gz_dst)
                print(f"[OK] 解压完成 -> {final_dst} ({os.path.getsize(final_dst)/1024/1024:.2f} MB)")
            else:
                dst = os.path.join(OUT_BASE, name, fn)
                download_file(url, dst)
