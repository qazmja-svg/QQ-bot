"""下载本地中文向量模型（bge-small-zh ONNX，约 95MB）。

不装也能跑，只是记忆检索退回关键词模式。
"""

from __future__ import annotations

import pathlib

import httpx

BASE = "https://hf-mirror.com/Xenova/bge-small-zh-v1.5/resolve/main/"
FILES = {
    "onnx/model.onnx": "model.onnx",
    "tokenizer.json": "tokenizer.json",
    "config.json": "config.json",
}


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    out = root / "data" / "models" / "bge-small-zh"
    out.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=300) as client:
        for src, name in FILES.items():
            target = out / name
            if target.exists() and target.stat().st_size:
                print(f"已有 {name}")
                continue
            print(f"下载 {src} …")
            with client.stream("GET", BASE + src) as resp:
                resp.raise_for_status()
                with target.open("wb") as handle:
                    for chunk in resp.iter_bytes(65536):
                        handle.write(chunk)
            print(f"完成 {name}（{target.stat().st_size} 字节）")
    print(f"模型就位：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
