"""本地中文向量模型（bge-small-zh，ONNX），给记忆做语义检索。

模型放在 data/models/bge-small-zh/，缺席就自动退回纯关键词检索。
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger("embedding")

DIM = 512
MODEL_DIR = "data/models/bge-small-zh"


class Embedder:
    def __init__(self, root: Path) -> None:
        self.dir = root / MODEL_DIR
        self._session: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()
        self._failed = False

    @property
    def available(self) -> bool:
        return (self.dir / "model.onnx").exists() and (
            self.dir / "tokenizer.json"
        ).exists()

    @property
    def ready(self) -> bool:
        return self._session is not None

    def _load(self) -> bool:
        if self._session is not None:
            return True
        if self._failed or not self.available:
            return False
        with self._lock:
            if self._session is not None:
                return True
            try:
                import onnxruntime as ort
                import tokenizers

                self._session = ort.InferenceSession(
                    str(self.dir / "model.onnx"),
                    providers=["CPUExecutionProvider"],
                )
                tokenizer = tokenizers.Tokenizer.from_file(
                    str(self.dir / "tokenizer.json")
                )
                tokenizer.enable_truncation(max_length=128)
                tokenizer.enable_padding()
                self._tokenizer = tokenizer
                log.info("向量模型已加载：%s", self.dir.name)
                return True
            except Exception:
                log.exception("向量模型加载失败，改用关键词检索")
                self._failed = True
                return False

    def encode(self, texts: list[str]) -> Any:
        """返回 L2 归一化后的 float32 矩阵；模型不可用时返回 None。"""
        if not texts or not self._load():
            return None
        import numpy as np

        try:
            batch = self._tokenizer.encode_batch(
                [text[:400] or "空" for text in texts]
            )
            ids = np.array([item.ids for item in batch], dtype=np.int64)
            mask = np.array(
                [item.attention_mask for item in batch], dtype=np.int64
            )
            feeds = {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            }
            out = self._session.run(None, feeds)[0]
            # bge 用 CLS 位的向量
            vecs = np.asarray(out[:, 0, :], dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return vecs / norms
        except Exception:
            log.exception("向量编码失败")
            return None


_embedder: Embedder | None = None


def get_embedder(root: Path) -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder(root)
    return _embedder
