from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
from pathlib import Path

from PIL import Image

log = logging.getLogger("visual")


class VisualFeed:
    """把"她刚看到的画面"写到 data/visual，看板直接读。"""

    def __init__(self, root: Path) -> None:
        self.dir = root / "data" / "visual"
        self._lock = threading.Lock()
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    def _write_meta(self, kind: str, label: str, source: str) -> None:
        meta = {
            "label": label[:120],
            "source": source,
            "ts": time.time(),
        }
        tmp = self.dir / f"{kind}.json.tmp"
        try:
            tmp.write_text(
                json.dumps(meta, ensure_ascii=False), encoding="utf-8"
            )
            os.replace(tmp, self.dir / f"{kind}.json")
        except OSError:
            log.debug("视觉状态写入失败", exc_info=True)

    def record_bytes(
        self,
        data: bytes,
        label: str,
        source: str = "vision",
        kind: str = "last",
    ) -> None:
        if not data:
            return
        try:
            image = Image.open(io.BytesIO(data))
            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            if image.width > 1280:
                ratio = 1280 / float(image.width)
                image = image.resize(
                    (1280, max(1, int(image.height * ratio)))
                )
            tmp = self.dir / f"{kind}.tmp.jpg"
            with self._lock:
                image.save(tmp, "JPEG", quality=80)
                os.replace(tmp, self.dir / f"{kind}.jpg")
                self._write_meta(kind, label, source)
        except Exception:
            log.debug("记录视觉画面失败", exc_info=True)

    def record_path(
        self,
        path: Path,
        label: str,
        source: str = "vision",
        kind: str = "last",
    ) -> None:
        try:
            self.record_bytes(Path(path).read_bytes(), label, source, kind)
        except OSError:
            log.debug("读取视觉画面失败", exc_info=True)

    def commit_live(self, tmp: Path, label: str, source: str = "browser") -> None:
        try:
            with self._lock:
                os.replace(tmp, self.dir / "live.jpg")
                self._write_meta("live", label, source)
        except OSError:
            log.debug("更新实时画面失败", exc_info=True)


def read_meta(folder: Path, kind: str) -> dict[str, object] | None:
    path = folder / f"{kind}.json"
    image = folder / f"{kind}.jpg"
    try:
        if not image.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    return {
        "kind": kind,
        "label": str(raw.get("label") or ""),
        "source": str(raw.get("source") or ""),
        "ts": float(raw.get("ts") or 0),
        "age": max(0.0, time.time() - image.stat().st_mtime),
        "file": image,
    }
