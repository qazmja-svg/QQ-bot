"""玩笑/认真信号库：把“逗你/闹着玩”和“我是认真的/真生气”分开学。

聊天里纠正过、网上学到的词都会进来；识别时先查库，再用代码里的默认规则兜底。
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("signals")

KINDS = ("playful", "serious")
MAX_ITEMS = 200

DEFAULTS = {
    "playful": (
        "菜", "笨", "傻", "呆", "就这", "不行啊", "笑死", "哈哈哈", "草",
        "狗头", "doge", "逗你", "逗我", "逗你的", "开玩笑", "闹着玩",
        "别当真", "说着玩", "损你", "嘴硬", "小样", "阴阳", "离谱", "乐子",
    ),
    "serious": (
        "滚", "恶心", "讨厌你", "别理我", "别跟我说话", "拉黑", "分手",
        "认真的", "不是玩笑", "没开玩笑", "真的生气", "我很生气", "你过分",
        "受够了", "别再来烦我", "别闹",
    ),
}


class SignalBook:
    def __init__(self, root: Path) -> None:
        self.path = root / "data" / "signals.json"
        self.data: dict[str, list[dict[str, Any]]] = {
            "playful": [],
            "serious": [],
        }
        self._mtime: float | None = None
        self._load()

    def _load(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            mtime = -1.0
        if mtime == self._mtime:
            return
        self._mtime = mtime
        raw: Any = None
        if mtime >= 0:
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                raw = None
        for kind in KINDS:
            items = raw.get(kind) if isinstance(raw, dict) else None
            words: list[dict[str, Any]] = []
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        text = str(item.get("text") or "").strip()[:12]
                        if len(text) >= 1:
                            words.append(
                                {
                                    "text": text,
                                    "weight": float(item.get("weight") or 1.0),
                                    "ts": float(item.get("ts") or 0),
                                    "origin": str(item.get("origin") or "learned"),
                                }
                            )
            seen = {item["text"] for item in words}
            for text in DEFAULTS[kind]:
                if text not in seen:
                    words.append(
                        {"text": text, "weight": 1.0, "ts": 0.0, "origin": "seed"}
                    )
            self.data[kind] = words[-MAX_ITEMS:]
        if mtime < 0:
            self._save()

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(self.data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.path)
            self._mtime = self.path.stat().st_mtime
        except OSError:
            log.debug("写语气信号库失败", exc_info=True)

    def add(self, kind: str, text: str, origin: str = "chat") -> bool:
        if kind not in KINDS:
            return False
        self._load()
        text = (text or "").strip()[:12]
        if len(text) < 1:
            return False
        words = self.data[kind]
        for item in words:
            if item["text"] == text:
                item["weight"] = min(3.0, float(item.get("weight", 1.0)) + 0.3)
                item["ts"] = time.time()
                self._save()
                return False
        words.append(
            {"text": text, "weight": 1.0, "ts": time.time(), "origin": origin}
        )
        words.sort(key=lambda item: (item["weight"], item["ts"]), reverse=True)
        self.data[kind] = words[:MAX_ITEMS]
        self._save()
        return True

    def remove(self, kind: str, text: str) -> bool:
        if kind not in KINDS:
            return False
        self._load()
        before = len(self.data[kind])
        self.data[kind] = [
            item for item in self.data[kind] if item["text"] != text
        ]
        if len(self.data[kind]) != before:
            self._save()
            return True
        return False

    def words(self, kind: str) -> list[str]:
        self._load()
        items = sorted(
            self.data.get(kind) or [],
            key=lambda item: (item["weight"], item["ts"]),
            reverse=True,
        )
        return [str(item["text"]) for item in items]

    def matches(self, text: str, kind: str) -> bool:
        if not text:
            return False
        lowered = text.lower()
        return any(word.lower() in lowered for word in self.words(kind))
