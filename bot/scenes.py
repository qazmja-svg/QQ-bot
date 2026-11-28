"""分享与接梗的场景笔记：别人转发时怎么起头、收到梗图/链接怎么接。

和通用说话习惯分开存，避免把“短感叹/只丢链接”混进日常句子里；
只学方式，不收具体台词。
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from .util import jaccard, tokenize

log = logging.getLogger("scenes")

SCENES = (
    "sharing",
    "reaction",
    "comfort",
    "praise",
    "tease",
    "request",
    "apology",
    "goodnews",
)

SCENE_LABELS = {
    "sharing": "转发/丢链接",
    "reaction": "收到梗图/链接",
    "comfort": "对方难过/抱怨",
    "praise": "被夸",
    "tease": "被调侃/被损",
    "request": "别人求助/让自己做事",
    "apology": "道歉/被道歉",
    "goodnews": "对方分享好消息",
}
MAX_PER_SCENE = 20
SEED_FILE = "seed_scenes.json"
BAD_SCENE_RE = re.compile(
    r"[“”「」]"
    r"|直说|不饶|讨饶|回一句|说一句|接一句|顶一句|补一句|带一句|"
    r"语气放平|说完就收|不辩解|话短"
    r"|遇到.{0,8}就(?:回|说|发|丢)"
    r"|每(?:次|当).{0,8}就(?:回|说|发|丢)"
    r"|先.{0,12}(?:再|然后|接着|后)"
    r"|(?:说|应|回|笑|接|问|丢|聊).{0,8}再"
    r"|先(?:说|问|笑|接|丢|应|回|讲)"
    r"|再(?:说|问|补|接|回|笑|丢|聊)"
    r"|(?:说|应|回|笑|接|问|丢|聊)完"
    r"|然后|接着|第一步|第二步"
)


class SceneNotes:
    def __init__(self, root: Path) -> None:
        self.path = root / "data" / "style_scenes.json"
        self.data: dict[str, list[dict[str, Any]]] = {
            scene: [] for scene in SCENES
        }
        self._mtime = -1.0
        self._seeded = False
        self._load()

    def _load(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            if not self._seeded:
                self._load_seed()
                self._seeded = True
            return
        if mtime == self._mtime:
            return
        self._mtime = mtime
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, dict):
            return
        for scene in SCENES:
            items = raw.get(scene)
            if not isinstance(items, list):
                continue
            notes: list[dict[str, Any]] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                text = str(item.get("text") or "").strip()[:80]
                if len(text) < 6:
                    continue
                notes.append(
                    {
                        "text": text,
                        "weight": float(item.get("weight") or 1.0),
                        "ts": float(item.get("ts") or 0),
                        "origin": str(item.get("origin") or "web"),
                    }
                )
            self.data[scene] = notes[-MAX_PER_SCENE:]

    def _load_seed(self) -> None:
        """没有自己的场景笔记时，从 data/seed_scenes.json 继承通用版。"""
        if (self.path.parent / "seed_disabled.flag").exists():
            return
        try:
            raw = json.loads(
                (self.path.parent / SEED_FILE).read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            return
        scenes = raw.get("scenes") if isinstance(raw, dict) else raw
        if not isinstance(scenes, dict):
            return
        for scene in SCENES:
            items = scenes.get(scene)
            if not isinstance(items, list):
                continue
            notes: list[dict[str, Any]] = []
            for item in items:
                text = str(
                    item.get("text") if isinstance(item, dict) else item or ""
                ).strip()[:80]
                if len(text) < 6 or BAD_SCENE_RE.search(text):
                    continue
                notes.append(
                    {"text": text, "weight": 1.0, "ts": 0.0, "origin": "seed"}
                )
            self.data[scene] = notes[-MAX_PER_SCENE:]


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
            log.debug("写场景笔记失败", exc_info=True)

    def add(self, scene: str, text: str, origin: str = "web") -> bool:
        if scene not in SCENES:
            return False
        self._load()
        text = (text or "").strip()[:80]
        if len(text) < 6 or BAD_SCENE_RE.search(text):
            return False
        notes = self.data[scene]
        tokens = set(tokenize(text))
        for note in notes:
            if jaccard(tokens, set(tokenize(note["text"]))) > 0.6:
                note["weight"] = min(3.0, float(note.get("weight", 1.0)) + 0.2)
                note["ts"] = time.time()
                self._save()
                return False
        notes.append(
            {
                "text": text,
                "weight": 1.0,
                "ts": time.time(),
                "origin": origin,
            }
        )
        notes.sort(key=lambda item: (item["weight"], item["ts"]), reverse=True)
        self.data[scene] = notes[:MAX_PER_SCENE]
        self._save()
        return True

    def prune(self) -> int:
        """清掉“先…再…”这类流程笔记，只留方向性的说法。"""
        self._load()
        removed = 0
        for scene in SCENES:
            kept = []
            for note in self.data.get(scene) or []:
                if BAD_SCENE_RE.search(str(note.get("text") or "")):
                    removed += 1
                    continue
                kept.append(note)
            self.data[scene] = kept
        if removed:
            self._save()
        return removed

    def notes(self, scene: str, limit: int = 4) -> list[str]:
        self._load()
        items = sorted(
            self.data.get(scene) or [],
            key=lambda item: (item["weight"], item["ts"]),
            reverse=True,
        )
        return [str(item["text"]) for item in items[:limit]]

    def block(self, scene: str, title: str) -> str:
        notes = self.notes(scene)
        if not notes:
            return ""
        return f"【{title}】\n" + "\n".join(f"- {note}" for note in notes)
