"""群名/别名簿：把群号、群名和常用叫法对应起来，方便“去摸鱼群说...”这类指令。"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from .util import jaccard, tokenize

log = logging.getLogger("groups")


class GroupBook:
    def __init__(self, root: Path) -> None:
        self.path = root / "data" / "groups.json"
        self.data: dict[str, dict[str, Any]] = {}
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
        data: dict[str, dict[str, Any]] = {}
        if isinstance(raw, dict):
            for gid, item in raw.items():
                gid = str(gid).strip()
                if not gid.isdigit() or not isinstance(item, dict):
                    continue
                data[gid] = {
                    "name": str(item.get("name") or "").strip()[:40],
                    "aliases": [
                        str(a).strip()[:20]
                        for a in item.get("aliases") or []
                        if str(a).strip()
                    ][:10],
                    "updated": float(item.get("updated") or 0),
                }
        self.data = data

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
            log.debug("写群簿失败", exc_info=True)

    def update_many(self, groups: dict[str, str]) -> int:
        self._load()
        changed = 0
        for gid, name in (groups or {}).items():
            gid = str(gid).strip()
            if not gid.isdigit():
                continue
            item = self.data.setdefault(
                gid, {"name": "", "aliases": [], "updated": 0.0}
            )
            name = str(name or "").strip()[:40]
            if name and item.get("name") != name:
                item["name"] = name
                item["updated"] = time.time()
                changed += 1
        if changed:
            self._save()
        return changed

    def set_name(self, gid: str, name: str) -> bool:
        self._load()
        gid = str(gid).strip()
        if not gid.isdigit() or not name.strip():
            return False
        item = self.data.setdefault(
            gid, {"name": "", "aliases": [], "updated": 0.0}
        )
        item["name"] = name.strip()[:40]
        item["updated"] = time.time()
        self._save()
        return True

    def add_alias(self, gid: str, alias: str) -> bool:
        self._load()
        gid = str(gid).strip()
        alias = (alias or "").strip()[:20]
        if not gid.isdigit() or not alias:
            return False
        item = self.data.setdefault(
            gid, {"name": "", "aliases": [], "updated": 0.0}
        )
        aliases = item.setdefault("aliases", [])
        if alias not in aliases:
            aliases.append(alias)
            item["updated"] = time.time()
            self._save()
        return True

    def label(self, gid: str) -> str:
        item = self.data.get(str(gid)) or {}
        name = str(item.get("name") or "").strip()
        return name or str(gid)

    @staticmethod
    def _norm(text: str) -> str:
        text = (text or "").strip().lower()
        text = re.sub(r"[「」『』“”\"'（）()]", "", text)
        text = re.sub(r"(那个|这个|我们的|群聊|群里|群|的)", "", text)
        return text.strip(" ，,。:：")

    def find_in_text(self, text: str) -> str | None:
        """从一句话里找群名/别名，优先更长的名字。"""
        self._load()
        text = text or ""
        hits: list[tuple[int, str]] = []
        for gid, item in self.data.items():
            names = [str(item.get("name") or "")] + list(
                item.get("aliases") or []
            )
            for name in names:
                key = str(name).strip()
                if len(key) >= 2 and key in text:
                    hits.append((len(key), gid))
        if not hits:
            return None
        hits.sort(reverse=True)
        return hits[0][1]

    def resolve(self, target: str) -> tuple[str | None, str]:
        """返回 (群号, 错误)；找不到或有多个候选时返回 None。"""
        self._load()
        target = (target or "").strip().strip("「」『』“”\"'")
        if not target:
            return None, "要写群名或群号"
        if re.fullmatch(r"\d{5,12}", target):
            return target, ""
        norm = self._norm(target)
        if not norm:
            return None, "要写群名或群号"
        scores: list[tuple[float, str]] = []
        for gid, item in self.data.items():
            names = [str(item.get("name") or "")] + list(
                item.get("aliases") or []
            )
            best = 0.0
            for name in names:
                key = self._norm(name)
                if not key:
                    continue
                if key == norm:
                    best = max(best, 1.0)
                elif key in norm or norm in key:
                    best = max(best, 0.8)
                else:
                    score = jaccard(set(tokenize(norm)), set(tokenize(key)))
                    best = max(best, score)
            if best > 0:
                scores.append((best, gid))
        scores.sort(key=lambda pair: pair[0], reverse=True)
        if not scores:
            known = "、".join(
                f"{self.label(gid)}({gid})" for gid in list(self.data)[:5]
            )
            return None, (
                f"没找到叫“{target}”的群。"
                + (f"我知道的群：{known}" if known else "给我群号也行。")
            )
        top = scores[0][0]
        best = [gid for score, gid in scores if score >= top and score > 0.5]
        if len(best) > 1:
            names = "、".join(f"{self.label(gid)}({gid})" for gid in best[:5])
            return None, f"有好几个像的：{names}，你说的是哪个？"
        return best[0], ""
