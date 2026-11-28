"""示例城的世界：学校、课程表、同学邻居。

设定全在 data/world.json；这里只负责回答“现在几点、在上什么课、跟谁在一起”。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _load(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _minutes(text: str) -> int:
    try:
        hour, minute = (int(part) for part in str(text).split(":", 1))
    except (TypeError, ValueError):
        return 0
    return hour * 60 + minute


def free_text(root: Path, limit: int = 1600) -> str:
    """用户自己写的世界观（data/world.md），一段话也行。"""
    for name in ("world.md", "world.txt"):
        path = root / "data" / name
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if text:
            return text[:limit]
    return ""


class World:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.data = _load(path)

    @property
    def ready(self) -> bool:
        return bool(self.data.get("school"))

    def _weekday_key(self, local: time.struct_time) -> str:
        return WEEKDAYS[local.tm_wday]

    def current(self, now: float | None = None) -> dict[str, Any]:
        if not self.ready:
            return {}
        local = time.localtime(now or time.time())
        key = self._weekday_key(local)
        weekday = str((self.data.get("weekday_names") or {}).get(key) or key)
        minutes = local.tm_hour * 60 + local.tm_min
        periods = self.data.get("periods") or []
        table = (self.data.get("timetable") or {}).get(key) or []
        school_days = key in ("mon", "tue", "wed", "thu", "fri")
        period = None
        subject = ""
        for item in periods:
            start = _minutes(item.get("start"))
            end = _minutes(item.get("end"))
            if start <= minutes < end:
                period = item
                index = int(item.get("index") or 0)
                if index < len(table):
                    subject = str(table[index])
                break
        in_school = bool(
            school_days and 8 * 60 <= minutes < 16 * 60 + 5
        )
        return {
            "weekday": weekday,
            "key": key,
            "clock": f"{local.tm_hour:02d}:{local.tm_min:02d}",
            "school_day": school_days,
            "in_school": in_school,
            "period": period,
            "subject": subject,
            "lunch": bool(period and period.get("name") == "午休"),
        }

    def block(self, now: float | None = None) -> str:
        """给提示词用的一小段：现在在哪、在上什么课、周围有谁。"""
        custom = free_text(self.path.parent.parent)
        info = self.current(now)
        if not info and not custom:
            return ""
        lines: list[str] = []
        if custom:
            lines.append("\n【世界观（你自己写的）】\n" + custom + "\n")
        if not info:
            return "\n".join(lines) + "\n"
        school = self.data.get("school") or {}
        lines.append("\n【你在哪】")
        head = f"- 今天是{info['weekday']}，现在 {info['clock']}。"
        if info["school_day"]:
            period = info.get("period")
            if info["lunch"]:
                head += "午休，可以在教室趴一会儿，或者去食堂。"
            elif period and info.get("subject"):
                head += (
                    f"{period.get('name')}，{info['subject']}"
                    f"（{period.get('start')}–{period.get('end')}）。"
                )
                if info["in_school"]:
                    head += "你在教室，靠窗第三排。"
            elif info["in_school"]:
                head += "课间，教室里吵。"
            else:
                head += "已经放学了，你在 302 的房间里。"
        else:
            head += "周末，不上课。"
        lines.append(head)
        people = self.data.get("people") or []
        names = "、".join(
            f"{p.get('name')}（{p.get('role')}）" for p in people[:6]
        )
        if names:
            lines.append("- 你身边的人：" + names + "。")
        places = self.data.get("places") or []
        if places:
            lines.append(
                "- 常去的地方：" + "、".join(str(p.get("name")) for p in places) + "。"
            )
        if school.get("class"):
            lines.append(
                f"- 你是{school.get('name')}{school.get('class')}的学生，学号 {school.get('student_no')}。"
            )
        return "\n".join(lines) + "\n"

    def in_class(self, now: float | None = None) -> bool:
        info = self.current(now)
        return bool(info.get("in_school") and not info.get("lunch"))
