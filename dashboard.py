from __future__ import annotations

import argparse
import json
import re
import socket
import sqlite3
import sys
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LOG_FILE = DATA / "bot.log"
PORT = 8848
sys.path.insert(0, str(ROOT))

from bot.visual import read_meta

MODULE_LABELS = {
    "chat": "聊天",
    "life": "自己的事",
    "learning": "琢磨事",
    "proactive": "主动消息",
    "social": "QQ空间",
    "share": "分享",
    "browser": "上网",
    "draw": "画图",
    "pydraw": "画图",
    "vision": "看图",
    "speech": "学说话",
    "tieba": "贴吧",
    "game": "玩游戏",
    "onebot": "QQ",
}
SKIP_LOG = (
    "调度已启动",
    "已连接 NapCat",
    "生命周期事件",
    "QQ 接入模式",
    "收到停止信号",
    "机器人账号",
    "浏览器已启动",
    "实时画面已启动",
    "过几分钟再回报",
    "启动时补记了刚才的承诺",
)
LOG_RE = re.compile(
    r"^(\d{2}:\d{2}:\d{2})\s+(INFO|WARNING|ERROR)\s+(\S+)\s+(.*)$"
)


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):

        return default


STYLE_QUEUE = DATA / "style_delete.jsonl"


def _pending_style_deletions() -> int:
    try:
        return sum(
            1 for line in STYLE_QUEUE.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    except OSError:
        return 0


def _save_feedback(payload: dict[str, Any]) -> bool:
    """看板上点“像人/像AI”，直接写进反馈表，给重写和判官当样本。"""
    try:
        label = 1 if int(payload.get("label") or 0) >= 0 else -1
    except (TypeError, ValueError):
        return False
    text = str(payload.get("text") or "").strip()
    scope = str(payload.get("scope") or "").strip()
    if not text or not scope or len(text) > 400:
        return False
    try:
        message_id = int(payload.get("id") or 0)
    except (TypeError, ValueError):
        message_id = 0
    conn = _connect()
    if conn is None:
        return False
    try:
        existing = (
            conn.execute(
                "SELECT id FROM feedback WHERE message_id = ?", (message_id,)
            ).fetchone()
            if message_id
            else None
        )
        with conn:
            if existing:
                conn.execute(
                    "UPDATE feedback SET label = ?, text = ?, ts = ? WHERE id = ?",
                    (label, text, time.time(), int(existing["id"])),
                )
            else:
                conn.execute(
                    "INSERT INTO feedback(scope, message_id, text, label, note, ts)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (scope, message_id or None, text, label, "看板", time.time()),
                )
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def _delete_feedback(payload: dict[str, Any]) -> bool:
    try:
        item_id = int(payload.get("id") or 0)
    except (TypeError, ValueError):
        return False
    if not item_id:
        return False
    conn = _connect()
    if conn is None:
        return False
    try:
        with conn:
            conn.execute("DELETE FROM feedback WHERE id = ?", (item_id,))
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def _delete_style_note(text: str) -> tuple[bool, bool]:
    """返回 (是否排进队列, 是否当场生效)。Bot 在跑时不能直接改文件，会被它内存覆盖。"""
    from bot.config import load_config
    from bot.persona import Persona

    cfg = load_config()
    running = False
    try:
        from botctl import _alive, _read_pid

        pid = _read_pid()
        running = bool(pid and _alive(pid))
    except Exception:
        running = False

    if running:
        try:
            STYLE_QUEUE.parent.mkdir(parents=True, exist_ok=True)
            with STYLE_QUEUE.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps({"text": text, "ts": time.time()}, ensure_ascii=False) + "\n"
                )
            return True, False
        except OSError:
            return False, False

    persona = Persona.load(cfg.persona, cfg.persona_path)
    before = len(persona.style_notes)
    persona.style_notes = [
        note for note in persona.style_notes if str(note.get("text")) != text
    ]
    if len(persona.style_notes) == before:
        return False, False
    persona.save()
    return False, True


def _connect() -> sqlite3.Connection | None:
    path = DATA / "bot.db"
    if not path.exists():
        return None
    try:
        conn = sqlite3.connect(str(path), timeout=3)
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error:
        return None


def _ago(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return "刚刚"
    if seconds < 3600:
        return f"{seconds // 60} 分钟前"
    if seconds < 86400:
        return f"{seconds // 3600} 小时前"
    return f"{seconds // 86400} 天前"


def _log_entries(now: datetime, name: str = "") -> list[dict[str, Any]]:
    if not LOG_FILE.exists():
        return []
    try:
        with LOG_FILE.open("r", encoding="utf-8", errors="replace") as fh:
            lines = deque(fh, maxlen=500)
    except OSError:
        return []
    entries = []
    for raw in lines:
        match = LOG_RE.match(raw.strip())
        if not match:
            continue
        clock, level, module, text = match.groups()
        if any(word in text for word in SKIP_LOG):
            continue
        try:
            hour, minute, second = (int(part) for part in clock.split(":"))
        except ValueError:
            continue
        stamp = now.replace(hour=hour, minute=minute, second=second, microsecond=0)
        if stamp > now + timedelta(minutes=10):
            stamp -= timedelta(days=1)
        age = (now - stamp).total_seconds()
        if age > 86400:
            continue
        label = MODULE_LABELS.get(module)
        if label is None:
            continue
        text = re.sub(r"^(private|group):\d+\s+", "", text).strip()
        if module == "learning":
            if text.startswith("独处随想"):
                label = "一个人想事"
            elif "整理完成" in text:
                label = "整理记忆"
                text = text.split("，性格变化", 1)[0]
        if module == "proactive":
            if text.startswith("承诺跟进"):
                continue
            if text.startswith("记下承诺"):
                label = "记下约定"
                text = text.split("：", 1)[-1]
        if module == "onebot" and level == "INFO":
            continue
        if module == "onebot":
            if "请先添加对方为好友" in text or "不是好友" in text:
                text = "消息没发出去（对方不是好友）"
            elif "限流/风控" in text or "retcode=1200" in text:
                text = "消息没发出去（QQ 风控/限流）"
            else:
                text = text.split("\n", 1)[0][:120]
        if module == "chat":
            text = re.sub(r"^(私聊|群)\s*\|\s*", "", text)
            if name:
                text = re.sub(rf"^{re.escape(name)}:\s*", "", text)
        entries.append(
            {
                "t": clock[:5],
                "module": module,
                "label": label,
                "text": text[:160],
                "level": level,
                "age": age,
                "stamp": stamp,
            }
        )
    entries.sort(key=lambda item: item["stamp"])
    deduped: list[dict[str, Any]] = []
    for item in entries:
        if deduped:
            prev = deduped[-1]
            if (
                prev["module"] == item["module"]
                and prev["text"] == item["text"]
                and item["stamp"] - prev["stamp"] <= timedelta(minutes=3)
            ):
                continue
        deduped.append(item)
    return deduped


def _plan_today(date: str, now: datetime) -> dict[str, Any] | None:
    path = DATA / "life" / "plans" / f"{date}.json"
    plan = _read_json(path, None)
    if not isinstance(plan, dict):
        return None
    items = []
    for item in plan.get("items") or []:
        if not isinstance(item, dict):
            continue
        clock = str(item.get("time") or "")
        status = "pending"
        if item.get("done"):
            status = "done"
        elif item.get("skipped"):
            status = "skipped"
        else:
            try:
                hour, minute = (int(part) for part in clock.split(":", 1))
                due = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
                if due <= now:
                    status = "due"
            except ValueError:
                pass
        items.append(
            {
                "time": clock,
                "title": str(item.get("title") or ""),
                "type": str(item.get("type") or ""),
                "status": status,
                "result": str(item.get("result") or ""),
            }
        )
    items.sort(key=lambda item: item["time"])
    return {
        "theme": str(plan.get("theme") or ""),
        "items": items,
        "date": date,
    }


def _diary_sections(date: str, prefix: str = "") -> list[dict[str, str]]:
    path = DATA / "life" / "diary" / f"{date}.md"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in text.splitlines():
        if line.startswith("## "):
            if current:
                sections.append(current)
            head = line[3:].strip()
            clock, _, title = head.partition("·")
            current = {"t": clock.strip(), "title": title.strip(), "lines": []}
        elif current is not None:
            current["lines"].append(line)
    if current:
        sections.append(current)
    out = []
    for section in sections[-3:]:
        body = " ".join(x.strip() for x in section["lines"] if x.strip())
        body = body.replace("|||", "\n")
        out.append(
            {
                "t": (prefix + section["t"]).strip(),
                "title": section["title"],
                "text": body[:900],
            }
        )
    return out


def _latest_diary(date: str) -> list[dict[str, str]]:
    folder = DATA / "life" / "diary"
    try:
        files = sorted(
            path
            for path in folder.glob("*.md")
            if path.stem != date
        )
    except OSError:
        return []
    if not files:
        return []
    latest = files[-1]
    sections = _diary_sections(latest.stem, prefix=latest.stem[5:] + " ")
    return sections[-2:]


def _scope_labels(conn: sqlite3.Connection) -> dict[str, str]:
    labels: dict[str, str] = {}
    try:
        for row in conn.execute("SELECT user_id, nickname FROM users"):
            labels[f"private:{row['user_id']}"] = str(row["nickname"] or row["user_id"])
        for row in conn.execute("SELECT alias, user_id FROM user_aliases"):
            key = f"private:{row['user_id']}"
            if key in labels:
                labels[key] = f"{row['alias']}（{labels[key]}）"
    except sqlite3.Error:
        pass
    return labels


def _collect(conn: sqlite3.Connection, now: datetime) -> dict[str, Any]:
    date = now.strftime("%Y-%m-%d")
    data: dict[str, Any] = {
        "date": date,
        "now": now.strftime("%H:%M"),
        "thoughts": [],
        "diary": [],
        "messages": [],
        "promises": [],
        "stats": {},
        "tokens": {},
        "qzone": {},
        "plan": None,
        "feedback": {"good": 0, "bad": 0, "items": []},
        "profiles": [],
        "commitments": [],
        "highlights": [],
        "experiments": {},
        "curriculum": "",
        "knowledge": [],
        "reading": [],
    }
    labels = _scope_labels(conn)
    try:
        rows = conn.execute(
            "SELECT text, created_at FROM memories WHERE kind = 'thought'"
            " ORDER BY id DESC LIMIT 8"
        ).fetchall()
        data["thoughts"] = [
            {
                "t": time.strftime("%m-%d %H:%M", time.localtime(row["created_at"])),
                "text": str(row["text"] or "")[:600],
            }
            for row in rows
        ]
    except sqlite3.Error:
        pass
    try:
        scopes = conn.execute(
            "SELECT scope, MAX(ts) AS last FROM messages GROUP BY scope"
            " ORDER BY last DESC LIMIT 4"
        ).fetchall()
        msgs: list[dict[str, Any]] = []
        marks: dict[int, int] = {}
        try:
            for row in conn.execute(
                "SELECT message_id, label FROM feedback WHERE message_id IS NOT NULL"
            ).fetchall():
                marks[int(row["message_id"])] = int(row["label"])
        except sqlite3.Error:
            marks = {}
        for scope_row in scopes:
            scope = str(scope_row["scope"] or "")
            rows = conn.execute(
                "SELECT id, role, speaker_name, content, ts FROM messages"
                " WHERE scope = ? ORDER BY id DESC LIMIT 6",
                (scope,),
            ).fetchall()
            for row in reversed(rows):
                msgs.append(
                    {
                        "id": int(row["id"]),
                        "scope": scope,
                        "label": labels.get(scope)
                        or (
                            "群 " + scope.split(":", 1)[-1]
                            if scope.startswith("group:")
                            else scope.split(":", 1)[-1]
                        ),
                        "role": str(row["role"] or ""),
                        "speaker": str(row["speaker_name"] or ""),
                        "content": str(row["content"] or "")[:300],
                        "ts": float(row["ts"] or 0),
                        "mark": marks.get(int(row["id"]), 0),
                    }
                )
        msgs.sort(key=lambda item: item["ts"])
        for item in msgs:
            item["t"] = time.strftime("%H:%M", time.localtime(item.pop("ts")))
        data["messages"] = msgs
        for label, key in ((-1, "bad"), (1, "good")):
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM feedback WHERE label = ?", (label,)
            ).fetchone()
            data["feedback"][key] = int(row["c"] or 0)
        rows = conn.execute(
            "SELECT id, text, label, note, ts FROM feedback ORDER BY id DESC LIMIT 8"
        ).fetchall()
        data["feedback"]["items"] = [
            {
                "id": int(row["id"]),
                "text": str(row["text"])[:160],
                "label": int(row["label"]),
                "note": str(row["note"] or "")[:60],
                "t": time.strftime("%m-%d %H:%M", time.localtime(float(row["ts"] or 0))),
            }
            for row in rows
        ]
    except sqlite3.Error:
        pass
    try:
        user_names = {
            str(item["user_id"]): str(item["nickname"] or "")
            for item in conn.execute("SELECT user_id, nickname FROM users").fetchall()
        }
        rows = conn.execute(
            "SELECT subject, kind, summary, data, updated_at FROM profiles"
            " ORDER BY updated_at DESC"
        ).fetchall()
        for row in rows:
            subject = str(row["subject"] or "")
            kind = str(row["kind"] or "")
            if kind == "user":
                uid = subject.split(":", 1)[-1]
                name = user_names.get(uid) or f"QQ {uid}"
            elif kind == "group":
                name = labels.get(subject) or ("群 " + subject.split(":", 1)[-1])
            else:
                continue
            try:
                info = json.loads(row["data"] or "{}")
            except (TypeError, json.JSONDecodeError):
                info = {}
            data["profiles"].append(
                {
                    "kind": kind,
                    "id": subject.split(":", 1)[-1],
                    "name": name,
                    "summary": str(row["summary"] or "")[:600],
                    "updated": time.strftime(
                        "%m-%d %H:%M",
                        time.localtime(float(row["updated_at"] or 0)),
                    ),
                    "likes": [str(x)[:20] for x in (info.get("likes") or [])][:6],
                    "dislikes": [str(x)[:20] for x in (info.get("dislikes") or [])][:6],
                    "recent": str(info.get("recent") or "")[:80],
                    "updates": int(info.get("updates") or 0),
                    "tone": str(info.get("tone") or "")[:60],
                    "share_ok": info.get("share_ok", True) is not False,
                    "proactive_ok": info.get("proactive_ok", True) is not False,
                }
            )
    except sqlite3.Error:
        pass
    try:
        row = conn.execute(
            "SELECT value FROM kv WHERE key = 'promises'"
        ).fetchone()
        raw = json.loads(row["value"] or "[]") if row else []
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                due = float(item.get("due") or 0)
                data["promises"].append(
                    {
                        "scope": labels.get(str(item.get("scope") or ""))
                        or str(item.get("scope") or ""),
                        "request": str(item.get("request") or "")[:160],
                        "reply": str(item.get("reply") or "")[:120],
                        "status": str(item.get("status") or "pending"),
                        "attempts": int(item.get("attempts") or 0),
                        "due": time.strftime("%H:%M", time.localtime(due))
                        if due
                        else "—",
                    }
                )
    except (sqlite3.Error, ValueError, TypeError, json.JSONDecodeError):
        pass
    try:
        rows = conn.execute(
            "SELECT id, status, intent, target, instruction, evidence, attempts,"
            " created FROM commitments ORDER BY id DESC LIMIT 12"
        ).fetchall()
        data["commitments"] = [
            {
                "id": int(row["id"]),
                "status": str(row["status"] or ""),
                "intent": str(row["intent"] or ""),
                "target": str(row["target"] or "")[:80],
                "instruction": str(row["instruction"] or "")[:100],
                "evidence": str(row["evidence"] or "")[:180],
                "attempts": int(row["attempts"] or 0),
                "t": time.strftime(
                    "%m-%d %H:%M", time.localtime(float(row["created"] or 0))
                ),
            }
            for row in rows
        ]
    except sqlite3.Error:
        pass
    try:
        rows = conn.execute(
            "SELECT title, detail, url, ts, told_at FROM highlights"
            " ORDER BY id DESC LIMIT 8"
        ).fetchall()
        data["highlights"] = [
            {
                "title": str(row["title"] or "")[:60],
                "detail": str(row["detail"] or "")[:220],
                "url": str(row["url"] or "")[:200],
                "t": time.strftime(
                    "%m-%d %H:%M", time.localtime(float(row["ts"] or 0))
                ),
                "told": bool(row["told_at"]),
            }
            for row in rows
        ]
    except sqlite3.Error:
        pass
    try:
        rows = conn.execute(
            "SELECT domain, COUNT(*) AS n,"
            " COALESCE(SUM(accepted), 0) AS ok FROM trials GROUP BY domain"
        ).fetchall()
        data["experiments"] = {
            str(row["domain"]): {
                "total": int(row["n"] or 0),
                "accepted": int(row["ok"] or 0),
            }
            for row in rows
        }
    except sqlite3.Error:
        pass
    try:
        row = conn.execute(
            "SELECT value FROM kv WHERE key = 'curriculum_last_result'"
        ).fetchone()
        if row:
            data["curriculum"] = str(row["value"] or "")[:160]
    except sqlite3.Error:
        pass
    try:
        def count(sql: str) -> int:
            row = conn.execute(sql).fetchone()
            return int(row[0]) if row else 0

        regions = {
            str(row[0]): int(row[1])
            for row in conn.execute(
                "SELECT region, COUNT(*) FROM memories GROUP BY region"
            ).fetchall()
        }
        data["stats"] = {
            "memories": count("SELECT COUNT(*) FROM memories"),
            "region_self": regions.get("self", 0),
            "region_semantic": regions.get("semantic", 0),
            "region_episodic": regions.get("episodic", 0),
            "region_relational": regions.get("relational", 0),
            "messages": count("SELECT COUNT(*) FROM messages"),
            "users": count("SELECT COUNT(*) FROM users"),
            "user_profiles": count(
                "SELECT COUNT(*) FROM profiles WHERE kind = 'user'"
            ),
            "group_profiles": count(
                "SELECT COUNT(*) FROM profiles WHERE kind = 'group'"
            ),
        }
        row = conn.execute(
            "SELECT value FROM kv WHERE key = ?", (f"qzone_count:{date}",)
        ).fetchone()
        data["qzone"]["count"] = int(row[0]) if row else 0
        row = conn.execute(
            "SELECT value FROM kv WHERE key = ?", (f"life_tokens:{date}",)
        ).fetchone()
        data["tokens"]["spent"] = int(row[0]) if row else 0
    except (sqlite3.Error, ValueError):
        pass
    try:
        rows = conn.execute(
            "SELECT kind, title, source, summary, points, takeaway, updated"
            " FROM knowledge ORDER BY updated DESC LIMIT 300"
        ).fetchall()
        for row in rows:
            try:
                points = json.loads(row["points"] or "[]")
            except (TypeError, ValueError):
                points = []
            data["knowledge"].append(
                {
                    "kind": str(row["kind"] or ""),
                    "title": str(row["title"] or "")[:80],
                    "source": str(row["source"] or "")[:160],
                    "summary": str(row["summary"] or "")[:300],
                    "points": [str(p)[:100] for p in points][:6],
                    "takeaway": str(row["takeaway"] or "")[:200],
                    "updated": time.strftime(
                        "%m-%d %H:%M", time.localtime(float(row["updated"] or 0))
                    ),
                }
            )
    except sqlite3.Error:
        pass
    try:
        books: dict[str, dict[str, Any]] = {}
        for row in conn.execute(
            "SELECT key, value FROM kv WHERE key LIKE 'book_pos:%'"
            " OR key LIKE 'book_total:%' OR key LIKE 'book_source:%'"
        ):
            key = str(row["key"] or "")
            if ":" not in key:
                continue
            prefix, title = key.split(":", 1)
            item = books.setdefault(
                title, {"title": title, "pos": 0, "total": 0, "source": ""}
            )
            if prefix == "book_pos":
                try:
                    item["pos"] = int(float(row["value"] or 0))
                except (TypeError, ValueError):
                    pass
            elif prefix == "book_total":
                try:
                    item["total"] = int(float(row["value"] or 0))
                except (TypeError, ValueError):
                    pass
            elif prefix == "book_source":
                item["source"] = str(row["value"] or "")
        data["reading"] = [
            item for item in books.values() if item["pos"] or item["total"]
        ]
    except sqlite3.Error:
        pass
    return data


def _pick_visual() -> dict[str, Any] | None:
    folder = DATA / "visual"
    live = read_meta(folder, "live")
    if live and float(live.get("age") or 0) <= 20:
        return live
    return read_meta(folder, "last")


def _latest_game() -> dict[str, Any] | None:
    folder = DATA / "games"
    try:
        files = sorted(
            folder.glob("game_*.json"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return None
    if not files:
        return None
    try:
        raw = json.loads(files[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    labels = {
        "playing": "在玩",
        "paused": "暂停",
        "done": "通关",
        "idle": "还没开始",
    }
    updated = float(raw.get("updated") or 0)
    return {
        "available": True,
        "title": str(raw.get("title") or "网页解谜"),
        "status": labels.get(str(raw.get("status")), str(raw.get("status") or "")),
        "turns": int(raw.get("turns") or 0),
        "url": str(raw.get("last_url") or ""),
        "last_action": str(raw.get("last_action") or ""),
        "progress": str(raw.get("progress") or ""),
        "updated": time.strftime("%m-%d %H:%M", time.localtime(updated))
        if updated
        else "",
        "clues": [str(item) for item in (raw.get("clues") or [])[-6:]],
    }


def _port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _save_budget(payload: dict[str, Any]) -> dict[str, Any]:
    import re

    from bot.memory import MemoryStore

    cfg_root = ROOT
    from bot.config import load_config

    cfg = load_config()
    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
    try:
        if payload.get("reset"):
            store.set_kv("life_tokens:" + time.strftime("%Y-%m-%d"), "0")
            return {"ok": True, "reset": True}
        budget = int(payload.get("budget") or 0)
        if budget < 1000:
            return {"ok": False, "error": "预算至少 1000"}
        path = cfg_root / "config.toml"
        text = path.read_text(encoding="utf-8")
        pattern = re.compile(r"(^\[life\]\s*$)(.*?)(?=^\[|\Z)", re.S | re.M)
        match = pattern.search(text)
        if not match:
            return {"ok": False, "error": "config.toml 里没有 [life]"}
        block = match.group(2)
        if re.search(r"^daily_token_budget\s*=", block, re.M):
            new_block = re.sub(
                r"^daily_token_budget\s*=\s*\d+",
                f"daily_token_budget = {budget}",
                block,
                count=1,
                flags=re.M,
            )
        else:
            new_block = "\ndaily_token_budget = " + str(budget) + block
        text = text[: match.start(2)] + new_block + text[match.end(2):]
        path.write_text(text, encoding="utf-8")
        import subprocess

        subprocess.Popen(
            [sys.executable, str(ROOT / "botctl.py"), "restart"],
            cwd=str(ROOT),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return {"ok": True, "budget": budget}
    finally:
        store.close()


def build_world() -> dict[str, Any]:
    from bot import keeper
    from bot.config import load_config
    from bot.memory import MemoryStore
    from bot.world import World

    cfg = load_config()
    path = ROOT / "data" / "world.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    world = World(path)
    info = world.current()
    plan = []
    try:
        table = (raw.get("timetable") or {}).get(info.get("key") or "") or []
        for period in raw.get("periods") or []:
            index = int(period.get("index") or 0)
            subject = str(table[index]) if index < len(table) else ""
            plan.append(
                {
                    "name": period.get("name"),
                    "subject": subject,
                    "start": period.get("start"),
                    "end": period.get("end"),
                }
            )
    except Exception:
        plan = []
    state = keeper.load_state(cfg)
    events: list[str] = []
    try:
        store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
        try:
            body = json.loads(store.get_kv("body_state", "{}") or "{}")
        finally:
            store.close()
        events = [
            str(item.get("text") or "")
            for item in (body.get("notes") or [])
            if isinstance(item, dict)
            and "刚才出了件事" in str(item.get("text") or "")
        ][-6:]
    except Exception:
        events = []
    return {
        "city": raw.get("city") or "",
        "school": raw.get("school") or {},
        "home": raw.get("home") or {},
        "weekday": info.get("weekday"),
        "clock": info.get("clock"),
        "subject": info.get("subject"),
        "in_school": info.get("in_school"),
        "people": raw.get("people") or [],
        "places": raw.get("places") or [],
        "timetable": plan,
        "digest": state.get("digest") or "",
        "npc": state.get("npc") or {},
        "notes": state.get("notes") or [],
        "events": events,
    }


FEATURE_SECTIONS = {
    "body": "body",
    "world": "world",
    "life": "life",
    "video": "video",
    "game": "game",
    "learning": "learning",
}


def _save_features(payload: dict[str, Any]) -> dict[str, Any]:
    import re

    path = ROOT / "config.toml"
    text = path.read_text(encoding="utf-8")
    changed = []
    for key, section in FEATURE_SECTIONS.items():
        if key not in payload:
            continue
        value = "true" if payload.get(key) else "false"
        pattern = re.compile(
            rf"(^\[{section}\]\s*$)(.*?)(?=^\[|\Z)",
            re.S | re.M,
        )
        match = pattern.search(text)
        if not match:
            continue
        block = match.group(2)
        if re.search(r"^enabled\s*=", block, re.M):
            new_block = re.sub(
                r"^enabled\s*=\s*(true|false)",
                f"enabled = {value}",
                block,
                count=1,
                flags=re.M,
            )
        else:
            new_block = "\nenabled = " + value + block
        text = text[: match.start(2)] + new_block + text[match.end(2):]
        changed.append(f"{key}={value}")
    if changed:
        path.write_text(text, encoding="utf-8")
        import subprocess

        subprocess.Popen(
            [sys.executable, str(ROOT / "botctl.py"), "restart"],
            cwd=str(ROOT),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    return {"ok": True, "changed": changed}


def build_state() -> dict[str, Any]:
    from bot.config import load_config

    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    cfg = load_config()
    configured = (ROOT / "config.toml").exists()
    state: dict[str, Any] = {
        "name": cfg.persona.name if configured else "AI BOT",
        "configured": configured,
        "date": date,
        "now": now.strftime("%H:%M"),
        "updated": now.strftime("%H:%M:%S"),
        "running": False,
        "pid": None,
        "mood": {},
        "traits": [],
        "interests": [],
        "keywords": [],
        "style_notes": [],
        "plan": None,
        "thoughts": [],
        "diary": [],
        "messages": [],
        "promises": [],
        "feed": [],
        "doing": {"text": "还没读到她的动静", "meta": "", "kind": "idle"},
        "stats": {},
        "tokens": {"spent": 0, "budget": cfg.life.daily_token_budget},
        "napcat": {
            "onebot": _port_open(3001),
            "webui": _port_open(6099),
            "login_needed": (ROOT / "data" / "qq_login_needed.flag").exists(),
        },
        "qzone": {"count": 0, "limit": cfg.social.qzone_daily_limit},
        "stickers": 0,
        "feedback": {"good": 0, "bad": 0, "items": []},
        "commitments": [],
        "highlights": [],
        "signals": {"playful": [], "serious": []},
        "groups": [],
        "scenes": [],
        "knowledge": [],
        "reading": [],
        "experiments": {},
        "skills": [],
        "curriculum": "",
    }
    try:
        from botctl import _alive, _read_pid

        pid = _read_pid()
        state["running"] = bool(pid and _alive(pid))
        state["pid"] = pid
    except Exception:
        pass

    try:
        from bot.persona import Persona

        persona = Persona.load(cfg.persona, cfg.persona_path)
        if configured:
            state["name"] = persona.name
            state["mood"] = {
                "label": persona.mood_label(),
                "valence": round(float(persona.mood["valence"]), 2),
                "irritation": round(float(persona.mood["irritation"]), 2),
                "energy": round(float(persona.mood["energy"]), 2),
            }
            state["learning"] = {
                "style_count": len(persona.style_notes),
                "style_recent": [
                    str(item.get("text") or "")
                    for item in persona.style_notes[-3:]
                ],
            }
            state["traits"] = [
                {
                    "name": key,
                    "label": persona.trait_labels.get(key, key),
                    "value": round(float(value), 2),
                }
                for key, value in persona.traits.items()
            ]
            state["interests"] = [
                {"name": topic, "value": round(float(weight), 2)}
                for topic, weight in sorted(
                    persona.interests.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )[:8]
            ]
            state["keywords"] = [
                {"topic": topic, "words": list(words[:6])}
                for topic, words in list(persona.interest_keywords.items())[:5]
                if words
            ]
            origin_names = {
                "config": "设定", "manual": "手动", "reflect": "反思",
                "web": "网上学的", "audit": "自审", "feedback": "评价总结",
                "group": "群友", "seed": "继承",
            }
            notes = []
            for note in reversed(persona.style_notes):
                if not isinstance(note, dict):
                    continue
                text = str(note.get("text") or "").strip()
                if not text:
                    continue
                try:
                    ts = float(note.get("ts") or 0)
                except (TypeError, ValueError):
                    ts = 0.0
                notes.append(
                    {
                        "text": text,
                        "origin": origin_names.get(
                            str(note.get("origin") or ""), "其他"
                        ),
                        "weight": round(float(note.get("weight") or 1.0), 2),
                        "ts": time.strftime(
                            "%m-%d %H:%M", time.localtime(ts)
                        ) if ts else "",
                    }
                )
            state["style_notes"] = notes[:80]
            state["style_total"] = len(persona.style_notes)
            state["style_pending"] = _pending_style_deletions()
        else:
            state["name"] = "AI BOT"
            state["mood"] = {
                "label": "还没配置",
                "valence": 0.0,
                "irritation": 0.0,
                "energy": 0.0,
            }
            state["traits"] = []
            state["interests"] = []
            state["keywords"] = []
            state["style_notes"] = []
            state["style_total"] = 0
            state["style_pending"] = 0
    except Exception:
        pass

    conn = _connect()
    if conn is not None:
        try:
            collected = _collect(conn, now)
            for key in (
                "thoughts", "messages", "promises", "stats", "feedback",
                "profiles", "commitments", "highlights", "experiments",
                "curriculum", "knowledge", "reading",
            ):
                if collected.get(key):
                    state[key] = collected[key]
            spent = collected.get("tokens", {}).get("spent")
            if spent is not None:
                state["tokens"]["spent"] = spent
            qzone_count = collected.get("qzone", {}).get("count")
            if qzone_count is not None:
                state["qzone"]["count"] = qzone_count
        finally:
            conn.close()

    state["diary"] = _diary_sections(date)
    if not state["diary"]:
        state["diary"] = _latest_diary(date)
    plan = _plan_today(date, now)
    state["plan"] = plan

    board = _read_json(DATA / "games" / "2048.json", None)
    if isinstance(board, dict) and isinstance(board.get("board"), list):
        state["game2048"] = {
            "board": board.get("board"),
            "score": int(board.get("score") or 0),
            "best": int(board.get("best") or 0),
            "turns": int(board.get("turns") or 0),
            "over": bool(board.get("over")),
            "updated": time.strftime(
                "%H:%M:%S", time.localtime(float(board.get("updated") or 0))
            ),
        }

    index = _read_json(DATA / "stickers" / "index.json", [])
    if isinstance(index, list):
        state["stickers"] = len(index)

    entries = _log_entries(now, str(state.get("name") or ""))
    feed = [
        {
            "t": item["t"],
            "label": item["label"],
            "text": item["text"],
            "level": item["level"],
        }
        for item in entries[-28:][::-1]
    ]
    state["feed"] = feed

    try:
        from bot.groupbook import GroupBook
        from bot.lexicon import SignalBook
        from bot.scenes import SCENE_LABELS, SCENES, SceneNotes

        book = GroupBook(cfg.root)
        groups = []
        for gid, item in book.data.items():
            groups.append(
                {
                    "id": gid,
                    "name": str(item.get("name") or "（未命名）"),
                    "aliases": list(item.get("aliases") or []),
                }
            )
        known = {item["id"] for item in groups}
        for prof in state.get("profiles") or []:
            if prof.get("kind") != "group":
                continue
            gid = str(prof.get("id") or "")
            if gid and gid not in known:
                groups.append({"id": gid, "name": prof.get("name") or f"群 {gid}", "aliases": []})
        state["groups"] = groups[:12]
        signals = SignalBook(cfg.root)
        state["signals"] = {
            "playful": signals.words("playful")[:40],
            "serious": signals.words("serious")[:40],
        }
        scenes = SceneNotes(cfg.root)
        state["scenes"] = [
            {
                "key": key,
                "label": SCENE_LABELS.get(key, key),
                "notes": scenes.notes(key, 6),
            }
            for key in SCENES
            if scenes.notes(key, 6)
        ]
    except Exception:
        pass
    try:
        skill_dir = DATA / "skills"
        skills = []
        for path in sorted(skill_dir.glob("skill_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:8]:
            try:
                item = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            skills.append(
                {
                    "id": str(item.get("id") or path.stem),
                    "goal": str(item.get("goal") or "")[:80],
                    "enabled": item.get("enabled", True) is not False,
                    "success": int(item.get("success_count") or 0),
                    "fail": int(item.get("fail_count") or 0),
                }
            )
        state["skills"] = skills
    except Exception:
        pass

    chosen = _pick_visual()
    if chosen:
        state["visual"] = {
            "available": True,
            "kind": chosen.get("kind"),
            "label": chosen.get("label"),
            "source": chosen.get("source"),
            "at": time.strftime(
                "%H:%M:%S", time.localtime(float(chosen.get("ts") or 0))
            ),
            "age": int(float(chosen.get("age") or 0)),
        }
    else:
        state["visual"] = {"available": False}

    state["game"] = _latest_game() or {"available": False}

    doing = None
    for item in reversed(entries):
        if item["age"] > 1800:
            break
        if item["module"] == "onebot" and item["level"] == "INFO":
            continue
        doing = item
        break
    if doing is not None:
        state["doing"] = {
            "text": doing["text"],
            "kind": doing["module"],
            "label": doing["label"],
            "meta": f"{doing['t']} · {_ago(doing['age'])} · {doing['label']}",
        }
    elif plan:
        due_item = next(
            (item for item in plan["items"] if item["status"] == "due"), None
        )
        next_item = next(
            (item for item in plan["items"] if item["status"] == "pending"), None
        )
        all_done = all(
            item["status"] in ("done", "skipped") for item in plan["items"]
        )
        if due_item:
            state["doing"] = {
                "text": f"该做：{due_item['title']}",
                "kind": "plan",
                "label": "日程",
                "meta": f"{due_item['time']} 到点了，还没动手",
            }
        elif next_item:
            state["doing"] = {
                "text": f"等着 {next_item['time']} 的：{next_item['title']}",
                "kind": "plan",
                "label": "日程",
                "meta": "还没到点，先闲着",
            }
        elif all_done:
            state["doing"] = {
                "text": "今天排的事都收了",
                "kind": "idle",
                "label": "闲",
                "meta": "在发呆，或者等消息",
            }
    try:
        from bot.body import Body
        from bot.memory import MemoryStore

        store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
        try:
            body = Body(store, cfg)
            body.tick()
            from bot.money import balance as _money_balance

            state["body"] = {
                "summary": body.summary(),
                "money": round(_money_balance(store), 1),
                "asleep": body.asleep,
                "pain": round(float(body.data.get("pain") or 0), 2),
                "pain_site": str(body.data.get("pain_site") or ""),
                "first": body.first_time(),
                "energy": round(float(body.data["energy"]), 2),
                "hunger": round(float(body.data["hunger"]), 2),
                "thirst": round(float(body.data["thirst"]), 2),
                "bladder": round(float(body.data["bladder"]), 2),
            }
            if body.asleep:
                state["doing"] = {
                    "text": "睡着了",
                    "kind": "idle",
                    "label": "睡觉",
                    "meta": "睡着的时候不回消息，天亮自己醒",
                }
        finally:
            store.close()
    except Exception:
        pass
    return state


HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI BOT</title>
<style>
:root{
  --bg:#F6F7F8; --card:#FFFFFF; --card2:#FFFFFF; --line:#E3E5E7;
  --text:#18191C; --muted:#9499A0; --accent:#00AEEC; --pink:#FB7299;
  --pink-soft:#FFF0F5; --blue-soft:#E3F6FD; --green:#00B578; --amber:#FFB027;
  --red:#F45A5A; --shadow:0 1px 3px rgba(0,0,0,.05);
}
body.dark{
  --bg:#17181A; --card:#212226; --card2:#1B1C1F; --line:#2F3136;
  --text:#EAECF0; --muted:#8B8F96; --pink-soft:#2A1E23; --blue-soft:#132A33;
  --shadow:0 1px 3px rgba(0,0,0,.35);
}
*{box-sizing:border-box}
body{margin:0;background:
  radial-gradient(900px 420px at 15% -10%,rgba(251,114,153,.06),transparent 60%),
  radial-gradient(700px 380px at 90% -6%,rgba(0,174,236,.05),transparent 60%),
  var(--bg);color:var(--text);
  font:14px/1.6 "HarmonyOS Sans SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif;
  min-height:100vh;transition:background .2s}
header{display:flex;align-items:center;justify-content:space-between;gap:16px;
  padding:14px 26px;background:var(--card);border-bottom:1px solid var(--line);
  position:sticky;top:0;z-index:5;box-shadow:var(--shadow)}
header::before{content:"";position:absolute;left:0;top:0;width:100%;height:3px;
  background:linear-gradient(90deg,var(--pink),#FF9DB5 40%,var(--accent))}
.who{display:flex;align-items:center;gap:13px;min-width:0}
.avatar{width:46px;height:46px;border-radius:12px;display:grid;place-items:center;
  background:linear-gradient(135deg,#FB7299,#FF9DB5);color:#fff;font-weight:700;font-size:20px;
  box-shadow:0 2px 8px rgba(251,114,153,.35)}
h1{font-size:18px;margin:0;letter-spacing:.3px;font-weight:600}
.sub{color:var(--muted);font-size:12px;margin-top:1px}
.right{display:flex;align-items:center;gap:12px;color:var(--muted);font-size:12px}
.live{display:inline-flex;align-items:center;gap:6px;padding:4px 12px;
  border-radius:999px;background:var(--blue-soft);color:var(--accent);font-weight:500}
.dot{width:7px;height:7px;border-radius:50%;background:var(--green)}
.dot.off{background:var(--red)}
.layout{max-width:1400px;margin:0 auto;padding:18px 20px 40px;display:grid;
  grid-template-columns:210px minmax(0,1fr);gap:18px;align-items:start}
main{display:flex;flex-direction:column;gap:14px;min-width:0}
.side{position:sticky;top:84px;background:var(--card);border:1px solid var(--line);
  border-radius:12px;padding:12px 10px;display:flex;flex-direction:column;gap:3px;
  box-shadow:var(--shadow);max-height:calc(100vh - 104px);overflow:auto}
.side .brand{display:flex;align-items:center;gap:9px;padding:4px 6px 10px;
  border-bottom:1px solid var(--line);margin-bottom:6px}
.side .brand .avatar{width:34px;height:34px;border-radius:9px;font-size:15px}
.side .brand b{font-size:14px;display:block;line-height:1.2}
.side .brand .sub{font-size:10px;margin-top:2px}
.side h5{font-size:10px;color:var(--muted);margin:10px 8px 2px;letter-spacing:.14em;font-weight:500}
.side a{display:flex;align-items:center;gap:9px;padding:8px 10px;border-radius:8px;
  color:var(--text);font-size:13px;cursor:pointer;text-decoration:none;transition:background .15s}
.side a:hover{background:var(--bg)}
.side a .dot2{width:6px;height:6px;border-radius:50%;background:#D3D6DA;flex:none}
.side a{border-left:3px solid transparent}
.side a.active{background:var(--pink-soft);color:var(--pink);font-weight:600;
  border-left-color:var(--pink)}
.side a.active .dot2{background:var(--pink)}
.side .sidefoot{margin-top:auto;padding-top:12px}
.offline{border-color:#F3C3CB;background:linear-gradient(135deg,#FFF1F4,var(--card) 60%)}
.offline[hidden]{display:none}
.firstrun{display:none;border-color:#F5D3DF;background:  linear-gradient(135deg,var(--pink-soft),var(--card) 55%)}
.firstrun .steps{display:flex;gap:18px;flex-wrap:wrap;margin:6px 0 12px}
.firstrun .steps span{display:inline-flex;align-items:center;gap:7px;font-size:13px;color:var(--text)}
.firstrun .steps i{font-style:normal;width:20px;height:20px;border-radius:50%;display:grid;
  place-items:center;background:var(--pink);color:#fff;font-size:11px}
.view{display:none;flex-direction:column;gap:14px}
.view.active{display:flex}
.row{display:grid;gap:14px}
.top{grid-template-columns:1.7fr 1fr 1fr}
.two{grid-template-columns:1fr 1fr}
.three{grid-template-columns:1fr 1fr 1fr}
.view[data-view="lab"] .two{align-items:start}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
  padding:18px 20px;min-width:0;display:flex;flex-direction:column;gap:10px;
  box-shadow:var(--shadow);transition:box-shadow .2s,border-color .2s}
.card:hover{border-color:#D9DCE0;box-shadow:0 3px 12px rgba(0,0,0,.07)}
.card h2{font-size:14px;font-weight:600;color:var(--text);margin:0;letter-spacing:0;
  display:flex;align-items:center;gap:7px}
.card h2::before{content:"";width:4px;height:14px;border-radius:2px;
  background:linear-gradient(180deg,var(--pink),#FF9DB5)}
.big{font-size:19px;line-height:1.45;font-weight:600;word-break:break-word}
.doing{position:relative;overflow:hidden}
.doing::after{content:"";position:absolute;right:-50px;top:-50px;width:200px;height:200px;
  border-radius:50%;background:radial-gradient(circle,rgba(251,114,153,.10),transparent 70%)}
.meta{color:var(--muted);font-size:12px}
.visual-wrap{width:100%;background:var(--bg);border:1px solid var(--line);border-radius:10px;
  min-height:150px;display:flex;align-items:center;justify-content:center;overflow:hidden}
.visual-wrap img{width:100%;max-height:380px;object-fit:contain;display:block}
.kind{display:inline-block;font-size:11px;color:var(--accent);background:var(--blue-soft);
  padding:2px 10px;border-radius:6px;margin-bottom:6px;font-weight:500}
.list{display:flex;flex-direction:column;gap:9px;max-height:340px;overflow:auto;padding-right:4px}
.list::-webkit-scrollbar{width:6px}
.list::-webkit-scrollbar-thumb{background:#D3D6DA;border-radius:3px}
.item{display:flex;gap:12px;font-size:13px;align-items:flex-start}
.item .t{flex:0 0 92px;color:var(--muted);font-size:11px;line-height:1.7;
  white-space:nowrap;font-variant-numeric:tabular-nums;padding-top:1px}
.item .x{flex:1;min-width:0;line-height:1.65;word-break:break-word}
.row-item{font-size:13px;line-height:1.7;padding:7px 9px;border:1px solid var(--line);
  border-radius:8px;background:var(--bg)}
.row-item .meta{font-size:11px;color:var(--muted);margin-top:2px}
.clamp{display:-webkit-box;-webkit-line-clamp:6;-webkit-box-orient:vertical;overflow:hidden}
.empty{color:var(--muted);font-size:12px}
.bars{display:flex;flex-direction:column;gap:8px}
.bar{display:flex;align-items:center;gap:8px;font-size:12px}
.bar .n{width:58px;color:var(--muted);flex:none}
.bar .t{flex:1;height:8px;border-radius:4px;background:var(--line);overflow:hidden}
.bar .t i{display:block;height:100%;border-radius:4px;
  background:linear-gradient(90deg,var(--pink),#FF9DB5)}
.bar .v{width:38px;text-align:right;color:var(--text);font-size:11px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.stat{background:var(--bg);border-radius:8px;padding:8px 10px}
.stat .k{font-size:11px;color:var(--muted)}
.stat .v{font-size:16px;font-weight:600}
.tagrow{display:flex;flex-wrap:wrap;gap:6px}
.tag{font-size:11px;color:var(--accent);background:var(--blue-soft);
  padding:2px 9px;border-radius:6px}
.note{font-size:12px;color:var(--text);padding-left:12px;position:relative;margin:4px 0;line-height:1.55}
.note::before{content:"";position:absolute;left:3px;top:8px;width:4px;height:4px;
  border-radius:50%;background:var(--pink)}
.hint{font-size:11px;color:var(--muted);font-weight:400}
.notelist{max-height:420px;overflow:auto}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:11px;
  align-items:start;max-height:calc(100vh - 235px);overflow:auto;padding-right:6px}
.cards::-webkit-scrollbar{width:6px}
.cards::-webkit-scrollbar-thumb{background:#D3D6DA;border-radius:3px}
.row{align-items:stretch}
.view[data-view="overview"] .row{align-items:start}
.cards.wide{grid-template-columns:repeat(auto-fill,minmax(320px,1fr))}
.mcard{background:var(--bg);border:1px solid var(--line);border-radius:10px;
  padding:12px 14px;display:flex;flex-direction:column;gap:7px;min-width:0}
.mcard .date{font-size:11px;color:var(--pink);font-weight:600}
.mcard .txt{font-size:12.5px;line-height:1.65;color:var(--text);word-break:break-word}
.mcard .meta{font-size:10px;color:var(--muted);word-break:break-all}
.mcard .name{font-size:13.5px;font-weight:600}
.mcard .foot{display:flex;align-items:flex-end;justify-content:space-between;
  gap:6px;margin-top:auto;flex-wrap:wrap}
.mcard .foot .meta{flex:1 1 110px;min-width:0;line-height:1.45}
.mcard .ptags{margin-top:2px}
.nrow{display:grid;grid-template-columns:1fr auto;gap:10px;align-items:start;
  padding:7px 0;border-bottom:1px solid var(--line)}
.nrow:last-child{border-bottom:0}
.nrow .txt{font-size:12px;line-height:1.55;color:var(--text);word-break:break-word}
.nrow .meta{font-size:10px;color:var(--muted);margin-top:2px}
.nbtn{font-size:10px;color:var(--pink);background:var(--pink-soft);
  border:0;border-radius:6px;padding:3px 8px;cursor:pointer;white-space:nowrap;flex:none}
.nbtn:hover{background:#FFE1EA}
.nbtn:disabled{opacity:.45;cursor:default}
.frow{display:flex;gap:6px;margin-top:4px}
.fbtn{font-size:10px;color:var(--muted);background:transparent;border:1px solid var(--line);
  border-radius:5px;padding:1px 7px;cursor:pointer}
.fbtn:hover{color:var(--text);border-color:#C9CDD2}
.fbtn.on-good{color:var(--green);border-color:rgba(0,181,120,.5);background:rgba(0,181,120,.08)}
.fbtn.on-bad{color:var(--pink);border-color:rgba(251,114,153,.5);background:var(--pink-soft)}
.grid2048{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;max-width:320px}
.c2048{aspect-ratio:1;display:flex;align-items:center;justify-content:center;
  border-radius:6px;font-size:18px;font-weight:600;color:#5a4a3a;background:#cdc1b4}
.c2048.v2{background:#eee4da}.c2048.v4{background:#ede0c8}
.c2048.v8{background:#f2b179;color:#fff}.c2048.v16{background:#f59563;color:#fff}
.c2048.v32{background:#f67c5f;color:#fff}.c2048.v64{background:#f65e3b;color:#fff}
.c2048.v128{background:#edcf72;color:#fff;font-size:16px}
.c2048.v256{background:#edcc61;color:#fff;font-size:16px}
.c2048.v512{background:#edc850;color:#fff;font-size:16px}
.c2048.v1024{background:#edc53f;color:#fff;font-size:14px}
.c2048.v2048{background:#edc22e;color:#fff;font-size:13px}
.ptags{display:flex;flex-wrap:wrap;gap:4px;margin-top:4px}
.ptag{font-size:10px;color:var(--accent);background:var(--blue-soft);border-radius:4px;padding:0 6px}
.ptag.bad{color:var(--pink);background:var(--pink-soft)}
.prow{padding:8px 0;border-bottom:1px solid var(--line)}
.prow:last-child{border-bottom:0}
.prow .who{font-size:12px;color:var(--text);font-weight:500}
.prow .sum{font-size:12px;color:var(--text);line-height:1.55;margin-top:3px;white-space:pre-wrap}
.levelopt{font-size:10px;color:var(--red);background:rgba(244,90,90,.08);
  border-radius:6px;padding:0 6px;align-self:flex-start;margin-top:2px}
footer{color:var(--muted);text-align:center;font-size:11px;padding:6px 0 24px}
body.appmode footer{display:none}
body.appmode main{padding-bottom:18px}
.setbtn{font-size:12px;color:#fff;background:var(--pink);border:0;border-radius:999px;
  padding:6px 16px;cursor:pointer;font-weight:500;box-shadow:0 2px 8px rgba(251,114,153,.3)}
.setbtn:hover{background:#FC8BAB}
.themebtn{font-size:12px;color:var(--muted);background:transparent;border:1px solid var(--line);
  border-radius:999px;padding:5px 12px;cursor:pointer}
.themebtn:hover{color:var(--text);border-color:#C9CDD2}
.modal{position:fixed;inset:0;background:rgba(24,25,28,.45);display:none;z-index:20;
  align-items:flex-start;justify-content:center;padding:40px 16px;overflow:auto}
.modal.open{display:flex}
.sheet{width:min(720px,100%);background:var(--card);border:1px solid var(--line);
  border-radius:14px;padding:20px 22px;display:flex;flex-direction:column;gap:14px;
  box-shadow:0 12px 40px rgba(0,0,0,.15)}
.sheet h3{margin:0;font-size:16px;font-weight:600}
.sheet h4{margin:6px 0 0;font-size:12px;color:var(--pink);font-weight:600;
  display:flex;align-items:center;gap:6px}
.sheet h4::before{content:"";width:3px;height:12px;border-radius:2px;background:var(--pink)}
.field{display:flex;flex-direction:column;gap:5px}
.field label{font-size:12px;color:var(--muted)}
.field input,.field textarea{background:var(--bg);border:1px solid var(--line);border-radius:8px;
  color:var(--text);padding:9px 11px;font:inherit;font-size:13px;width:100%;outline:none}
.field select{background:var(--bg);border:1px solid var(--line);border-radius:8px;
  color:var(--text);padding:9px 11px;font:inherit;font-size:13px;width:100%;outline:none}
.field select:focus{border-color:var(--pink);box-shadow:0 0 0 3px rgba(251,114,153,.12)}
.field input:focus,.field textarea:focus{border-color:var(--pink);
  box-shadow:0 0 0 3px rgba(251,114,153,.12)}
.field textarea{min-height:70px;resize:vertical}
.grid2f{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.grid3f{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.wizhead{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.wizsteps{display:flex;gap:6px;flex-wrap:wrap}
.wizsteps button{font-size:12px;border:1px solid var(--line);background:var(--bg);color:var(--muted);
  border-radius:999px;padding:5px 12px;cursor:pointer}
.wizsteps button.on{background:var(--pink-soft);border-color:var(--pink);color:var(--pink);font-weight:600}
.wizpage{display:flex;flex-direction:column;gap:12px}
.wizpage[hidden]{display:none}
.presets{display:flex;gap:8px;flex-wrap:wrap}
.preset{flex:1 1 150px;text-align:left;background:var(--bg);border:1px solid var(--line);
  border-radius:10px;padding:9px 12px;cursor:pointer;display:flex;flex-direction:column;gap:2px}
.preset b{font-size:13px;color:var(--text)}
.preset span{font-size:11px;color:var(--muted);line-height:1.4}
.preset.on{border-color:var(--pink);background:var(--pink-soft)}
.draftbox{display:flex;gap:8px;align-items:flex-start;flex-wrap:wrap}
.draftbox .field{flex:1 1 320px}
.adv summary{font-size:12px;color:var(--pink);cursor:pointer;margin:2px 0 4px}
.inline{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--muted)}
.inline input[type=checkbox]{width:16px;height:16px;accent-color:var(--pink)}
.sheet .actions{display:flex;gap:10px;justify-content:flex-end;align-items:center;margin-top:4px}
.btn{font-size:13px;border-radius:8px;padding:8px 16px;cursor:pointer;border:1px solid var(--line);
  background:var(--card);color:var(--text)}
.btn:hover{border-color:#C9CDD2}
.btn.primary{background:var(--pink);border-color:var(--pink);color:#fff;font-weight:500}
.btn.primary:hover{background:#FC8BAB;border-color:#FC8BAB}
.btn:disabled{opacity:.5;cursor:default}
.msg{font-size:12px;color:var(--muted);margin-right:auto}
.qqbox{display:flex;gap:14px;align-items:flex-start}
.qqbox img{width:150px;height:150px;border-radius:10px;background:#fff;padding:6px;
  border:1px solid var(--line);display:none}
.qqbox img.show{display:block}
@media (max-width:900px){.top,.two,.three{grid-template-columns:1fr}header{padding:12px 16px}
  .grid2f,.grid3f{grid-template-columns:1fr}
  .layout{grid-template-columns:1fr;padding:12px;gap:12px}
  .side{position:static;flex-direction:row;align-items:center;overflow-x:auto;
    max-height:none;padding:8px;gap:4px;border-radius:10px}
  .side .brand,.side h5,.side .sidefoot{display:none}
  .side a{white-space:nowrap;padding:6px 10px}
  .item .t{flex-basis:76px}}
</style>

</head>
<body>
<header>
  <div class="who">
    <div class="avatar" id="avatar">A</div>
    <div>
      <h1 id="name">AI BOT</h1>
      <div class="sub" id="sub">连接中…</div>
    </div>
  </div>
  <div class="right">
    <button class="themebtn" id="themeBtn">暗色</button>
    <span class="live"><span class="dot" id="dot"></span><span id="liveText">实时</span></span>
    <span id="clock"></span>
  </div>
</header>
<div class="layout">
<aside class="side">
  <div class="brand">
    <span class="avatar" id="sideAvatar">A</span>
    <div><b id="sideName">AI BOT</b><div class="sub" id="sideSub">连接中…</div></div>
  </div>
  <h5>看现在</h5>
  <a data-view="overview" class="active"><i class="dot2"></i>总览</a>
  <a data-view="today"><i class="dot2"></i>今天在忙</a>
  <h5>看内容</h5>
  <a data-view="mind"><i class="dot2"></i>随想与日记</a>
  <a data-view="people"><i class="dot2"></i>关系与画像</a>
  <a data-view="memory"><i class="dot2"></i>记忆体检</a>
  <a data-view="voice"><i class="dot2"></i>说话方式</a>
  <a data-view="lab"><i class="dot2"></i>实验与素材</a>
  <a data-view="books"><i class="dot2"></i>读过的</a>
  <a data-view="world"><i class="dot2"></i>世界观与关系</a>
  <a data-view="traits"><i class="dot2"></i>性格与兴趣</a>
  <div class="sidefoot">
    <button class="setbtn" id="sideSetup" style="width:100%">设置</button>
  </div>
</aside>

<main>
  <section class="view active" data-view="overview">
    <section class="card firstrun" id="firstrun">
      <h2>欢迎，先把 AI BOT 配起来</h2>
      <div class="meta">选个模板或者写一句话，填上 API Key，扫码登录 QQ 就能跑；不用改配置文件。</div>
      <div class="steps">
        <span><i>1</i>挑人设模板</span>
        <span><i>2</i>填 API Key</span>
        <span><i>3</i>扫码登录 QQ</span>
        <span><i>4</i>启动</span>
      </div>
      <div><button class="btn primary" id="firstrunBtn">开始设置</button></div>
    </section>
    <section class="card offline" id="offlineWarn" hidden>
      <h2>NapCat 掉线了</h2>
      <div class="meta" id="offlineText">—</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <button class="btn primary" id="offlineQr">去扫码</button>
        <button class="btn" id="offlineRestart">重启 NapCat</button>
      </div>
    </section>
    <section class="row top">
      <article class="card doing">
        <h2>此刻在做什么</h2>
        <div><span class="kind" id="doingKind">—</span></div>
        <div class="big" id="doingText">…</div>
        <div class="meta" id="doingMeta"></div>
      </article>
      <article class="card">
        <h2>情绪</h2>
        <div class="big" id="moodLabel">…</div>
        <div class="bars" id="moodBars"></div>
      </article>
      <article class="card">
        <h2>身体</h2>
        <div class="big" id="bodyLabel">…</div>
        <div class="bars" id="bodyBars"></div>
        <div class="meta" id="bodyMeta"></div>
      </article>
    </section>
    <section class="row two">
      <article class="card">
        <h2>学习</h2>
        <div class="big" id="learnBig">…</div>
        <div class="meta" id="learnMeta"></div>
        <div class="list" id="learnRecent"></div>
      </article>
      <article class="card">
        <h2>今天</h2>
        <div class="big" id="todayBig">…</div>
        <div class="meta" id="todayMeta"></div>
        <div class="bar" id="tokenBar"></div>
        <div class="grid2" id="todayGrid"></div>
      </article>
    </section>
    <section class="row two">
      <article class="card">
        <h2>最近的聊天</h2>
        <div class="list" id="messages"></div>
      </article>
      <article class="card">
        <h2>最近动静</h2>
        <div class="list" id="feed"></div>
      </article>
    </section>
  </section>

  <section class="view" data-view="today">
    <section class="row two">
      <article class="card">
        <h2>今天的日程</h2>
        <div class="meta" id="planTheme"></div>
        <div class="plan" id="plan"></div>
      </article>
      <article class="card">
        <h2>她在玩的 2048 <span class="hint" id="g2048meta"></span></h2>
        <div class="grid2048" id="g2048"></div>
      </article>
    </section>
    <section class="row two">
      <article class="card">
        <h2>她看到的</h2>
        <div class="visual-wrap">
          <img id="visualImg" alt="她看到的画面" style="display:none">
        </div>
        <div class="meta" id="visualMeta">还没读到她的画面</div>
      </article>
      <article class="card">
        <h2>她在玩</h2>
        <div class="big" id="gameTitle">没在玩网页解谜</div>
        <div class="meta" id="gameMeta"></div>
        <div class="list" id="gameClues"></div>
      </article>
    </section>
  </section>

  <section class="view" data-view="mind">
    <section class="row two">
      <article class="card">
        <h2>脑子里</h2>
        <div class="cards" id="thoughts"></div>
      </article>
      <article class="card">
        <h2>最近写的</h2>
        <div class="cards" id="diary"></div>
      </article>
    </section>
    <section class="row two">
      <article class="card">
        <h2>手上的事</h2>
        <div class="list" id="tasks"></div>
      </article>
    </section>
  </section>

  <section class="view" data-view="people">
    <section class="row two">
      <article class="card">
        <h2>人物画像 <span class="hint" id="userProfCount"></span></h2>
        <div class="cards wide" id="userProfiles"></div>
      </article>
      <article class="card">
        <h2>群画像 <span class="hint" id="groupProfCount"></span></h2>
        <div class="cards wide" id="groupProfiles"></div>
      </article>
    </section>
  </section>

  <section class="view" data-view="memory">
    <section class="row two">
      <article class="card">
        <h2>记忆概况</h2>
        <div class="grid2" id="memStats"></div>
      </article>
      <article class="card">
        <h2>搜索记忆</h2>
        <div class="inline" style="gap:8px">
          <input id="memSearch" placeholder="输入关键词，回车搜索"
            style="flex:1;background:var(--bg);border:1px solid var(--line);
            border-radius:8px;color:var(--text);padding:8px 10px;font:inherit">
          <button class="btn" id="memSearchBtn">搜索</button>
        </div>
        <div class="cards" id="memResults"></div>
      </article>
    </section>
    <section class="card">
      <h2>疑似重复 <span class="hint" id="memDupCount"></span></h2>
      <div class="cards wide" id="memGroups"></div>
    </section>
  </section>

  <section class="view" data-view="voice">
    <section class="row two">
      <article class="card">
        <h2>说话习惯 <span class="hint" id="noteCount"></span></h2>
        <div class="hint" style="margin-bottom:6px">不喜欢哪条就点右边删掉；她在跑的话，一分钟内生效。</div>
        <div class="cards" id="learned"></div>
      </article>
      <article class="card">
        <h2>评价 <span class="hint" id="fbCount"></span></h2>
        <div class="hint" style="margin-bottom:6px">发消息时挑最像的 3 条当对照；攒够 8 条新差评会自动归纳成一两条习惯，出现在左边“说话习惯”里。</div>
        <div class="cards" id="feedback"></div>
      </article>
    </section>
  </section>

  <section class="view" data-view="lab">
    <section class="row two">
      <article class="card">
        <h2>待办 <span class="hint" id="commitCount"></span></h2>
        <div class="list" id="commitments"></div>
      </article>
      <article class="card">
        <h2>最近见闻</h2>
        <div class="cards" id="highlights"></div>
      </article>
    </section>
    <section class="row two">
      <article class="card">
        <h2>玩笑 / 认真信号 <span class="hint" id="signalCount"></span></h2>
        <div class="hint" style="margin-bottom:6px">玩笑信号</div>
        <div class="tagrow" id="signalsPlayful"></div>
        <div class="hint" style="margin:8px 0 6px">认真/生气信号</div>
        <div class="tagrow" id="signalsSerious"></div>
      </article>
      <article class="card">
        <h2>群名与别名</h2>
        <div class="list" id="groups"></div>
      </article>
    </section>
    <section class="row two">
      <article class="card">
        <h2>场景库</h2>
        <div class="cards" id="scenes"></div>
      </article>
      <article class="card">
        <h2>实验与技能</h2>
        <div class="list" id="experiments"></div>
        <div class="list" id="skills"></div>
      </article>
    </section>
  </section>

  <section class="view" data-view="books">
    <section class="row two">
      <article class="card">
        <h2>阅读进度</h2>
        <div class="cards" id="reading"></div>
      </article>
      <article class="card">
        <h2>知识卡 <span class="hint" id="knowledgeCount"></span></h2>
        <div class="cards" id="knowledge"></div>
      </article>
    </section>
  </section>

  <section class="view" data-view="world">
    <section class="row two">
      <article class="card">
        <h2>她所在的地方</h2>
        <div class="big" id="worldPlace">…</div>
        <div class="meta" id="worldMeta"></div>
        <div class="list" id="worldTimetable"></div>
      </article>
      <article class="card">
        <h2>外面的动静</h2>
        <div class="list" id="worldNews"></div>
      </article>
    </section>
    <section class="row two">
      <article class="card">
        <h2>身边的人</h2>
        <div class="list" id="worldPeople"></div>
      </article>
      <article class="card">
        <h2>常去的地方</h2>
        <div class="list" id="worldPlaces"></div>
      </article>
    </section>
  </section>

  <section class="view" data-view="traits">
    <section class="row two">
      <article class="card">
        <h2>性格</h2>
        <div class="bars" id="traits"></div>
      </article>
      <article class="card">
        <h2>兴趣</h2>
        <div class="bars" id="interests"></div>
        <div class="tagrow" id="keywords" style="margin-top:6px"></div>
        <h2 style="margin-top:6px">记忆</h2>
        <div class="grid2" id="stats"></div>
      </article>
    </section>
  </section>

  <footer id="footer">只监听本机 · 每 5 秒刷新</footer>
</main>
</div>

<div class="modal" id="setupModal">
  <div class="sheet">
    <div class="wizhead">
      <h3 id="setupTitle">设置</h3>
      <div class="wizsteps" id="wizSteps">
        <button data-step="persona" class="on">1 人设</button>
        <button data-step="api">2 API</button>
        <button data-step="qq">3 QQ</button>
        <button data-step="run">4 运行</button>
      </div>
    </div>
    <div class="msg" id="setupMsg">填完一页点“下一步”，最后保存生效。</div>

    <section class="wizpage" data-page="persona">
      <h4>从模板开始</h4>
      <div class="presets" id="presetBar"></div>
      <div class="draftbox">
        <div class="field"><label>或者用一句话捏人（需要先填 API Key）</label>
          <textarea id="setBrief" placeholder="例：一个嘴硬心软的学姐，喜欢打游戏，被夸会脸红，平时爱损人"></textarea></div>
        <div style="display:flex;flex-direction:column;gap:6px">
          <button class="btn" id="draftBtn">帮我写完整</button>
          <span class="msg" id="draftMsg"></span>
        </div>
      </div>

      <h4>基本设定</h4>
      <div class="grid3f">
        <div class="field"><label>名字</label><input id="setName"></div>
        <div class="field"><label>性别</label><input id="setGender"></div>
        <div class="field"><label>年龄</label><input id="setAge"></div>
      </div>
      <div class="field"><label>身份自述（她是谁、怎么过日子、说话什么调子）</label>
        <textarea id="setIdentity"></textarea></div>
      <div class="grid2f">
        <div class="field"><label>兴趣（逗号分隔）</label><input id="setInterests"></div>
        <div class="field"><label>小毛病（逗号分隔）</label><input id="setQuirks"></div>
      </div>
      <details class="adv">
        <summary>进阶：九个性格数值（0~1，之后会被经历改写）</summary>
        <div class="grid3f" id="setTraits" style="margin-top:8px"></div>
      </details>

      <h4>初始记忆</h4>
      <div class="field"><label>每行一条，会写进长期记忆</label>
        <textarea id="setMemories" placeholder="主人叫小明，做游戏开发&#10;她怕打雷"></textarea></div>
      <label class="inline"><input type="checkbox" id="setInherit" checked>
        继承通用说话习惯和场景（去 AI 腔的底子）</label>
      <label class="inline"><input type="checkbox" id="setReset">
        清空现有性格/记忆，按新设定重来（会先备份 persona.json）</label>
    </section>

    <section class="wizpage" data-page="api" hidden>
      <h4>模型服务</h4>
      <div class="grid2f">
        <div class="field"><label>厂商</label>
          <select id="setProvider"></select></div>
        <div class="field"><label>模型</label>
          <input id="setModel" list="modelList" placeholder="deepseek-chat" autocomplete="off">
          <datalist id="modelList"></datalist>
          <select id="modelPick" hidden></select>
          <div class="msg" id="modelHint"></div></div>
      </div>
      <div class="field"><label>API Key（必填）</label>
        <input id="setDeepseekKey" placeholder="sk-..." autocomplete="off"></div>
      <details class="adv">
        <summary>进阶：接口地址（换中转或自建服务时改）</summary>
        <div class="field" style="margin-top:8px"><label>base_url</label>
          <input id="setBaseUrl" placeholder="https://api.deepseek.com" autocomplete="off"></div>
        <div class="msg" id="providerNote"></div>
      </details>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
        <button class="btn" id="listModelsBtn">拉取可用模型</button>
        <button class="btn" id="testApiBtn">测试连接</button>
        <span class="msg" id="testApiMsg"></span>
      </div>
      <div class="field"><label>魔搭 ModelScope 访问令牌（可选，跑小任务省钱）</label>
        <input id="setCheapKey" placeholder="ms-..." autocomplete="off"></div>
      <div class="msg">Key 只在本地保存，不会上传。测试用的是你当前填的这个，不保存也能测。</div>
    </section>

    <section class="wizpage" data-page="qq" hidden>
      <h4>机器人 QQ</h4>
      <div class="grid2f">
        <div class="field"><label>机器人 QQ 号</label><input id="setSelfId" placeholder="10001"></div>
        <div class="field"><label>管理员 QQ（逗号分隔）</label><input id="setAdmins"></div>
      </div>
      <div class="qqbox">
        <div>
          <div class="msg" id="qqStatus">检查中…</div>
          <div style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap">
            <button class="btn" id="qqStart">启动 NapCat</button>
            <button class="btn" id="qqRestart">重新登录</button>
            <button class="btn" id="qqGuide">NapCat 怎么装</button>
            <button class="btn" id="napcatInstall">自动安装 NapCat</button>
          </div>
          <div class="msg" id="qqHint" style="margin-top:6px"></div>
          <div class="msg" id="qqKick" style="margin-top:6px"></div>
        </div>
        <img id="qqQr" alt="QQ 登录二维码">
      </div>
    </section>

    <section class="wizpage" data-page="run" hidden>
      <h4>运行状态</h4>
      <div class="inline" style="gap:10px;flex-wrap:wrap">
        <span class="msg" id="botStatus">检查中…</span>
        <button class="btn" id="botStart">启动 Bot</button>
        <button class="btn" id="botStop">停止 Bot</button>
        <button class="btn" id="makeShortcut">创建桌面快捷方式</button>
      </div>
      <div class="msg">第一次跑起来之后，可以直接关掉这个窗口；Bot 和 NapCat 在后台继续跑。想让它开机自动起，点上面的快捷方式（会同时放进启动项）。</div>

      <h4 style="margin-top:14px">功能开关</h4>
      <div class="inline" id="featureBox" style="gap:14px;flex-wrap:wrap"></div>
      <div class="msg">关掉就不跑：不进提示词、不排日程、不自己发消息。改完点「保存功能开关」。</div>
      <button class="btn" id="featureSave" style="margin-top:6px">保存功能开关</button>

      <h4 style="margin-top:14px">自主活动预算</h4>
      <div class="inline" style="gap:10px;flex-wrap:wrap">
        <span class="msg" id="budgetStatus">读取中…</span>
      </div>
      <div class="inline" style="gap:8px;flex-wrap:wrap;margin-top:6px">
        <input id="budgetInput" type="number" min="1000" step="10000" style="width:150px"
               placeholder="每天 token 数">
        <button class="btn" id="budgetSave">保存预算</button>
        <button class="btn" id="budgetReset">清零今天</button>
      </div>
      <div class="msg">只算她给自己安排的事；聊天、回复、主动消息不算。改完立刻生效。</div>

      <h4 style="margin-top:14px">B 站登录</h4>
      <div class="inline" style="gap:10px;flex-wrap:wrap">
        <span class="msg" id="biliStatus">检查中…</span>
        <button class="btn" id="biliLogin">登录 B 站</button>
      </div>
      <div class="msg" id="biliHint">B 站只把 CC 字幕给登录用户。点它会弹一个 B 站窗口，扫码进来就自动保存；如果 Bot 正开着浏览器，会先停一下再自己回来。</div>
    </section>

    <div class="actions">
      <span class="msg" id="setupResult"></span>
      <button class="btn" id="wizPrev">上一步</button>
      <button class="btn" id="wizNext">下一步</button>
      <button class="btn" id="setupClose">关闭</button>
      <button class="btn primary" id="setupSave">保存并生效</button>
    </div>
  </div>
</div>

<script>
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const empty = t => `<div class="empty">${esc(t)}</div>`;
const pct = v => Math.max(0, Math.min(100, Math.round(v * 100)));

const TRAITS = {warmth:"温柔",snark:"毒舌",curiosity:"好奇",patience:"耐心",
  pride:"傲气",playfulness:"爱玩",directness:"直爽",moodiness:"情绪化",mischief:"小坏",
  sensitivity:"敏感",clinginess:"依赖",duty:"责任心",optimism:"乐观",self_control:"自控",grudge:"记仇"};
const STATUS = {done:["做了","b-done"],skipped:["没做","b-skip"],due:["到点了","b-due"],pending:["待做",""]};

function render(s){
  document.title = (s.name || "她") + " · 现在";
  document.getElementById("name").textContent = s.name || "她";
  document.getElementById("avatar").textContent = (s.name || "她").slice(0,1);
  const running = s.running;
  const configured = s.configured !== false;
  document.getElementById("sub").textContent = configured
    ? `${s.date} · ${running ? "在跑" : "进程没在跑"}` + (s.pid ? ` · PID ${s.pid}` : "")
    : "还没配置 · 点「设置」开始";
  const firstrun = document.getElementById("firstrun");
  if (firstrun) firstrun.style.display = configured ? "none" : "flex";
  const np = s.napcat || {};
  const offline = document.getElementById("offlineWarn");
  if (offline) {
    offline.hidden = !!np.onebot;
    if (np.onebot) {
      document.getElementById("offlineText").textContent = "";
    } else {
      document.getElementById("offlineText").textContent = np.webui
        ? (np.login_needed ? "QQ 登录已失效，需要重新扫码。" : "NapCat 在运行，但还没连上，可能正在等扫码。")
        : "NapCat 没在运行，点下面重启。";
    }
  }
  const sideName = document.getElementById("sideName");
  const sideSub = document.getElementById("sideSub");
  const sideAvatar = document.getElementById("sideAvatar");
  if (sideName) sideName.textContent = s.name || "她";
  if (sideAvatar) sideAvatar.textContent = (s.name || "她").slice(0,1);
  if (sideSub) sideSub.textContent = configured ? (running ? "在跑" : "没在跑") : "未配置";
  document.getElementById("dot").className = "dot" + (running ? "" : " off");
  document.getElementById("liveText").textContent = running ? "在线" : "离线";

  const d = s.doing || {};
  document.getElementById("doingKind").textContent = d.label || "—";
  document.getElementById("doingText").textContent = d.text || "…";
  document.getElementById("doingMeta").textContent = d.meta || "";

  const m = s.mood || {};
  document.getElementById("moodLabel").textContent = m.label || "—";
  const val = Number(m.valence ?? 0);
  const mood = [
    ["心情", (val + 1) / 2, val.toFixed(2), "green"],
    ["烦躁", m.irritation ?? 0, (m.irritation ?? 0).toFixed(2), "pink"],
    ["精力", m.energy ?? 0, (m.energy ?? 0).toFixed(2), "amber"],
  ];
  document.getElementById("moodBars").innerHTML = mood.map(([n,v,t,c]) =>
    `<div class="brow"><span>${n}</span><div class="bar"><i class="${c}" style="width:${pct(v)}%"></i></div><b>${t}</b></div>`
  ).join("");

  const learn = s.learning || {};
  const learnBig = document.getElementById("learnBig");
  if (learnBig) {
    learnBig.textContent = `习惯 ${learn.style_count || 0} 条`;
    document.getElementById("learnMeta").textContent =
      `技能 ${(s.skills || []).length} · 知识卡 ${(s.knowledge || []).length}`;
    document.getElementById("learnRecent").innerHTML =
      (learn.style_recent || []).map(t => `<div class="row-item">${esc(t)}</div>`).join("")
      || `<div class="empty">还没有学到新的说话习惯</div>`;
  }

  const bodyState = s.body || {};
  const bodyLabel = document.getElementById("bodyLabel");
  if (bodyLabel) {
    bodyLabel.textContent = bodyState.asleep ? "在睡觉" : (bodyState.summary || "—");
    const bars = [
      ["精力", bodyState.energy ?? 0, "amber"],
      ["饿", bodyState.hunger ?? 0, "pink"],
      ["渴", bodyState.thirst ?? 0, "green"],
    ];
    document.getElementById("bodyBars").innerHTML = bars.map(([n,v,c]) =>
      `<div class="brow"><span>${n}</span><div class="bar"><i class="${c}" style="width:${pct(v)}%"></i></div><b>${Math.round((v||0)*100)}</b></div>`
    ).join("");
    const pain = bodyState.pain || 0;
    document.getElementById("bodyMeta").textContent =
      `零花钱 ${bodyState.money ?? 0} 元` +
      (pain > 0 ? ` · ${bodyState.pain_site || "身上"}疼 ${Math.round(pain*100)}` : "");
  }

  const tok = s.tokens || {};
  const spend = tok.spent || 0, budget = tok.budget || 1;
  document.getElementById("todayBig").textContent = `自主 ${spend.toLocaleString()} / ${budget.toLocaleString()}`;
  const qz = s.qzone || {};
  document.getElementById("todayMeta").textContent = `今天发空间 ${qz.count || 0}/${qz.limit || 0} 条`;
  document.getElementById("tokenBar").innerHTML = `<i style="width:${pct(spend/budget)}%"></i>`;
  const st = s.stats || {};
  const body = s.body || {};
  document.getElementById("todayGrid").innerHTML = [
    ["钱", (body.money ?? 0) + " 元"], ["身体", body.summary || "—"],
    ["记忆", st.memories], ["聊天", st.messages], ["联系人", st.users], ["表情包", s.stickers],
    ["自我", st.region_self], ["语义", st.region_semantic],
    ["情景", st.region_episodic], ["关系", st.region_relational]
  ].map(([k,v]) => `<div class="kv"><span>${k}</span><b>${v ?? 0}</b></div>`).join("");

  const vis = s.visual || {};
  const vimg = document.getElementById("visualImg");
  const vmeta = document.getElementById("visualMeta");
  if (vis.available) {
    vimg.style.display = "block";
    vimg.src = "/visual.jpg?t=" + Date.now();
    const kind = vis.kind === "live" ? "正在看" : "刚看过";
    vmeta.textContent = `${vis.label || "画面"} · ${vis.at || ""} · ${kind}`;
  } else {
    vimg.style.display = "none";
    vmeta.textContent = "她还没看什么，或者浏览器没开。";
  }

  const game = s.game || {};
  const gTitle = document.getElementById("gameTitle");
  const gMeta = document.getElementById("gameMeta");
  const gClues = document.getElementById("gameClues");
  if (game.available) {
    gTitle.textContent = `${game.title} · ${game.status}`;
    gMeta.textContent = [
      `第 ${game.turns} 轮`,
      game.progress ? `进度：${game.progress}` : "",
      game.updated || ""
    ].filter(Boolean).join(" · ");
    gClues.innerHTML = (game.clues || []).length
      ? game.clues.slice().reverse().map(c =>
          `<div class="item"><div class="x">${esc(c)}</div></div>`).join("")
      : empty("还没记下线索");
  } else {
    gTitle.textContent = "没在玩网页解谜";
    gMeta.textContent = "";
    gClues.innerHTML = empty("私聊跟她说：继续玩沂河往事，玩到通关");
  }

  const plan = s.plan;
  if (!plan || !(plan.items || []).length) {
    document.getElementById("planTheme").textContent = "";
    document.getElementById("plan").innerHTML = empty("今天还没排日程");
  } else {
    document.getElementById("planTheme").textContent = plan.theme ? "今天想：" + plan.theme : "";
    document.getElementById("plan").innerHTML = plan.items.map(it => {
      const [label, cls] = STATUS[it.status] || ["待做", ""];
      return `<div class="pitem">
        <div class="time">${esc(it.time)}</div>
        <div class="body">
          <div class="title">${esc(it.title)} <span class="badge ${cls}">${label}</span></div>
          ${it.result ? `<div class="res">${esc(it.result)}</div>` : ""}
        </div></div>`;
    }).join("");
  }

  const thoughts = s.thoughts || [];
  document.getElementById("thoughts").innerHTML = thoughts.length
    ? thoughts.map(t => `<div class="mcard"><div class="date">${esc(t.t)}</div><div class="txt">${esc(t.text)}</div></div>`).join("")
    : empty("最近没有独处随想");

  const diary = s.diary || [];
  document.getElementById("diary").innerHTML = diary.length
    ? diary.map(t => `<div class="mcard"><div class="date">${esc(t.t)}</div><div class="txt">${esc(t.text)}</div></div>`).join("")
    : empty("今天还没写日记");

  const feed = s.feed || [];
  document.getElementById("feed").innerHTML = feed.length
    ? feed.map(f => `<div class="item">
        <div class="t">${esc(f.t)}</div>
        <div class="x"><span class="badge b-wait">${esc(f.label)}</span> ${esc(f.text)}
        ${f.level !== "INFO" ? `<div class="levelopt">${esc(f.level)}</div>` : ""}</div>
      </div>`).join("")
    : empty("没有新动静");

  const promises = s.promises || [];
  document.getElementById("tasks").innerHTML = promises.length
    ? promises.map(p => `<div class="item"><div class="t">${esc(p.due)}</div>
        <div class="x"><b>${esc(p.request)}</b>
        <div class="meta">${esc(p.scope)} · ${esc(p.status)} · 已试 ${p.attempts} 次</div></div></div>`).join("")
    : empty("手上没有挂着的待办");

  const notes = s.style_notes || [];
  const totalNotes = (s.style_total ?? notes.length);
  const pendingDelete = s.style_pending || 0;
  document.getElementById("noteCount").textContent =
    `共 ${totalNotes} 条` + (pendingDelete ? ` · ${pendingDelete} 条删除待生效` : "");
  document.getElementById("learned").innerHTML = notes.length
    ? notes.map(n => `<div class="mcard">
        <div class="txt">${esc(n.text)}</div>
        <div class="foot">
          <div class="meta">${esc(n.origin || "")}${n.ts ? " · " + esc(n.ts) : ""} · 权重 ${esc(String(n.weight ?? 1))}</div>
          <button class="nbtn" data-note="${esc(n.text)}">删除</button>
        </div></div>`).join("")
    : empty("还没学到新的说话方式");

  const fb = s.feedback || {good: 0, bad: 0, items: []};
  document.getElementById("fbCount").textContent = `差评 ${fb.bad || 0} · 好评 ${fb.good || 0}`;
  const fitems = fb.items || [];
  document.getElementById("feedback").innerHTML = fitems.length
    ? fitems.map(x => `<div class="mcard">
        <div class="txt">${esc(x.text)}</div>
        <div class="foot">
          <div class="meta">${x.label < 0 ? "像AI" : "像人"} · ${esc(x.t)}${x.note ? " · 你说：" + esc(x.note) : ""}</div>
          <button class="nbtn fdel" data-fid="${x.id}">删除</button>
        </div></div>`).join("")
    : empty("还没有评价。在下面聊天里点“像AI/像人”就会记进来");

  const profs = s.profiles || [];
  const userProfs = profs.filter(p => p.kind === "user");
  const groupProfs = profs.filter(p => p.kind === "group");
  document.getElementById("userProfCount").textContent = `共 ${userProfs.length} 人`;
  document.getElementById("groupProfCount").textContent = `共 ${groupProfs.length} 个群`;
  const renderProf = list => list.length
    ? list.map(p => `<div class="mcard">
        <div class="name">${esc(p.name)}</div>
        <div class="txt">${esc(p.summary || "（还没写摘要）")}</div>
        ${p.recent ? `<div class="meta">最近：${esc(p.recent)}</div>` : ""}
        <div class="ptags">
          ${(p.likes || []).map(t => `<span class="ptag">喜欢 ${esc(t)}</span>`).join("")}
          ${(p.dislikes || []).map(t => `<span class="ptag bad">烦 ${esc(t)}</span>`).join("")}
          ${p.tone ? `<span class="ptag">${esc(p.tone)}</span>` : ""}
          ${p.share_ok === false ? `<span class="ptag bad">不欢迎分享</span>` : ""}
          ${p.proactive_ok === false ? `<span class="ptag bad">不欢迎主动</span>` : ""}
        </div>
        <div class="meta">${esc(p.updated)} 更新</div>
      </div>`).join("")
    : empty("还没写过");
  document.getElementById("userProfiles").innerHTML = renderProf(userProfs);
  document.getElementById("groupProfiles").innerHTML = renderProf(groupProfs);

  const g = s.game2048;
  const gridEl = document.getElementById("g2048");
  if (g && Array.isArray(g.board)) {
    gridEl.innerHTML = g.board.flat().map(v =>
      `<div class="c2048${v ? " v" + v : ""}">${v || ""}</div>`).join("");
    document.getElementById("g2048meta").textContent =
      `${g.score} 分 · ${g.turns} 步 · 最好 ${g.best}` + (g.over ? " · 已结束" : "");
  } else {
    gridEl.innerHTML = empty("还没开局");
  }

  const msgs = s.messages || [];
  document.getElementById("messages").innerHTML = msgs.length
    ? msgs.slice().reverse().map(x => {
        const isHer = x.role === "assistant" || x.role === "bot";
        const who = isHer ? (s.name || "她") : x.label;
        const mark = x.mark || 0;
        const tools = isHer ? `<div class="frow">
          <button class="fbtn ${mark===1?"on-good":""}" data-fb="1" data-id="${x.id}" data-scope="${esc(x.scope)}" data-text="${esc(x.content)}">像人</button>
          <button class="fbtn ${mark===-1?"on-bad":""}" data-fb="-1" data-id="${x.id}" data-scope="${esc(x.scope)}" data-text="${esc(x.content)}">像AI</button>
        </div>` : "";
        return `<div class="msg ${isHer ? "her" : ""}">
        <div class="head"><span class="who">${esc(who)}</span><span>${esc(x.t)}</span></div>
        <div class="text">${esc(x.content)}</div>${tools}</div>`; }).join("")
    : empty("最近没有聊天");

  const interests = s.interests || [];
  document.getElementById("interests").innerHTML = interests.length
    ? interests.map(x => `<div class="brow"><span>${esc(x.name)}</span>
        <div class="bar"><i style="width:${pct(x.value)}%"></i></div><b>${x.value.toFixed(2)}</b></div>`).join("")
    : empty("没有兴趣记录");
  const kws = s.keywords || [];
  document.getElementById("keywords").innerHTML = kws.map(k =>
    `<span class="tag">${esc(k.topic)} → ${esc((k.words || []).join(" / "))}</span>`).join("");

  document.getElementById("stats").innerHTML = [
    ["人物画像", st.user_profiles], ["群画像", st.group_profiles],
  ].map(([k,v]) => `<div class="kv"><span>${k}</span><b>${v ?? 0}</b></div>`).join("");

  const traits = s.traits || [];
  document.getElementById("traits").innerHTML = traits.map(t => {
    const name = TRAITS[t.name] || t.label || t.name;
    return `<div class="brow"><span>${esc(name)}</span>
      <div class="bar"><i style="width:${pct(t.value)}%"></i></div><b>${t.value.toFixed(2)}</b></div>`;
  }).join("");

  const tasks = s.commitments || [];
  const pendingPromises = (s.promises || []).map(p => ({
    promise: true,
    intent: "承诺",
    target: p.request,
    scope: p.scope,
    status: p.status,
    attempts: p.attempts,
    t: p.due,
    evidence: "",
  }));
  const commits = pendingPromises.concat(tasks);
  document.getElementById("commitCount").textContent =
    `任务 ${tasks.length} · 承诺 ${pendingPromises.length}`;
  document.getElementById("commitments").innerHTML = commits.length
    ? commits.map(c => `<div class="item"><div class="t">${esc(c.t)}</div>
        <div class="x"><b>${c.promise ? "承诺" : esc(c.intent)} · ${esc(c.target || c.instruction)}</b>
        <div class="meta">${esc(c.scope || "")}${c.scope ? " · " : ""}${esc(c.status)} · 已试 ${c.attempts} 次</div>
        ${c.evidence && c.evidence !== "{}" ? `<div class="meta">证据：${esc(c.evidence)}</div>` : ""}</div></div>`).join("")
    : empty("现在没有挂着的待办");

  const reading = s.reading || [];
  document.getElementById("reading").innerHTML = reading.length
    ? reading.map(item => {
        const total = Number(item.total || 0);
        const pos = Number(item.pos || 0);
        const percent = total ? Math.min(100, Math.round(pos * 100 / total)) : 0;
        return `<div class="mcard"><div class="date">${esc(item.title)}</div>
          <div class="txt">读到 ${pos}${total ? " / " + total : ""} 回</div>
          <div class="bar"><i style="width:${percent}%"></i></div>
          <div class="meta">${esc(item.source || "")}</div></div>`;
      }).join("")
    : empty("还没有在读的书");

  const knowledge = s.knowledge || [];
  document.getElementById("knowledgeCount").textContent = `共 ${knowledge.length} 张`;
  const knowledgeLabels = {book:"书", article:"文章", video:"视频", game:"游戏", topic:"资料", note:"笔记"};
  document.getElementById("knowledge").innerHTML = knowledge.length
    ? knowledge.map(item => `<div class="mcard">
        <div class="date">${esc(knowledgeLabels[item.kind] || item.kind || "知识")} · ${esc(item.updated || "")}</div>
        <div class="txt"><b>${esc(item.title)}</b><br>${esc(item.summary || "")}</div>
        ${(item.points || []).length ? `<div class="meta">要点：${esc((item.points || []).join("；"))}</div>` : ""}
        ${item.takeaway ? `<div class="meta">我的看法：${esc(item.takeaway)}</div>` : ""}
      </div>`).join("")
    : empty("还没有知识卡");

  const highlights = s.highlights || [];
  document.getElementById("highlights").innerHTML = highlights.length
    ? highlights.map(h => `<div class="mcard"><div class="date">${esc(h.t)}${h.told ? " · 已讲" : ""}</div>
        <div class="txt"><b>${esc(h.title)}</b><br>${esc(h.detail)}</div>
        ${h.url ? `<div class="meta">${esc(h.url)}</div>` : ""}</div>`).join("")
    : empty("最近没有留下具体见闻");

  const sg = s.signals || {playful: [], serious: []};
  const tag = x => `<span class="tag">${esc(x)}</span>`;
  document.getElementById("signalCount").textContent =
    `玩笑 ${sg.playful.length} · 认真 ${sg.serious.length}`;
  document.getElementById("signalsPlayful").innerHTML = (sg.playful || []).map(tag).join("");
  document.getElementById("signalsSerious").innerHTML = (sg.serious || []).map(tag).join("");

  const groups = s.groups || [];
  document.getElementById("groups").innerHTML = groups.length
    ? groups.map(g => `<div class="item"><div class="t">${esc(g.id)}</div>
        <div class="x"><b>${esc(g.name)}</b>
        <div class="meta">别名：${esc((g.aliases || []).join("、") || "无")}</div></div></div>`).join("")
    : empty("还没有群名记录");

  const scenes = s.scenes || [];
  document.getElementById("scenes").innerHTML = scenes.length
    ? scenes.map(sc => `<div class="mcard"><div class="txt"><b>${esc(sc.label)}</b><br>${esc((sc.notes || []).join("；"))}</div></div>`).join("")
    : empty("场景库还是空的");

  const exp = s.experiments || {};
  const expLines = Object.entries(exp).map(([k, v]) =>
    `<div class="item"><div class="x"><b>${esc(k)}</b><div class="meta">共 ${v.total} 次 · 采纳 ${v.accepted} 次</div></div></div>`
  );
  if (s.curriculum) expLines.unshift(`<div class="item"><div class="x"><b>自动课程</b><div class="meta">${esc(s.curriculum)}</div></div></div>`);
  document.getElementById("experiments").innerHTML = expLines.length ? expLines.join("") : empty("还没有实验记录");

  const skills = s.skills || [];
  document.getElementById("skills").innerHTML = skills.length
    ? skills.map(k => `<div class="item"><div class="x"><b>${esc(k.goal)}</b>
        <div class="meta">${k.enabled ? "启用" : "停用"} · 成功 ${k.success} / 失败 ${k.fail}</div></div></div>`).join("")
    : empty("还没有技能");

  document.getElementById("footer").textContent =
    `本地看板 · 只监听 127.0.0.1 · 每 5 秒刷新 · 数据 ${s.updated || ""}`;
}

async function tick(){
  try{
    const r = await fetch("/api/state", {cache:"no-store"});
    if(!r.ok) throw new Error("http " + r.status);
    render(await r.json());
  }catch(e){
    document.getElementById("dot").className = "dot off";
    document.getElementById("liveText").textContent = "断线";
  }
}
function clock(){
  const d = new Date();
  document.getElementById("clock").textContent =
    d.toLocaleTimeString("zh-CN", {hour12:false});
}
setInterval(clock, 1000); clock();

document.addEventListener("click", async ev => {
  const fbtn = ev.target.closest(".fbtn");
  if(fbtn){
    const body = {id: fbtn.dataset.id, scope: fbtn.dataset.scope,
                  text: fbtn.dataset.text, label: Number(fbtn.dataset.fb)};
    try{
      const res = await fetch("/api/feedback", {method:"POST",
        headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
      const data = await res.json();
      if(data.ok) tick();
    }catch(e){}
    return;
  }
  const btn = ev.target.closest(".nbtn");
  if(!btn || btn.disabled) return;
  if(btn.classList.contains("fdel")){
    const fid = btn.dataset.fid || "";
    if(!fid) return;
    try{
      const res = await fetch("/api/feedback/delete", {method:"POST",
        headers:{"Content-Type":"application/json"}, body: JSON.stringify({id: fid})});
      const data = await res.json();
      if(data.ok) tick();
    }catch(e){}
    return;
  }
  const text = btn.dataset.note || "";
  if(!text) return;
  if(!confirm("删掉这条说话习惯？  " + text)) return;
  btn.disabled = true;
  btn.textContent = "…";
  try{
    const res = await fetch("/api/style/delete", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text})
    });
    const data = await res.json();
    if(!data.ok) throw new Error("fail");
    btn.textContent = data.applied ? "已删" : "已提交";
    tick();
  }catch(e){
    btn.textContent = "失败";
    btn.disabled = false;
    setTimeout(() => { btn.textContent = "删除"; }, 1500);
  }
});

// ---------------- 设置面板 ----------------
const SETUP_TRAITS = {warmth:"温柔",snark:"毒舌",curiosity:"好奇",patience:"耐心",
  pride:"傲气",playfulness:"爱玩",directness:"直爽",moodiness:"情绪化",mischief:"小坏"};
const setupModal = document.getElementById("setupModal");
const traitBox = document.getElementById("setTraits");
let setupCache = null;
let wizStep = "persona";

function buildTraitInputs(traits) {
  traitBox.innerHTML = Object.entries(SETUP_TRAITS).map(([key, label]) => `
    <div class="field"><label>${label}（${key}）</label>
      <input type="number" step="0.05" min="0.02" max="0.98"
        id="trait_${key}" value="${(traits && traits[key] != null) ? traits[key] : 0.5}"></div>`
  ).join("");
}

function fillPersona(p, memories) {
  document.getElementById("setName").value = p.name || "";
  document.getElementById("setGender").value = p.gender || "";
  document.getElementById("setAge").value = p.age || "";
  document.getElementById("setIdentity").value = p.identity || "";
  document.getElementById("setInterests").value = (p.interests || []).join("，");
  document.getElementById("setQuirks").value = (p.quirks || []).join("，");
  buildTraitInputs(p.traits || {});
  if (memories && memories.length) {
    document.getElementById("setMemories").value = memories.join(String.fromCharCode(10));
  }
}

function renderPresets(items) {
  const bar = document.getElementById("presetBar");
  if (!items || !items.length) {
    bar.innerHTML = `<div class="msg">没有模板，直接手填也行。</div>`;
    return;
  }
  bar.innerHTML = items.map(p => `
    <button class="preset" data-preset="${esc(p.id)}">
      <b>${esc(p.label)}</b><span>${esc(p.blurb)}</span>
    </button>`).join("");
  bar.querySelectorAll(".preset").forEach(btn => {
    btn.addEventListener("click", () => {
      const p = (setupCache?.presets || []).find(item => item.id === btn.dataset.preset);
      if (!p) return;
      fillPersona(p.persona, p.memories);
      bar.querySelectorAll(".preset").forEach(b => b.classList.remove("on"));
      btn.classList.add("on");
      document.getElementById("draftMsg").textContent = "已套用模板，下面的内容都能改。";
    });
  });
}

function wizGo(step) {
  const pages = ["persona", "api", "qq", "run"];
  if (!pages.includes(step)) step = "persona";
  wizStep = step;
  document.querySelectorAll("#wizSteps button").forEach(btn => {
    btn.classList.toggle("on", btn.dataset.step === step);
  });
  document.querySelectorAll("#setupModal .wizpage").forEach(section => {
    section.hidden = section.dataset.page !== step;
  });
  document.getElementById("wizPrev").disabled = step === pages[0];
  document.getElementById("wizNext").disabled = step === pages[pages.length - 1];
  if (step === "run") { refreshBili(); refreshFeatures(); refreshBudget(); }
  setupModal.querySelector(".sheet").scrollTop = 0;
  setupModal.scrollTop = 0;
}

function currentProvider() {
  const id = document.getElementById("setProvider").value;
  return (setupCache?.providers || []).find(item => item.id === id) || {};
}

function fillModelOptions(models) {
  const names = (models || []).filter(Boolean);
  document.getElementById("modelList").innerHTML =
    names.map(name => `<option value="${esc(name)}"></option>`).join("");
  const pick = document.getElementById("modelPick");
  pick.innerHTML = names.length
    ? `<option value="">从列表里选一个模型…</option>` +
      names.map(name => `<option value="${esc(name)}">${esc(name)}</option>`).join("")
    : "";
  pick.hidden = !names.length;
  const hint = document.getElementById("modelHint");
  if (names.length) {
    hint.textContent = `共 ${names.length} 个可选；也可以直接在输入框里改。`;
  } else {
    hint.textContent = "";
  }
}

function applyProvider(id, fill) {
  const p = (setupCache?.providers || []).find(item => item.id === id) || {};
  if (fill) {
    document.getElementById("setBaseUrl").value = p.base_url || "";
    const model = document.getElementById("setModel").value.trim();
    if (!model || !(p.models || []).includes(model)) {
      document.getElementById("setModel").value = (p.models && p.models[0]) || "";
    }
  }
  document.getElementById("setDeepseekKey").placeholder =
    setupCache?.deepseek?.has_key ? "已配置，留空则不修改" : (p.key_hint || "sk-...");
  document.getElementById("providerNote").textContent = p.note || "";
  fillModelOptions(p.models || []);
}

async function openSetup() {
  const res = await fetch("/api/setup", {cache: "no-store"});
  const s = await res.json();
  setupCache = s;
  document.getElementById("setProvider").innerHTML = (s.providers || [])
    .map(p => `<option value="${esc(p.id)}">${esc(p.label)}</option>`).join("");
  document.getElementById("setProvider").value = s.deepseek.provider || "deepseek";
  document.getElementById("setBaseUrl").value = s.deepseek.base_url || "";
  document.getElementById("setModel").value = s.deepseek.model || "deepseek-chat";
  applyProvider(s.deepseek.provider || "deepseek", false);
  document.getElementById("setDeepseekKey").value = "";
  document.getElementById("setCheapKey").value = "";
  document.getElementById("setCheapKey").placeholder = s.cheap.has_key ? "已配置，留空则不修改" : "ms-...（可选）";
  document.getElementById("setName").value = s.persona.name || "";
  document.getElementById("setGender").value = s.persona.gender || "";
  document.getElementById("setAge").value = s.persona.age || "";
  document.getElementById("setIdentity").value = s.persona.identity || "";
  document.getElementById("setInterests").value = (s.persona.interests || []).join("，");
  document.getElementById("setQuirks").value = (s.persona.quirks || []).join("，");
  document.getElementById("setSelfId").value = s.qq.self_id || "";
  document.getElementById("setAdmins").value = (s.qq.admins || []).join("，");
  document.getElementById("setInherit").checked = !!s.seed.enabled;
  document.getElementById("setInherit").parentElement.style.display = s.seed.count ? "flex" : "none";
  document.getElementById("setMemories").value = "";
  document.getElementById("setMemories").placeholder = s.memories
    ? `现在有 ${s.memories} 条记忆；这里填的是新增的，每行一条`
    : "每行一条，例如：主人叫小明，做游戏开发";
  document.getElementById("setReset").checked = false;
  document.getElementById("setBrief").value = "";
  document.getElementById("draftMsg").textContent = "";
  document.getElementById("testApiMsg").textContent = "";
  document.getElementById("setupResult").textContent = "";
  document.getElementById("setupMsg").textContent = s.config_exists
    ? "改完点“保存并生效”；Bot 在跑的话会自动重启。"
    : "第一次用：先挑个模板或写一句，再填 API Key，最后扫码登录。";
  renderPresets(s.presets);
  buildTraitInputs(s.persona.traits);
  refreshQq(s);
  refreshBot(s);
  wizGo("persona");
  setupModal.classList.add("open");
}

async function draftPersona() {
  const btn = document.getElementById("draftBtn");
  const msg = document.getElementById("draftMsg");
  const brief = document.getElementById("setBrief").value.trim();
  btn.disabled = true;
  msg.textContent = "正在写…";
  try {
    const res = await fetch("/api/persona_draft", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        brief,
        key: document.getElementById("setDeepseekKey").value.trim(),
        model: document.getElementById("setModel").value.trim(),
        base_url: document.getElementById("setBaseUrl").value.trim(),
        api_style: currentProvider().api_style || "openai",
        provider: document.getElementById("setProvider").value,
      }),
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "没写成");
    fillPersona(data.persona, data.memories);
    msg.textContent = "写好了，可以接着改。";
  } catch (e) {
    msg.textContent = e.message;
  } finally {
    btn.disabled = false;
  }
}

async function testApi() {
  const btn = document.getElementById("testApiBtn");
  const msg = document.getElementById("testApiMsg");
  btn.disabled = true;
  msg.textContent = "正在连…";
  try {
    const res = await fetch("/api/test_api", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        key: document.getElementById("setDeepseekKey").value.trim(),
        model: document.getElementById("setModel").value.trim(),
        base_url: document.getElementById("setBaseUrl").value.trim(),
        api_style: currentProvider().api_style || "openai",
        provider: document.getElementById("setProvider").value,
      }),
    });
    const data = await res.json();
    msg.textContent = data.ok ? "连上了，模型回了：" + data.reply : "失败：" + (data.error || "");
  } catch (e) {
    msg.textContent = "失败：" + e.message;
  } finally {
    btn.disabled = false;
  }
}

async function listModels() {
  const btn = document.getElementById("listModelsBtn");
  const msg = document.getElementById("testApiMsg");
  btn.disabled = true;
  msg.textContent = "正在拉模型列表…";
  try {
    const res = await fetch("/api/list_models", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        key: document.getElementById("setDeepseekKey").value.trim(),
        base_url: document.getElementById("setBaseUrl").value.trim(),
        api_style: currentProvider().api_style || "openai",
        provider: document.getElementById("setProvider").value,
      }),
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "拉不到");
    fillModelOptions(data.models);
    if (!document.getElementById("setModel").value.trim() && data.models.length) {
      document.getElementById("setModel").value = data.models[0];
    }
    msg.textContent = `拿到 ${data.models.length} 个模型，下拉框里可以直接选`;
  } catch (e) {
    msg.textContent = "失败：" + e.message;
  } finally {
    btn.disabled = false;
  }
}


function setupPayload() {
  const traits = {};
  Object.keys(SETUP_TRAITS).forEach(key => {
    const el = document.getElementById("trait_" + key);
    if (el) traits[key] = Number(el.value || 0.5);
  });
  const provider = currentProvider();
  return {
    provider: document.getElementById("setProvider").value,
    api_style: provider.api_style || "openai",
    base_url: document.getElementById("setBaseUrl").value.trim(),
    deepseek_key: document.getElementById("setDeepseekKey").value.trim(),
    cheap_key: document.getElementById("setCheapKey").value.trim(),
    model: document.getElementById("setModel").value.trim(),
    self_id: document.getElementById("setSelfId").value.trim(),
    admins: document.getElementById("setAdmins").value.trim(),
    persona: {
      name: document.getElementById("setName").value.trim(),
      gender: document.getElementById("setGender").value.trim(),
      age: document.getElementById("setAge").value.trim(),
      identity: document.getElementById("setIdentity").value.trim(),
      interests: document.getElementById("setInterests").value.trim(),
      quirks: document.getElementById("setQuirks").value.trim(),
      traits,
    },
    memories: document.getElementById("setMemories").value,
    inherit_style: document.getElementById("setInherit").checked,
    reset_persona: document.getElementById("setReset").checked,
  };
}

async function saveSetup() {
  const btn = document.getElementById("setupSave");
  const name = document.getElementById("setName").value.trim();
  if (!name) {
    document.getElementById("setupResult").textContent = "先给机器人起个名字";
    wizGo("persona");
    return;
  }
  const provider = currentProvider();
  if (!document.getElementById("setModel").value.trim()) {
    document.getElementById("setupResult").textContent = "先选一个模型，或者点「拉取可用模型」";
    wizGo("api");
    return;
  }
  if (provider.id === "custom" && !document.getElementById("setBaseUrl").value.trim()) {
    document.getElementById("setupResult").textContent = "自定义厂商要填接口地址（base_url）";
    wizGo("api");
    return;
  }
  btn.disabled = true;
  document.getElementById("setupResult").textContent = "保存中…";
  try {
    const res = await fetch("/api/setup", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(setupPayload()),
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "保存失败");
    let msg = "已保存";
    if (data.memories_added) msg += `，新增 ${data.memories_added} 条记忆`;
    if (data.restarted) msg += "，Bot 正在重启";
    document.getElementById("setupResult").textContent = msg;
    setTimeout(tick, 1500);
  } catch (e) {
    document.getElementById("setupResult").textContent = "保存失败：" + e.message;
  } finally {
    btn.disabled = false;
  }
}

function refreshBot(state) {
  const box = document.getElementById("botStatus");
  if (!state) {
    fetch("/api/setup", {cache: "no-store"}).then(r => r.json()).then(refreshBot).catch(() => {});
    return;
  }
  box.textContent = state.bot_running ? "Bot 正在运行" : "Bot 没在运行";
}

async function botAction(action) {
  document.getElementById("botStatus").textContent = "处理中…";
  try {
    const res = await fetch("/api/bot", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action}),
    });
    const data = await res.json();
    const box = document.getElementById("botStatus");
    if (data.error) box.textContent = data.error;
    else if (data.message) box.textContent = data.message;
  } catch (e) {
    document.getElementById("botStatus").textContent = "操作失败：" + e.message;
  }
  setTimeout(() => refreshBot(), 2500);
  setTimeout(() => refreshBot(), 6000);
}

const FEATURES = [
  ["body", "身体感受（饿/渴/累/疼/睡/钱）"],
  ["world", "世界观与同学（学校/课程/邻居）"],
  ["life", "自己的生活日程"],
  ["video", "看视频"],
  ["game", "玩 2048"],
  ["learning", "学习（记忆整理与说话习惯）"],
];

function refreshFeatures() {
  const box = document.getElementById("featureBox");
  if (!box) return;
  fetch("/api/features", {cache: "no-store"}).then(r => r.json()).then(d => {
    box.innerHTML = FEATURES.map(([key, label]) =>
      `<label class="inline"><input type="checkbox" data-feature="${key}" ${d[key] ? "checked" : ""}> ${esc(label)}</label>`
    ).join("");
  }).catch(() => {});
}

async function saveFeatures() {
  const box = document.getElementById("setupResult");
  const payload = {};
  document.querySelectorAll("#featureBox input[data-feature]").forEach(el => {
    payload[el.dataset.feature] = el.checked;
  });
  try {
    const res = await fetch("/api/features", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    box.textContent = data.ok ? "功能开关已保存，Bot 会自动重启" : (data.error || "保存失败");
  } catch (e) {
    box.textContent = "保存失败：" + e.message;
  }
  setTimeout(refreshFeatures, 1500);
}

function refreshBudget() {
  fetch("/api/budget", {cache: "no-store"}).then(r => r.json()).then(d => {
    const box = document.getElementById("budgetStatus");
    if (!box) return;
    box.textContent = `今天已用 ${Number(d.spent || 0).toLocaleString()} / ${Number(d.budget || 0).toLocaleString()}`;
    const input = document.getElementById("budgetInput");
    if (input && !input.value) input.value = d.budget || "";
  }).catch(() => {});
}

async function saveBudget(reset) {
  const box = document.getElementById("setupResult");
  const payload = {};
  if (reset) {
    payload.reset = true;
  } else {
    const value = Number(document.getElementById("budgetInput").value || 0);
    if (!value || value < 1000) { box.textContent = "预算至少 1000"; return; }
    payload.budget = value;
  }
  try {
    const res = await fetch("/api/budget", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    box.textContent = data.ok ? (reset ? "今天的用量已清零" : "预算已保存") : (data.error || "保存失败");
  } catch (e) {
    box.textContent = "保存失败：" + e.message;
  }
  setTimeout(refreshBudget, 800);
}

function refreshBili() {
  const box = document.getElementById("biliStatus");
  if (!box) return;
  fetch("/api/bili", {cache: "no-store"}).then(r => r.json()).then(d => {
    const state = d.state || "";
    if (d.logged_in && state !== "starting" && state !== "waiting") {
      box.textContent = "已登录" + (d.login_at ? "（" + d.login_at + "）" : "");
      return;
    }
    if (state === "starting") { box.textContent = d.text || "正在打开浏览器…"; return; }
    if (state === "waiting") { box.textContent = d.text || "等你扫码…"; return; }
    if (state === "fail") { box.textContent = d.text || "上次没登上，再试一次"; return; }
    box.textContent = "还没登录";
  }).catch(() => { box.textContent = "读不到登录状态"; });
}

async function biliLogin() {
  const box = document.getElementById("biliStatus");
  box.textContent = "正在打开浏览器…";
  try {
    const res = await fetch("/api/bili", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action: "login"}),
    });
    const data = await res.json();
    box.textContent = data.message || data.error || "已开始";
  } catch (e) {
    box.textContent = "启动失败：" + e.message;
  }
  for (const wait of [3000, 6000, 9000, 12000]) {
    setTimeout(refreshBili, wait);
  }
}

function refreshQq(state) {
  const box = document.getElementById("qqStatus");
  const qr = document.getElementById("qqQr");
  if (!state) {
    fetch("/api/setup", {cache: "no-store"}).then(r => r.json()).then(refreshQq).catch(() => {});
    return;
  }
  const n = state.napcat || {};
  const kick = n.last_kick || {};
  const kickBox = document.getElementById("qqKick");
  kickBox.textContent = kick.time
    ? `最近一次被踢下线：${kick.time} · ${kick.reason}`
    : "";
  if (n.onebot) {
    box.textContent = "QQ 已登录，OneBot 3001 正常";
    qr.classList.remove("show");
  } else if (n.webui) {
    box.textContent = n.login_needed ? "登录已失效，请扫码" : "NapCat 在等扫码";
    qr.src = "/qr.png?t=" + Date.now();
    qr.classList.add("show");
  } else {
    box.textContent = "NapCat 没在运行，点「启动 NapCat」";
    qr.classList.remove("show");
  }
}

async function qqAction(action) {
  const box = document.getElementById("setupResult");
  document.getElementById("qqStatus").textContent = "处理中…";
  try {
    const res = await fetch("/api/qq", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action}),
    });
    const data = await res.json();
    if (data.message) box.textContent = data.message;
    else if (data.error) box.textContent = data.error;
  } catch (e) {
    box.textContent = "启动失败：" + e.message;
  }
  setTimeout(() => refreshQq(), 3000);
  setTimeout(() => refreshQq(), 8000);
}

document.getElementById("firstrunBtn").addEventListener("click", openSetup);
const headerSetup = document.getElementById("setupBtn");
if (headerSetup) headerSetup.addEventListener("click", openSetup);
document.getElementById("sideSetup").addEventListener("click", openSetup);
document.getElementById("setupClose").addEventListener("click", () => setupModal.classList.remove("open"));
document.getElementById("setupSave").addEventListener("click", saveSetup);
document.getElementById("draftBtn").addEventListener("click", draftPersona);
document.getElementById("testApiBtn").addEventListener("click", testApi);
document.getElementById("listModelsBtn").addEventListener("click", listModels);
document.getElementById("setProvider").addEventListener("change", e => applyProvider(e.target.value, true));
document.getElementById("modelPick").addEventListener("change", e => {
  if (e.target.value) document.getElementById("setModel").value = e.target.value;
});
document.getElementById("setModel").addEventListener("input", () => {
  document.getElementById("modelPick").value = "";
});
document.getElementById("wizPrev").addEventListener("click", () => {
  const pages = ["persona", "api", "qq", "run"];
  const index = pages.indexOf(wizStep);
  wizGo(pages[Math.max(0, index - 1)]);
});
document.getElementById("wizNext").addEventListener("click", () => {
  const pages = ["persona", "api", "qq", "run"];
  const index = pages.indexOf(wizStep);
  wizGo(pages[Math.min(pages.length - 1, index + 1)]);
});
document.querySelectorAll("#wizSteps button").forEach(btn => {
  btn.addEventListener("click", () => wizGo(btn.dataset.step));
});
document.getElementById("qqGuide").addEventListener("click", () => {
  const hint = document.getElementById("qqHint");
  hint.textContent = "去 github.com/NapNeko/NapCatQQ/releases 下 Windows 一键包，解压到本目录的 NapCat 文件夹，再点「启动 NapCat」。";
  window.open("https://github.com/NapNeko/NapCatQQ/releases", "_blank");
});
document.getElementById("napcatInstall").addEventListener("click", async () => {
  const box = document.getElementById("setupResult");
  box.textContent = "准备安装…";
  try {
    const res = await fetch("/api/napcat/install", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: "{}",
    });
    const data = await res.json();
    box.textContent = data.message || data.error || "已开始安装";
  } catch (e) {
    box.textContent = "安装失败：" + e.message;
  }
  setTimeout(() => refreshQq(), 3000);
});
document.getElementById("offlineQr").addEventListener("click", async () => {
  await openSetup();
  wizGo("qq");
});
document.getElementById("offlineRestart").addEventListener("click", () => qqAction("restart"));
document.getElementById("qqStart").addEventListener("click", () => qqAction("start"));
document.getElementById("botStart").addEventListener("click", () => botAction("start"));
document.getElementById("botStop").addEventListener("click", () => botAction("stop"));
document.getElementById("biliLogin").addEventListener("click", biliLogin);
document.getElementById("featureSave").addEventListener("click", saveFeatures);
document.getElementById("budgetSave").addEventListener("click", () => saveBudget(false));
document.getElementById("budgetReset").addEventListener("click", () => saveBudget(true));
document.getElementById("makeShortcut").addEventListener("click", async () => {
  const box = document.getElementById("setupResult");
  box.textContent = "正在创建…";
  try {
    const res = await fetch("/api/shortcut", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: "{}",
    });
    const data = await res.json();
    box.textContent = data.ok ? "已创建：桌面和开机启动各一个 AI BOT" : "创建失败";
  } catch (e) {
    box.textContent = "创建失败：" + e.message;
  }
});
document.getElementById("qqRestart").addEventListener("click", () => qqAction("restart"));
setupModal.addEventListener("click", e => { if (e.target === setupModal) setupModal.classList.remove("open"); });

fetch("/api/setup", {cache: "no-store"}).then(r => r.json()).then(s => {
  if (!s.config_exists) {
    setTimeout(openSetup, 600);
  }
}).catch(() => {});

// 记忆体检
async function loadMemory(query) {
  const q = query !== undefined ? query : (document.getElementById("memSearch").value || "");
  const res = await fetch("/api/memory?q=" + encodeURIComponent(q), {cache:"no-store"});
  const data = await res.json();
  const stats = data.regions || {};
  document.getElementById("memStats").innerHTML = [
    ["总数", data.total || 0],
    ["向量", data.embedded || 0],
    ["语义", stats.semantic || 0],
    ["情景", stats.episodic || 0],
    ["关系", stats.relational || 0],
    ["自我", stats.self || 0],
  ].map(([k,v]) => `<div class="stat"><div class="k">${esc(k)}</div><div class="v">${esc(String(v))}</div></div>`).join("");

  const groups = data.groups || [];
  document.getElementById("memDupCount").textContent = `共 ${groups.length} 组`;
  document.getElementById("memGroups").innerHTML = groups.length
    ? groups.map(g => {
        const ids = g.map(x => x.id).join(",");
        return `<div class="mcard">
          <div class="txt">${g.slice(0,3).map(x => esc(x.text)).join("<br>")}</div>
          <div class="meta">${g.length} 条 · ${esc(g[0].region || "")}</div>
          <div class="foot">
            <button class="nbtn membtn" data-act="delete" data-ids="${ids}">删掉这些</button>
            <button class="nbtn membtn" data-act="merge" data-ids="${ids}">合并成一条</button>
          </div></div>`;
      }).join("")
    : empty("没有发现明显重复");

  const rows = data.results || [];
  document.getElementById("memResults").innerHTML = rows.length
    ? rows.map(x => `<div class="mcard">
        <div class="txt">${esc(x.text)}</div>
        <div class="foot">
          <div class="meta">${esc(x.region || "")} · ${esc(x.subject || "global")}</div>
          <button class="nbtn membtn" data-act="delete" data-ids="${x.id}">删掉</button>
        </div></div>`).join("")
    : empty(q ? "没搜到" : "输入关键词搜索");
}

document.addEventListener("click", async ev => {
  const btn = ev.target.closest(".membtn");
  if (!btn) return;
  const ids = (btn.dataset.ids || "").split(",").filter(Boolean);
  const act = btn.dataset.act;
  if (act === "delete" && !confirm("删掉这些记忆？")) return;
  btn.disabled = true;
  try {
    const res = await fetch("/api/memory/action", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action: act, ids}),
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "失败");
    await loadMemory();
  } catch (e) {
    alert("操作失败：" + e.message);
  } finally {
    btn.disabled = false;
  }
});

const memSearchBtn = document.getElementById("memSearchBtn");
if (memSearchBtn) memSearchBtn.addEventListener("click", () => loadMemory());
const memSearch = document.getElementById("memSearch");
if (memSearch) memSearch.addEventListener("keydown", e => {
  if (e.key === "Enter") loadMemory();
});

async function loadWorld() {
  try {
    const res = await fetch("/api/world", {cache: "no-store"});
    const w = await res.json();
    const place = document.getElementById("worldPlace");
    if (!place) return;
    const school = w.school || {};
    place.textContent = `${w.city || ""} · ${school.name || ""} ${school.class || ""}`;
    document.getElementById("worldMeta").textContent =
      `${w.weekday || ""} ${w.clock || ""}` + (w.subject ? ` · ${w.subject}` : "");
    document.getElementById("worldTimetable").innerHTML = (w.timetable || []).map(p =>
      `<div class="row-item"><b>${esc(p.start)}-${esc(p.end)}</b> ${esc(p.subject || p.name || "")}</div>`
    ).join("") || `<div class="empty">今天没有课表</div>`;
    const news = [];
    if (w.digest) news.push(`<div class="row-item">${esc(w.digest)}</div>`);
    Object.entries(w.npc || {}).forEach(([name, item]) => {
      if (item && item.doing) news.push(`<div class="row-item"><b>${esc(name)}</b> ${esc(item.doing)}${item.mood ? `（${esc(item.mood)}）` : ""}</div>`);
    });
    (w.notes || []).forEach(n => news.push(`<div class="row-item">${esc(n)}</div>`));
    (w.events || []).forEach(n => news.push(`<div class="row-item">${esc(n)}</div>`));
    document.getElementById("worldNews").innerHTML = news.join("") || `<div class="empty">最近没听到什么</div>`;
    document.getElementById("worldPeople").innerHTML = (w.people || []).map(p =>
      `<div class="row-item"><b>${esc(p.name)}</b> ${esc(p.role || "")}<div class="meta">${esc(p.how || "")}</div></div>`
    ).join("") || `<div class="empty">还没有设定人物</div>`;
    document.getElementById("worldPlaces").innerHTML = (w.places || []).map(p =>
      `<div class="row-item"><b>${esc(p.name)}</b><div class="meta">${esc(p.note || "")}</div></div>`
    ).join("") || `<div class="empty">还没有设定地点</div>`;
  } catch (e) {}
}

// 侧边栏分页
const navLinks = document.querySelectorAll(".side a[data-view]");
const views = document.querySelectorAll(".view");
function showView(name) {
  views.forEach(v => v.classList.toggle("active", v.dataset.view === name));
  navLinks.forEach(a => a.classList.toggle("active", a.dataset.view === name));
  try { localStorage.setItem("view", name); } catch (e) {}
  if (name === "memory") loadMemory("");
  if (name === "world") loadWorld();
}
navLinks.forEach(a => a.addEventListener("click", () => showView(a.dataset.view)));
showView(localStorage.getItem("view") || "overview");

// 独立窗口模式下收掉网页痕迹
window.addEventListener("pywebviewready", () => {
  document.body.classList.add("appmode");
});

// 主题
const themeBtn = document.getElementById("themeBtn");
function applyTheme(dark) {
  document.body.classList.toggle("dark", dark);
  themeBtn.textContent = dark ? "亮色" : "暗色";
  try { localStorage.setItem("theme", dark ? "dark" : "light"); } catch (e) {}
}
applyTheme(localStorage.getItem("theme") === "dark");
themeBtn.addEventListener("click", () =>
  applyTheme(!document.body.classList.contains("dark")));

tick(); setInterval(tick, 5000);
setInterval(() => {
  if (document.querySelector('.view[data-view="world"].active')) loadWorld();
}, 30000);
</script>
</body>
</html>
"""


def _memory_report(query: str = "") -> dict[str, Any]:
    from bot.config import load_config
    from bot.memory import MemoryStore

    cfg = load_config()
    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
    try:
        total = int(store.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
        region_rows = store.conn.execute(
            "SELECT region, COUNT(*) AS n FROM memories GROUP BY region"
        ).fetchall()
        regions = {str(row["region"] or ""): int(row["n"]) for row in region_rows}
        embedded = int(
            store.conn.execute("SELECT COUNT(*) FROM memory_emb").fetchone()[0]
        )
        groups = store.duplicate_groups(threshold=0.93, max_groups=12)
        results: list[dict[str, Any]] = []
        if query.strip():
            like = f"%{query.strip()}%"
            rows = store.conn.execute(
                "SELECT id, text, region, subject, kind, importance FROM memories"
                " WHERE text LIKE ? ORDER BY id DESC LIMIT 24",
                (like,),
            ).fetchall()
            results = [dict(row) for row in rows]
        return {
            "total": total,
            "regions": regions,
            "embedded": embedded,
            "groups": groups,
            "results": results,
        }
    finally:
        store.close()


def _memory_action(payload: dict[str, Any]) -> dict[str, Any]:
    import asyncio

    from bot.config import load_config
    from bot.llm import DeepSeekClient
    from bot.memory import MemoryStore

    action = str(payload.get("action") or "")
    ids = [int(item) for item in (payload.get("ids") or []) if str(item).isdigit()]
    if not ids:
        return {"ok": False, "error": "没有选中记忆"}
    cfg = load_config()
    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
    try:
        if action == "delete":
            removed = store.delete_memories(ids)
            return {"ok": True, "removed": removed}
        if action != "merge":
            return {"ok": False, "error": "未知操作"}
        placeholders = ",".join("?" for _ in ids)
        rows = store.conn.execute(
            f"SELECT id, text, kind, subject, scope, importance FROM memories"
            f" WHERE id IN ({placeholders})",
            ids,
        ).fetchall()
        if len(rows) < 2:
            return {"ok": False, "error": "至少选两条"}
        texts = [str(row["text"]) for row in rows[:6]]
        body = "\n".join(f"- {text}" for text in texts)
        merged = ""
        if cfg.deepseek.api_key:
            client = DeepSeekClient(cfg.deepseek)

            async def run() -> str:
                try:
                    data = await client.chat_json(
                        [
                            {"role": "system", "content": "你只输出一个 JSON 对象。"},
                            {
                                "role": "user",
                                "content": (
                                    "下面几条是重复记忆，合成一条，保留人名、数字、时间，"
                                    "不超过 80 字，不要加原文没有的内容。\n"
                                    '只输出 JSON：{"merged": "..."}\n' + body
                                ),
                            },
                        ],
                        temperature=0.2,
                        max_tokens=200,
                    )
                    return str(data.get("merged") or "").strip()
                finally:
                    await client.close()

            try:
                merged = asyncio.run(run())
            except Exception:
                merged = ""
        if not merged:
            merged = max(texts, key=len)[:120]
        first = dict(rows[0])
        store.merge_memories(
            ids,
            merged,
            kind=str(first.get("kind") or "fact"),
            subject=first.get("subject"),
            scope=first.get("scope"),
            importance=max(float(row["importance"] or 0.5) for row in rows),
        )
        return {"ok": True, "merged": merged}
    finally:
        store.close()


class LocalServer(ThreadingHTTPServer):
    # Windows 默认 SO_REUSEADDR 会让两个进程都绑上同一个端口，这里禁掉
    allow_reuse_address = False


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/":
            body = HTML_PAGE.encode("utf-8")
            self._send(200, "text/html; charset=utf-8", body)
        elif path == "/api/state":
            try:
                payload = json.dumps(
                    build_state(), ensure_ascii=False
                ).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", payload)
            except Exception as exc:
                payload = json.dumps(
                    {"error": str(exc)}, ensure_ascii=False
                ).encode("utf-8")
                self._send(500, "application/json; charset=utf-8", payload)
        elif path == "/api/memory":
            try:
                query = ""
                if "?" in self.path:
                    from urllib.parse import parse_qs, urlparse

                    query = (
                        parse_qs(urlparse(self.path).query).get("q") or [""]
                    )[0]
                payload = json.dumps(
                    _memory_report(query), ensure_ascii=False
                ).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", payload)
            except Exception as exc:
                payload = json.dumps(
                    {"error": str(exc)}, ensure_ascii=False
                ).encode("utf-8")
                self._send(500, "application/json; charset=utf-8", payload)
        elif path == "/api/world":
            try:
                payload = json.dumps(build_world(), ensure_ascii=False).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", payload)
            except Exception as exc:
                payload = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self._send(500, "application/json; charset=utf-8", payload)
        elif path == "/api/budget":
            try:
                from bot.config import load_config
                from bot.memory import MemoryStore

                cfg = load_config()
                store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
                try:
                    spent = int(
                        store.get_kv(
                            "life_tokens:" + time.strftime("%Y-%m-%d"), "0"
                        )
                        or 0
                    )
                finally:
                    store.close()
                payload = json.dumps(
                    {"spent": spent, "budget": cfg.life.daily_token_budget},
                    ensure_ascii=False,
                ).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", payload)
            except Exception as exc:
                payload = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self._send(500, "application/json; charset=utf-8", payload)
        elif path == "/api/features":
            try:
                from bot.config import load_config

                cfg = load_config()
                payload = json.dumps(
                    {
                        "body": cfg.body.enabled,
                        "world": cfg.world.enabled,
                        "life": cfg.life.enabled,
                        "video": cfg.video.enabled,
                        "game": cfg.game.enabled,
                        "learning": cfg.learning.enabled,
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", payload)
            except Exception as exc:
                payload = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self._send(500, "application/json; charset=utf-8", payload)
        elif path == "/api/bili":
            try:
                from bot.bili import marker_path, read_state
                from bot.config import load_config

                cfg = load_config()
                marker = marker_path(cfg)
                state = read_state(cfg)
                payload = json.dumps(
                    {
                        "logged_in": marker.exists(),
                        "login_at": (
                            marker.read_text(encoding="utf-8").strip()
                            if marker.exists()
                            else ""
                        ),
                        "state": str(state.get("state") or ""),
                        "text": str(state.get("text") or ""),
                        "at": str(state.get("at") or ""),
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", payload)
            except Exception as exc:
                payload = json.dumps(
                    {"error": str(exc)}, ensure_ascii=False
                ).encode("utf-8")
                self._send(500, "application/json; charset=utf-8", payload)
        elif path == "/api/setup":
            try:
                from bot.setup import setup_state

                payload = json.dumps(
                    setup_state(ROOT), ensure_ascii=False
                ).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", payload)
            except Exception as exc:
                payload = json.dumps(
                    {"error": str(exc)}, ensure_ascii=False
                ).encode("utf-8")
                self._send(500, "application/json; charset=utf-8", payload)
        elif path == "/qr.png":
            try:
                from bot.setup import qr_path

                qr = qr_path(ROOT)
                if qr is None:
                    self._send(404, "text/plain; charset=utf-8", b"no qr")
                    return
                self._send(200, "image/png", qr.read_bytes())
            except Exception:
                self._send(404, "text/plain; charset=utf-8", b"no qr")
        elif path == "/visual.jpg":
            try:
                chosen = _pick_visual()
                if not chosen:
                    self._send(404, "text/plain; charset=utf-8", b"no visual")
                    return
                try:
                    body = Path(str(chosen["file"])).read_bytes()
                except OSError:
                    self._send(404, "text/plain; charset=utf-8", b"gone")
                    return
                self._send(200, "image/jpeg", body)
            except Exception:
                self._send(404, "text/plain; charset=utf-8", b"gone")
        else:
            self._send(404, "text/plain; charset=utf-8", b"not found")

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in (
            "/api/style/delete",
            "/api/feedback",
            "/api/feedback/delete",
            "/api/setup",
            "/api/qq",
            "/api/bot",
            "/api/shortcut",
            "/api/memory/action",
            "/api/test_api",
            "/api/persona_draft",
            "/api/list_models",
            "/api/napcat/install",
            "/api/bili",
            "/api/features",
            "/api/budget",
        ):
            self._send(404, "text/plain; charset=utf-8", b"not found")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > 65536:
            self._send(400, "application/json; charset=utf-8", b'{"ok":false}')
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send(400, "application/json; charset=utf-8", b'{"ok":false}')
            return

        if path == "/api/setup":
            try:
                from bot.setup import apply_setup

                result = apply_setup(ROOT, payload)
                body = json.dumps(result, ensure_ascii=False).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", body)
            except Exception as exc:
                body = json.dumps(
                    {"ok": False, "error": str(exc)}, ensure_ascii=False
                ).encode("utf-8")
                self._send(400, "application/json; charset=utf-8", body)
            return

        if path == "/api/test_api":
            from bot.setup import test_api

            result = test_api(
                ROOT,
                str(payload.get("key") or ""),
                str(payload.get("model") or ""),
                str(payload.get("base_url") or ""),
                str(payload.get("api_style") or ""),
                str(payload.get("provider") or ""),
            )
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
            return

        if path == "/api/persona_draft":
            from bot.setup import draft_persona

            result = draft_persona(
                ROOT,
                str(payload.get("brief") or ""),
                str(payload.get("key") or ""),
                str(payload.get("model") or ""),
                str(payload.get("base_url") or ""),
                str(payload.get("api_style") or ""),
                str(payload.get("provider") or ""),
            )
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
            return

        if path == "/api/list_models":
            from bot.setup import list_models

            result = list_models(
                ROOT,
                str(payload.get("key") or ""),
                str(payload.get("base_url") or ""),
                str(payload.get("api_style") or ""),
                str(payload.get("provider") or ""),
            )
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
            return

        if path == "/api/napcat/install":
            from bot.setup import install_napcat

            result = install_napcat(ROOT)
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
            return

        if path == "/api/qq":
            from bot.setup import qq_action

            result = qq_action(ROOT, str(payload.get("action") or ""))
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
            return

        if path == "/api/memory/action":
            try:
                result = _memory_action(payload)
                body = json.dumps(result, ensure_ascii=False).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", body)
            except Exception as exc:
                body = json.dumps(
                    {"ok": False, "error": str(exc)}, ensure_ascii=False
                ).encode("utf-8")
                self._send(400, "application/json; charset=utf-8", body)
            return

        if path == "/api/shortcut":
            from bot.setup import create_shortcuts

            result = create_shortcuts(ROOT)
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
            return

        if path == "/api/bot":
            from bot.setup import bot_action

            result = bot_action(ROOT, str(payload.get("action") or ""))
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
            return

        if path == "/api/budget":
            result = _save_budget(payload)
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
            return

        if path == "/api/features":
            try:
                result = _save_features(payload)
                body = json.dumps(result, ensure_ascii=False).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", body)
            except Exception as exc:
                body = json.dumps(
                    {"ok": False, "error": str(exc)}, ensure_ascii=False
                ).encode("utf-8")
                self._send(500, "application/json; charset=utf-8", body)
            return

        if path == "/api/bili":
            import subprocess

            try:
                subprocess.Popen(
                    [sys.executable, str(ROOT / "botctl.py"), "bili", "login"],
                    cwd=str(ROOT),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                result: dict[str, Any] = {
                    "ok": True,
                    "message": "正在打开浏览器，扫码后自动保存",
                }
            except Exception as exc:
                result = {"ok": False, "error": str(exc)}
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
            return

        if path == "/api/feedback":
            ok = _save_feedback(payload)
            body = json.dumps({"ok": ok}, ensure_ascii=False).encode("utf-8")
            self._send(200 if ok else 400, "application/json; charset=utf-8", body)
            return

        if path == "/api/feedback/delete":
            ok = _delete_feedback(payload)
            body = json.dumps({"ok": ok}, ensure_ascii=False).encode("utf-8")
            self._send(200 if ok else 400, "application/json; charset=utf-8", body)
            return

        text = str(payload.get("text") or "").strip()
        if not text or len(text) > 300:
            self._send(400, "application/json; charset=utf-8", b'{"ok":false}')
            return
        try:
            queued, applied = _delete_style_note(text)
        except Exception as exc:
            body = json.dumps(
                {"ok": False, "error": str(exc)}, ensure_ascii=False
            ).encode("utf-8")
            self._send(500, "application/json; charset=utf-8", body)
            return
        body = json.dumps(
            {"ok": queued or applied, "queued": queued, "applied": applied},
            ensure_ascii=False,
        ).encode("utf-8")
        self._send(200, "application/json; charset=utf-8", body)

    def _send(self, code: int, ctype: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


def _set_window_icon(title: str, icon: Path) -> None:
    """等窗口出来后，把标题栏、任务栏、窗口类图标都换成她。"""
    if not icon.exists():
        return
    try:
        import ctypes
        import time

        user32 = ctypes.windll.user32
        hwnd = 0
        for _ in range(40):
            hwnd = user32.FindWindowW(None, title)
            if hwnd:
                break
            time.sleep(0.25)
        if not hwnd:
            return
        hicon = user32.LoadImageW(
            None, str(icon), 1, 0, 0, 0x10 | 0x40 | 0x8000
        )
        if not hicon:
            return
        user32.SendMessageW(hwnd, 0x80, 0, hicon)
        user32.SendMessageW(hwnd, 0x80, 1, hicon)
        try:
            user32.SetClassLongPtrW.restype = ctypes.c_void_p
            user32.SetClassLongPtrW.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p
            ]
            user32.SetClassLongPtrW(hwnd, -14, hicon)
            user32.SetClassLongPtrW(hwnd, -34, hicon)
        except Exception:
            pass
    except Exception:
        return


def main(argv: list[str] | None = None) -> int:
    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description="AI BOT 本地看板")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--open", action="store_true", help="启动后打开浏览器")
    parser.add_argument("--window", action="store_true", help="用独立程序窗口打开（需要 pywebview）")
    args = parser.parse_args(argv)

    url = f"http://127.0.0.1:{args.port}/"
    server = None
    try:
        server = LocalServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        if not args.window:
            print(f"端口 {args.port} 起不来：{exc}")
            return 1
        print("看板已经在运行，直接连过去。")

    if server is not None:
        print(f"看板：{url}")
        print("只监听本机；关掉这个窗口就停。")

    if args.window:
        try:
            import webview
        except ImportError:
            print("没装 pywebview：pip install pywebview")
            if server is not None:
                server.server_close()
            return 1
        if server is not None:
            threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "AIBot.Desktop"
            )
        except Exception:
            pass
        try:
            from bot.setup import ensure_app_shortcut

            ensure_app_shortcut(ROOT)
        except Exception:
            pass
        try:
            import ctypes

            screen_w = ctypes.windll.user32.GetSystemMetrics(0)
            screen_h = ctypes.windll.user32.GetSystemMetrics(1)
        except Exception:
            screen_w, screen_h = 1920, 1080
        win_w = min(1600, max(1000, screen_w - 120))
        win_h = min(1000, max(680, screen_h - 120))
        window = webview.create_window(
            "AI BOT", url, width=win_w, height=win_h,
            min_size=(900, 600), background_color="#F6F7F8",
        )
        from bot.icon import icon_path

        icon = icon_path(ROOT)
        force_close = {"value": False}

        def _on_closing() -> bool:
            if force_close["value"]:
                return True
            window.hide()
            return False

        window.events.closing += _on_closing

        def _tray(window: Any, icon: Path | None) -> None:
            if icon is None:
                return
            try:
                import subprocess
                import sys

                import pystray
                from PIL import Image
            except Exception:
                return
            image = Image.open(icon)

            def open_panel() -> None:
                window.show()

            def bot_action(action: str) -> None:
                subprocess.Popen(
                    [sys.executable, str(ROOT / "botctl.py"), action],
                    cwd=str(ROOT),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )

            def quit_app() -> None:
                force_close["value"] = True
                try:
                    tray_icon.stop()
                except Exception:
                    pass
                window.destroy()

            menu = pystray.Menu(
                pystray.MenuItem(
                    "打开界面",
                    lambda: open_panel(),
                    default=True,
                ),
                pystray.MenuItem("重启 Bot", lambda: bot_action("restart")),
                pystray.MenuItem("停止 Bot", lambda: bot_action("stop")),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("退出", lambda: quit_app()),
            )
            tray_icon = pystray.Icon("AI BOT", image, "AI BOT", menu)
            tray_icon.run_detached()

        def _after_start(window: Any, icon: Path | None) -> None:
            if icon is not None:
                _set_window_icon("AI BOT", icon)
            _tray(window, icon)

        if icon is not None:
            webview.start(
                func=_after_start,
                args=(window, icon),
                icon=str(icon),
            )
        else:
            webview.start()
        if server is not None:
            server.shutdown()
            server.server_close()
        return 0

    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
