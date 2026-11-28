from __future__ import annotations

import json
import logging
import re
import math
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

from .util import clamp, decay, jaccard, keywords_of, tokenize

log = logging.getLogger("memory")

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    speaker_id TEXT NOT NULL,
    speaker_name TEXT,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_scope_ts ON messages(scope, ts);

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT,
    subject TEXT,
    region TEXT NOT NULL DEFAULT 'semantic',
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5,
    keywords TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    last_accessed REAL,
    hits INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT '',
    visibility TEXT NOT NULL DEFAULT 'global',
    origin_scope TEXT
);
CREATE INDEX IF NOT EXISTS idx_memories_subject ON memories(subject, created_at);
CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope, created_at);
CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind);

CREATE TABLE IF NOT EXISTS memory_emb (
    memory_id INTEGER PRIMARY KEY,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS profile_emb (
    subject TEXT PRIMARY KEY,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    nickname TEXT,
    affinity REAL NOT NULL DEFAULT 0.0,
    impression TEXT NOT NULL DEFAULT '',
    first_seen REAL,
    last_seen REAL,
    msg_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    message_id INTEGER,
    text TEXT NOT NULL,
    label INTEGER NOT NULL,
    note TEXT,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_ts ON feedback(ts);

CREATE TABLE IF NOT EXISTS style_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    text TEXT NOT NULL,
    notes TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_style_usage_ts ON style_usage(ts);

CREATE TABLE IF NOT EXISTS style_outcome_applied (
    feedback_id INTEGER PRIMARY KEY,
    ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    domain TEXT NOT NULL,
    candidate TEXT NOT NULL,
    baseline TEXT,
    metric TEXT NOT NULL,
    result REAL NOT NULL,
    baseline_result REAL,
    samples INTEGER NOT NULL DEFAULT 0,
    accepted INTEGER NOT NULL DEFAULT 0,
    note TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trials_domain ON trials(domain, id);

CREATE TABLE IF NOT EXISTS highlights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    detail TEXT NOT NULL,
    url TEXT,
    told_at REAL,
    used_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_highlights_ts ON highlights(ts);

CREATE TABLE IF NOT EXISTS commitments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    user_id TEXT,
    intent TEXT NOT NULL,
    target TEXT NOT NULL,
    instruction TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    evidence TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created REAL NOT NULL,
    due REAL NOT NULL,
    updated REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_commitments_status ON commitments(status, due);
CREATE INDEX IF NOT EXISTS idx_commitments_scope ON commitments(scope, created);

CREATE TABLE IF NOT EXISTS knowledge (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    source TEXT,
    summary TEXT,
    points TEXT,
    takeaway TEXT,
    created REAL NOT NULL,
    updated REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_knowledge_title ON knowledge(kind, title);

CREATE TABLE IF NOT EXISTS proactive_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    uid TEXT NOT NULL,
    scope TEXT NOT NULL,
    kind TEXT NOT NULL,
    policy TEXT,
    ts REAL NOT NULL,
    response_ts REAL,
    complaint INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_proactive_ts ON proactive_log(ts);
CREATE INDEX IF NOT EXISTS idx_proactive_uid ON proactive_log(uid, ts);

CREATE TABLE IF NOT EXISTS user_aliases (
    alias TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS drawings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    kind TEXT NOT NULL,
    prompt TEXT NOT NULL,
    file TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_drawings_scope ON drawings(scope, created_at);

CREATE TABLE IF NOT EXISTS profiles (
    subject TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    data TEXT NOT NULL DEFAULT '{}',
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_profiles_kind ON profiles(kind, updated_at);
"""


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


class MemoryStore:
    """SQLite 存储：聊天流水、长期记忆、用户关系、键值状态。"""

    def __init__(self, path: str | Path, half_life_hours: float = 240.0) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.half_life_seconds = max(half_life_hours, 1.0) * 3600.0
        self.conn = sqlite3.connect(str(self.path), timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self._migrate()
        self._emb_ids: Any = None
        self._emb_mat: Any = None
        self._emb_dirty = True

    def _migrate(self) -> None:
        cols = {
            str(row[1])
            for row in self.conn.execute("PRAGMA table_info(memories)").fetchall()
        }
        with self.conn:
            if "region" not in cols:
                self.conn.execute(
                    "ALTER TABLE memories ADD COLUMN region TEXT NOT NULL DEFAULT 'semantic'"
                )
                self.conn.execute(
                    "UPDATE memories SET region = CASE"
                    " WHEN kind = 'thought' THEN 'self'"
                    " WHEN kind = 'relation' THEN 'relational'"
                    " WHEN kind IN ('episode','note') THEN 'episodic'"
                    " ELSE 'semantic' END"
                )
            if "visibility" not in cols:
                self.conn.execute(
                    "ALTER TABLE memories ADD COLUMN visibility TEXT NOT NULL DEFAULT 'global'"
                )
            if "origin_scope" not in cols:
                self.conn.execute(
                    "ALTER TABLE memories ADD COLUMN origin_scope TEXT"
                )
            self.conn.execute(
                "UPDATE memories SET origin_scope = scope"
                " WHERE origin_scope IS NULL AND scope IS NOT NULL"
            )
            self.conn.execute(
                "UPDATE memories SET visibility = 'private'"
                " WHERE visibility = 'global' AND ("
                " scope LIKE 'private:%' OR ("
                "  scope IS NULL AND subject IS NOT NULL AND subject <> 'self'"
                "  AND subject GLOB '[0-9]*'))"
            )
            self.conn.execute(
                "UPDATE memories SET visibility = 'group'"
                " WHERE visibility = 'global' AND scope LIKE 'group:%'"
            )
            self.conn.execute(
                "UPDATE memories SET visibility = 'private'"
                " WHERE visibility = 'global' AND scope IS NULL"
                " AND subject = 'self' AND source = 'reflect'"
            )
            self.conn.execute(
                "UPDATE memories SET origin_scope = 'private:' || subject"
                " WHERE origin_scope IS NULL AND scope IS NULL"
                " AND subject IS NOT NULL AND subject <> 'self'"
                " AND subject GLOB '[0-9]*'"
            )
            self.conn.execute(
                "UPDATE memories SET visibility = 'private'"
                " WHERE visibility = 'global' AND kind = 'thought'"
            )
            self.conn.execute(
                "UPDATE memories SET visibility = 'private'"
                " WHERE visibility = 'global' AND source IN"
                " ('partner', 'partner_index', 'legacy', 'legacy_doc')"
            )

    @staticmethod
    def visibility_for(scope: str | None) -> str:
        if scope and scope.startswith("private:"):
            return "private"
        if scope and scope.startswith("group:"):
            return "group"
        return "global"

    # ---------------------------------------------------------------- messages

    def add_message(
        self,
        scope: str,
        speaker_id: str | int,
        speaker_name: str,
        role: str,
        content: str,
        ts: float | None = None,
    ) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO messages(scope, speaker_id, speaker_name, role, content, ts)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (scope, str(speaker_id), speaker_name, role, content, ts or time.time()),
            )
        return int(cur.lastrowid)

    def recent_messages(self, scope: str, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM (SELECT * FROM messages WHERE scope = ? ORDER BY id DESC LIMIT ?)"
            " ORDER BY id ASC",
            (scope, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def recent_bot_messages(self, limit: int = 80) -> list[dict[str, Any]]:
        """她自己在所有会话里说过的话，按时间正序；给自我审阅用。"""
        rows = self.conn.execute(
            "SELECT * FROM (SELECT * FROM messages WHERE role = 'bot'"
            " ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def recent_human_texts(self, limit: int = 200) -> list[str]:
        rows = self.conn.execute(
            "SELECT content FROM (SELECT content FROM messages WHERE role = 'user'"
            " ORDER BY id DESC LIMIT ?)",
            (limit,),
        ).fetchall()
        return [str(row["content"]) for row in rows if row["content"]]

    # ---------------------------------------------------------------- feedback

    def add_feedback(
        self,
        scope: str,
        text: str,
        label: int,
        message_id: int | None = None,
        note: str = "",
    ) -> int:
        text = (text or "").strip()
        if not text:
            return 0
        label = 1 if label >= 0 else -1
        duplicate = self.conn.execute(
            "SELECT id FROM feedback WHERE text = ? AND label = ?"
            " ORDER BY id DESC LIMIT 1",
            (text, label),
        ).fetchone()
        if duplicate:
            self.conn.execute(
                "UPDATE feedback SET ts = ?, note = ? WHERE id = ?",
                (time.time(), note[:200], int(duplicate["id"])),
            )
            self.conn.commit()
            return int(duplicate["id"])
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO feedback(scope, message_id, text, label, note, ts)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (scope, message_id, text, label, note[:200], time.time()),
            )
        return int(cur.lastrowid)

    def recent_feedback(self, label: int, limit: int = 5) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM (SELECT * FROM feedback WHERE label = ?"
            " ORDER BY id DESC LIMIT ?) ORDER BY id DESC",
            (1 if label >= 0 else -1, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------ style reward

    def add_style_usage(
        self, scope: str, text: str, notes: list[str]
    ) -> None:
        """记下这条回复用了哪几条说话习惯，等评价回来再结算。"""
        text = (text or "").strip()
        notes = [str(n).strip() for n in notes if str(n).strip()]
        if not text or not notes:
            return
        with self.conn:
            self.conn.execute(
                "INSERT INTO style_usage(scope, text, notes, ts) VALUES (?, ?, ?, ?)",
                (scope, text[:600], json.dumps(notes[:20], ensure_ascii=False), time.time()),
            )

    def recent_style_usage(
        self, hours: float = 72.0, limit: int = 300
    ) -> list[dict[str, Any]]:
        cutoff = time.time() - max(hours, 0.5) * 3600
        rows = self.conn.execute(
            "SELECT text, notes, ts FROM style_usage WHERE ts >= ?"
            " ORDER BY id DESC LIMIT ?",
            (cutoff, limit),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                notes = json.loads(row["notes"])
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(notes, list) and notes:
                out.append(
                    {
                        "text": str(row["text"] or ""),
                        "notes": [str(n) for n in notes],
                        "ts": float(row["ts"] or 0),
                    }
                )
        return out

    def unapplied_feedback(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT f.* FROM feedback f"
            " LEFT JOIN style_outcome_applied a ON a.feedback_id = f.id"
            " WHERE a.feedback_id IS NULL ORDER BY f.id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def mark_style_outcome(self, feedback_id: int) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO style_outcome_applied(feedback_id, ts)"
                " VALUES (?, ?)",
                (int(feedback_id), time.time()),
            )

    # ------------------------------------------------------------ trial ledger

    def add_trial(
        self,
        domain: str,
        candidate: dict[str, Any],
        baseline: dict[str, Any] | None,
        metric: str,
        result: float,
        baseline_result: float | None,
        samples: int,
        accepted: bool,
        note: str = "",
    ) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO trials(domain, candidate, baseline, metric, result,"
                " baseline_result, samples, accepted, note, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    domain,
                    json.dumps(candidate, ensure_ascii=False),
                    json.dumps(baseline, ensure_ascii=False) if baseline else None,
                    metric,
                    float(result),
                    float(baseline_result) if baseline_result is not None else None,
                    int(samples),
                    1 if accepted else 0,
                    note[:300],
                    time.time(),
                ),
            )
        return int(cur.lastrowid)

    def recent_trials(
        self, domain: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        if domain:
            rows = self.conn.execute(
                "SELECT * FROM trials WHERE domain = ? ORDER BY id DESC LIMIT ?",
                (domain, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM trials ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            for key in ("candidate", "baseline"):
                try:
                    item[key] = json.loads(item[key]) if item[key] else None
                except (TypeError, json.JSONDecodeError):
                    item[key] = None
            out.append(item)
        return out

    def trial_summary(self, domain: str) -> dict[str, Any]:
        row = self.conn.execute(
            "SELECT COUNT(*) AS total,"
            " SUM(CASE WHEN accepted = 1 THEN 1 ELSE 0 END) AS accepted,"
            " MAX(created_at) AS last_at"
            " FROM trials WHERE domain = ?",
            (domain,),
        ).fetchone()
        return {
            "total": int(row["total"] or 0) if row else 0,
            "accepted": int(row["accepted"] or 0) if row else 0,
            "last_at": float(row["last_at"] or 0) if row and row["last_at"] else 0.0,
        }

    # ------------------------------------------------------- proactive ledger

    def log_proactive(
        self,
        uid: str,
        scope: str,
        kind: str,
        policy: dict[str, Any] | None = None,
    ) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO proactive_log(uid, scope, kind, policy, ts)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    str(uid),
                    scope,
                    kind,
                    json.dumps(policy or {}, ensure_ascii=False),
                    time.time(),
                ),
            )
        return int(cur.lastrowid)

    def mark_proactive_response(self, uid: str, window_minutes: int = 45) -> int:
        """对方在窗口内回话，就算这条主动消息被接住了。"""
        now = time.time()
        cutoff = now - max(1, window_minutes) * 60
        rows = self.conn.execute(
            "SELECT id FROM proactive_log WHERE uid = ? AND response_ts IS NULL"
            " AND ts >= ? AND ts <= ? ORDER BY id DESC",
            (str(uid), cutoff, now),
        ).fetchall()
        if not rows:
            return 0
        with self.conn:
            self.conn.executemany(
                "UPDATE proactive_log SET response_ts = ? WHERE id = ?",
                [(now, int(row["id"])) for row in rows],
            )
        return len(rows)

    def mark_proactive_complaint(self, uid: str, window_minutes: int = 90) -> int:
        now = time.time()
        cutoff = now - max(1, window_minutes) * 60
        rows = self.conn.execute(
            "SELECT id FROM proactive_log WHERE uid = ? AND complaint = 0"
            " AND ts >= ? AND ts <= ? ORDER BY id DESC",
            (str(uid), cutoff, now),
        ).fetchall()
        if not rows:
            return 0
        with self.conn:
            self.conn.executemany(
                "UPDATE proactive_log SET complaint = 1 WHERE id = ?",
                [(int(row["id"]),) for row in rows],
            )
        return len(rows)

    def proactive_stats(
        self, since_ts: float, until_ts: float | None = None
    ) -> dict[str, Any]:
        until_ts = time.time() if until_ts is None else until_ts
        row = self.conn.execute(
            "SELECT COUNT(*) AS sent,"
            " SUM(CASE WHEN response_ts IS NOT NULL THEN 1 ELSE 0 END) AS replied,"
            " SUM(CASE WHEN complaint = 1 THEN 1 ELSE 0 END) AS complaints"
            " FROM proactive_log WHERE kind = 'initiative'"
            " AND ts >= ? AND ts <= ?",
            (since_ts, until_ts),
        ).fetchone()
        sent = int(row["sent"] or 0) if row else 0
        replied = int(row["replied"] or 0) if row else 0
        complaints = int(row["complaints"] or 0) if row else 0
        days = max((until_ts - since_ts) / 86400.0, 1.0 / 24.0)
        return {
            "sent": sent,
            "replied": replied,
            "complaints": complaints,
            "days": days,
            "reply_rate": replied / sent if sent else 0.0,
            "replied_per_day": replied / days,
            "sent_per_day": sent / days,
        }

    def recent_proactive_stats(self, days: int = 7) -> dict[str, Any]:
        until = time.time()
        return self.proactive_stats(until - days * 86400, until)

    def active_group_scopes(self, days: int = 14) -> list[str]:
        cutoff = time.time() - max(days, 1) * 86400
        rows = self.conn.execute(
            "SELECT scope, MAX(ts) AS last_ts FROM messages"
            " WHERE scope LIKE 'group:%' AND ts >= ?"
            " GROUP BY scope ORDER BY last_ts DESC",
            (cutoff,),
        ).fetchall()
        return [str(row["scope"]) for row in rows]

    def recent_scopes(self, minutes: int = 15, limit: int = 20) -> list[dict[str, Any]]:
        cutoff = time.time() - max(1, minutes) * 60
        rows = self.conn.execute(
            "SELECT scope, MAX(ts) AS last_ts FROM messages"
            " WHERE ts >= ? GROUP BY scope ORDER BY last_ts DESC LIMIT ?",
            (cutoff, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def scope_last_ts(self, scope: str) -> float:
        row = self.conn.execute(
            "SELECT MAX(ts) AS last_ts FROM messages WHERE scope = ?", (scope,)
        ).fetchone()
        return float(row["last_ts"] or 0.0) if row else 0.0

    def private_contact_count(self, exclude_user: str | int | None = None) -> int:
        exclude = f"private:{exclude_user}" if exclude_user is not None else ""
        row = self.conn.execute(
            "SELECT COUNT(DISTINCT scope) AS c FROM messages"
            " WHERE scope LIKE 'private:%' AND scope != ?",
            (exclude,),
        ).fetchone()
        return int(row["c"] or 0) if row else 0

    def mentioned_private_contacts(
        self, text: str, exclude_user: str | int | None = None, limit: int = 3
    ) -> list[dict[str, Any]]:
        """找出这条消息里提到、且确实私聊过的人；只返回存在性，不返回内容。"""
        text = (text or "").strip()
        if not text:
            return []
        exclude = str(exclude_user or "")
        rows = self.conn.execute(
            "SELECT u.user_id, u.nickname, GROUP_CONCAT(a.alias, '|') AS aliases"
            " FROM users u LEFT JOIN user_aliases a ON a.user_id = u.user_id"
            " WHERE u.user_id != ? GROUP BY u.user_id"
            " ORDER BY u.last_seen DESC LIMIT 80",
            (exclude,),
        ).fetchall()
        found: list[tuple[int, dict[str, Any]]] = []
        for row in rows:
            uid = str(row["user_id"])
            name = str(row["nickname"] or "").strip()
            aliases = {name}
            if len(name) >= 4:
                aliases.update({name[:2], name[:3], name[:4]})
            aliases.update(
                alias.strip()
                for alias in str(row["aliases"] or "").split("|")
                if alias.strip()
            )
            matched = next((alias for alias in aliases if alias and alias in text), "")
            if not matched:
                continue
            if self.scope_last_ts(f"private:{uid}") <= 0:
                continue
            found.append(
                (
                    len(matched),
                    {
                        "user_id": uid,
                        "nickname": name or uid,
                        "alias": matched,
                    },
                )
            )
        found.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in found[:limit]]

    def update_message_content(self, message_id: int, content: str) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE messages SET content = ? WHERE id = ?",
                (content[:4000], message_id),
            )

    def message_count(self, scope: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS c FROM messages WHERE scope = ?", (scope,)
        ).fetchone()
        return int(row["c"]) if row else 0

    # ---------------------------------------------------------------- memories

    @staticmethod
    def region_for(kind: str, source: str = "") -> str:
        """把记忆按“脑区”分：自我、语义、情景、关系。"""
        kind = (kind or "").strip()
        source = (source or "").strip()
        if kind == "thought":
            return "self"
        if kind == "relation":
            return "relational"
        if kind in ("episode", "note"):
            return "episodic"
        if source in ("browser", "vision", "visual", "speech", "game"):
            return "episodic"
        return "semantic"

    def add_memory(
        self,
        text: str,
        kind: str = "fact",
        subject: str | int | None = None,
        scope: str | None = None,
        importance: float = 0.5,
        source: str = "",
        visibility: str | None = None,
        origin_scope: str | None = None,
    ) -> int | None:
        text = (text or "").strip()
        if not text:
            return None
        text = text[:600]
        subject_s = str(subject) if subject is not None else None
        importance = clamp(importance, 0.05, 0.98)
        tokens = set(tokenize(text))
        keywords = keywords_of(text)
        now = time.time()
        visibility = visibility or self.visibility_for(scope)
        origin_scope = origin_scope or scope
        region = self.region_for(kind, source)

        duplicate = self._find_duplicate(text, kind, subject_s, scope, tokens)
        if duplicate is not None:
            with self.conn:
                self.conn.execute(
                    "UPDATE memories SET importance = ?, last_accessed = ?, hits = hits + 1"
                    " WHERE id = ?",
                    (clamp(max(duplicate["importance"], importance) + 0.05, 0.05, 0.98), now, duplicate["id"]),
                )
            return None

        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO memories(scope, subject, kind, region, text, importance,"
                " keywords, created_at, last_accessed, source, visibility, origin_scope)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    scope,
                    subject_s,
                    kind,
                    region,
                    text,
                    importance,
                    keywords,
                    now,
                    now,
                    source,
                    visibility,
                    origin_scope,
                ),
            )
        memory_id = int(cur.lastrowid)
        self._store_vector(memory_id, text)
        return memory_id

    def _find_duplicate(
        self,
        text: str,
        kind: str,
        subject: str | None,
        scope: str | None,
        tokens: set[str],
    ) -> sqlite3.Row | None:
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE kind = ? AND subject IS ? AND scope IS ?"
            " ORDER BY id DESC LIMIT 200",
            (kind, subject, scope),
        ).fetchall()
        for row in rows:
            if row["text"] == text:
                return row
            other = set((row["keywords"] or "").split())
            if len(tokens) >= 4 and jaccard(tokens, other) >= 0.75:
                return row
        return None

    # ---------- 向量（语义检索） ----------

    def _embedder(self):
        from .embedding import get_embedder

        return get_embedder(self.path.parent.parent)

    def _store_vector(self, memory_id: int, text: str) -> None:
        try:
            vecs = self._embedder().encode([text])
            if vecs is None:
                return
            vec = vecs[0]
            with self.conn:
                self.conn.execute(
                    "INSERT INTO memory_emb(memory_id, dim, vec, updated_at)"
                    " VALUES (?, ?, ?, ?)"
                    " ON CONFLICT(memory_id) DO UPDATE SET"
                    " dim = excluded.dim, vec = excluded.vec,"
                    " updated_at = excluded.updated_at",
                    (int(memory_id), int(vec.shape[0]), vec.tobytes(), time.time()),
                )
            self._emb_dirty = True
        except Exception:
            log.debug("写入记忆向量失败", exc_info=True)

    def backfill_embeddings(self, batch: int = 64, limit: int = 0) -> int:
        """给还没有向量的记忆补上，可以重复跑。"""
        embedder = self._embedder()
        if not embedder.available:
            return 0
        rows = self.conn.execute(
            "SELECT id, text FROM memories WHERE id NOT IN"
            " (SELECT memory_id FROM memory_emb) ORDER BY id DESC LIMIT ?",
            (limit or 100000,),
        ).fetchall()
        done = 0
        for start in range(0, len(rows), batch):
            chunk = rows[start : start + batch]
            vecs = embedder.encode([str(row["text"]) for row in chunk])
            if vecs is None:
                break
            with self.conn:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO memory_emb(memory_id, dim, vec, updated_at)"
                    " VALUES (?, ?, ?, ?)",
                    [
                        (int(row["id"]), int(vec.shape[0]), vec.tobytes(), time.time())
                        for row, vec in zip(chunk, vecs)
                    ],
                )
            done += len(chunk)
        if done:
            self._emb_dirty = True
            log.info("补完 %d 条记忆的向量", done)
        return done

    def embedding_stats(self) -> dict[str, int]:
        total = self.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        done = self.conn.execute("SELECT COUNT(*) FROM memory_emb").fetchone()[0]
        return {"memories": int(total), "embedded": int(done)}

    def _vector_index(self):
        if not self._emb_dirty and self._emb_mat is not None:
            count = self.conn.execute(
                "SELECT COUNT(*) FROM memory_emb"
            ).fetchone()[0]
            # 别的进程（比如 botctl）可能刚补过向量，数量对不上就重建
            if count == len(self._emb_ids):
                return self._emb_ids, self._emb_mat
        import numpy as np

        rows = self.conn.execute(
            "SELECT memory_id, vec FROM memory_emb"
        ).fetchall()
        ids = [int(row["memory_id"]) for row in rows]
        if rows:
            dim = len(rows[0]["vec"]) // 4
            mat = np.frombuffer(
                b"".join(bytes(row["vec"]) for row in rows), dtype=np.float32
            )
            mat = mat.reshape(len(rows), dim)
        else:
            mat = np.zeros((0, 512), dtype=np.float32)
        self._emb_ids = np.asarray(ids, dtype=np.int64)
        self._emb_mat = mat
        self._emb_dirty = False
        return self._emb_ids, self._emb_mat

    def _query_vector(self, query: str):
        vecs = self._embedder().encode([query])
        if vecs is None:
            return None
        return vecs[0]

    def duplicate_groups(
        self, threshold: float = 0.9, max_groups: int = 15
    ) -> list[list[dict[str, Any]]]:
        """同一主体、同一种类里，意思几乎一样的记忆归成一组。"""
        ids, mat = self._vector_index()
        if ids is None or not len(ids):
            return []
        import numpy as np

        pos = {int(mid): index for index, mid in enumerate(ids)}
        rows = self.conn.execute(
            "SELECT id, text, subject, kind, scope, region, importance,"
            " source, created_at FROM memories"
            " WHERE source NOT IN ('partner', 'partner_index', 'legacy', 'legacy_doc')"
        ).fetchall()
        buckets: dict[tuple, list[sqlite3.Row]] = {}
        for row in rows:
            if int(row["id"]) not in pos:
                continue
            key = (row["subject"], row["kind"])
            buckets.setdefault(key, []).append(row)

        groups: list[list[dict[str, Any]]] = []
        for members in buckets.values():
            if len(members) < 2:
                continue
            idx = [pos[int(row["id"])] for row in members]
            vectors = mat[idx]
            sims = vectors @ vectors.T
            parent = list(range(len(members)))

            def find(index: int) -> int:
                while parent[index] != index:
                    parent[index] = parent[parent[index]]
                    index = parent[index]
                return index

            for left in range(len(members)):
                for right in range(left + 1, len(members)):
                    if float(sims[left][right]) >= threshold:
                        a, b = find(left), find(right)
                        if a != b:
                            parent[b] = a
            clusters: dict[int, list[dict[str, Any]]] = {}
            for index, row in enumerate(members):
                clusters.setdefault(find(index), []).append(
                    {
                        "id": int(row["id"]),
                        "text": str(row["text"]),
                        "subject": row["subject"],
                        "kind": row["kind"],
                        "scope": row["scope"],
                        "region": row["region"],
                        "importance": float(row["importance"]),
                        "source": str(row["source"] or ""),
                    }
                )
            for group in clusters.values():
                if len(group) > 1:
                    groups.append(group)
        groups.sort(key=len, reverse=True)
        return groups[:max_groups]

    def delete_memories(self, ids: list[int]) -> int:
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self.conn:
            cur = self.conn.execute(
                f"DELETE FROM memories WHERE id IN ({placeholders})",
                [int(i) for i in ids],
            )
            self.conn.execute(
                f"DELETE FROM memory_emb WHERE memory_id IN ({placeholders})",
                [int(i) for i in ids],
            )
        self._emb_dirty = True
        return int(cur.rowcount or 0)

    def merge_memories(
        self,
        ids: list[int],
        text: str,
        kind: str,
        subject: str | None,
        scope: str | None,
        importance: float,
    ) -> int | None:
        """把几条重复记忆换成一条合并后的。"""
        if not ids or not text.strip():
            return None
        placeholders = ",".join("?" for _ in ids)
        with self.conn:
            self.conn.execute(
                f"DELETE FROM memories WHERE id IN ({placeholders})",
                [int(i) for i in ids],
            )
            self.conn.execute(
                f"DELETE FROM memory_emb WHERE memory_id IN ({placeholders})",
                [int(i) for i in ids],
            )
        self._emb_dirty = True
        return self.add_memory(
            text,
            kind=kind,
            subject=subject,
            scope=scope,
            importance=importance,
            source="merge",
        )

    def search_memories(
        self,
        query: str,
        scope: str,
        subjects: Iterable[str | int] = (),
        limit: int = 8,
        scan_limit: int = 1500,
        include_all_private: bool = False,
        owner_user_id: str | int | None = None,
        include_groups: bool = False,
    ) -> list[dict[str, Any]]:
        subject_list = [str(s) for s in subjects]
        q_tokens = set(tokenize(query))
        rows = self._memory_candidates(
            scope,
            subject_list,
            scan_limit,
            include_all_private=include_all_private,
            owner_user_id=owner_user_id,
            include_groups=include_groups,
        )
        if not rows:
            return []

        now = time.time()
        df: dict[str, int] = {}
        row_tokens: list[set[str]] = []
        for row in rows:
            tokens = set((row["keywords"] or "").split())
            row_tokens.append(tokens)
            for token in q_tokens & tokens:
                df[token] = df.get(token, 0) + 1
        idf = {
            token: math.log(1.0 + len(rows) / (1.0 + df.get(token, 0)))
            for token in q_tokens
        }
        denominator = sum(idf.values()) + 2.0

        query_vec = self._query_vector(query)
        vec_lookup: dict[int, float] = {}
        if query_vec is not None:
            ids, mat = self._vector_index()
            if len(ids):
                sims = mat @ query_vec
                for index, memory_id in enumerate(ids):
                    sim = float(sims[index])
                    if sim > 0.2:
                        vec_lookup[int(memory_id)] = sim

        scored: list[tuple[float, dict[str, Any]]] = []
        for row, mem_tokens in zip(rows, row_tokens):
            matched = q_tokens & mem_tokens
            text_score = (
                sum(idf[token] for token in matched) / denominator
                if matched
                else 0.0
            )
            # 关键词一个都对不上时，靠语义相近也能捞回来
            vec_score = max(0.0, vec_lookup.get(int(row["id"]), 0.0))
            if not matched and vec_score < 0.42:
                continue
            age = max(0.0, now - float(row["created_at"]))
            try:
                region = str(row["region"] or "")
                source = str(row["source"] or "")
            except (KeyError, IndexError):
                region, source = "", ""
            region = region or self.region_for(str(row["kind"]), source)
            # 情景区掉得快，语义/关系留得久，像人的记忆一样
            factor = {
                "semantic": 1.6,
                "relational": 1.3,
                "episodic": 0.7,
                "self": 1.0,
            }.get(region, 1.0)
            freshness = decay(age, self.half_life_seconds * factor)
            kind_bonus = 0.04 if row["kind"] in {"fact", "preference", "relation"} else 0.0
            subject_bonus = (
                0.05
                if row["subject"] in subject_list and row["subject"] != "self"
                else 0.0
            )
            score = (
                0.36 * text_score
                + 0.36 * vec_score
                + 0.18 * float(row["importance"])
                + 0.10 * freshness
                + kind_bonus
                + subject_bonus
            )
            scored.append((score, dict(row)))

        scored.sort(key=lambda item: item[0], reverse=True)
        limit = max(limit, 0)
        quotas = {
            "semantic": max(2, round(limit * 0.35)),
            "episodic": max(2, round(limit * 0.35)),
            "relational": max(1, round(limit * 0.2)),
            "self": max(1, round(limit * 0.1)),
            "note": 2,
        }
        counts: dict[str, int] = {}
        picked: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        for _, row in scored:
            region = str(row.get("region") or "") or self.region_for(
                str(row["kind"]), str(row.get("source") or "")
            )
            if row["kind"] == "note":
                region = "note"
            cap = quotas.get(region, limit)
            if counts.get(region, 0) >= cap:
                skipped.append(row)
                continue
            counts[region] = counts.get(region, 0) + 1
            picked.append(row)
            if len(picked) >= limit:
                break
        for row in skipped:
            if len(picked) >= limit:
                break
            picked.append(row)
        if picked:
            now = time.time()
            with self.conn:
                self.conn.executemany(
                    "UPDATE memories SET hits = hits + 1, last_accessed = ? WHERE id = ?",
                    [(now, row["id"]) for row in picked],
                )
        return picked

    def _memory_candidates(
        self,
        scope: str,
        subjects: list[str],
        limit: int,
        include_all_private: bool = False,
        owner_user_id: str | int | None = None,
        include_groups: bool = False,
    ) -> list[sqlite3.Row]:
        condition = "(scope IS NULL OR scope = ?"
        params: list[Any] = [scope]
        if subjects:
            placeholders = ",".join("?" for _ in subjects)
            condition += f" OR subject IN ({placeholders})"
            params.extend(subjects)
        condition += ")"
        if include_all_private:
            if (
                owner_user_id is not None
                and scope != f"private:{owner_user_id}"
            ):
                condition = (
                    f"({condition} OR"
                    " (visibility = 'private' AND origin_scope != ?))"
                )
                params.append(f"private:{owner_user_id}")
            else:
                condition = f"({condition} OR visibility = 'private')"
        if include_groups:
            condition = f"({condition} OR visibility = 'group')"
        else:
            condition += " AND source != 'thought'"
            if owner_user_id is not None:
                condition += (
                    " AND NOT (visibility = 'private' AND origin_scope = ?)"
                )
                params.append(f"private:{owner_user_id}")
        sql = f"SELECT * FROM memories WHERE {condition}"
        sql += (
            " AND source NOT IN"
            " ('partner', 'partner_index', 'legacy', 'legacy_doc')"
            " AND source != 'thought'"
        )
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        return self.conn.execute(sql, params).fetchall()

    def recent_memories(
        self,
        scope: str | None = None,
        subject: str | None = None,
        limit: int = 12,
        visibility: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if scope is not None:
            clauses.append("(scope = ? OR scope IS NULL)")
            params.append(scope)
            if scope.startswith("group:"):
                clauses.append(
                    "(visibility = 'global'"
                    " OR (visibility = 'group' AND origin_scope = ?))"
                )
                params.append(scope)
            elif scope.startswith("private:"):
                clauses.append(
                    "(visibility = 'global'"
                    " OR (visibility = 'private' AND origin_scope = ?))"
                )
                params.append(scope)
        if subject is not None:
            clauses.append("subject = ?")
            params.append(subject)
        if visibility is not None:
            clauses.append("visibility = ?")
            params.append(visibility)
        clauses.append(
            "source NOT IN ('partner', 'partner_index', 'legacy', 'legacy_doc')"
        )
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = self.conn.execute(
            f"SELECT * FROM memories {where} ORDER BY id DESC LIMIT ?", params
        ).fetchall()
        return [dict(r) for r in rows]

    def recent_thoughts(self, limit: int = 6) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE kind = 'thought' ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ---------------------------------------------------------------- drawings

    def add_drawing(
        self, scope: str, kind: str, prompt: str, file: str
    ) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO drawings(scope, kind, prompt, file, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (scope, kind, prompt[:300], file, time.time()),
            )
        return int(cur.lastrowid)

    def get_drawing(self, drawing_id: int | str) -> dict[str, Any] | None:
        try:
            oid = int(drawing_id)
        except (TypeError, ValueError):
            return None
        row = self.conn.execute(
            "SELECT * FROM drawings WHERE id = ?", (oid,)
        ).fetchone()
        return _row_to_dict(row)

    def recent_drawings(
        self, scope: str | None = None, limit: int = 8
    ) -> list[dict[str, Any]]:
        if scope is None:
            rows = self.conn.execute(
                "SELECT * FROM drawings ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM drawings WHERE scope = ? ORDER BY id DESC LIMIT ?",
                (scope, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    # -------------------------------------------------------------- commitments

    def add_commitment(
        self,
        scope: str,
        user_id: str,
        intent: str,
        target: str,
        instruction: str,
        due: float | None = None,
    ) -> int:
        now = time.time()
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO commitments(scope, user_id, intent, target,"
                " instruction, status, created, due, updated)"
                " VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?)",
                (
                    scope,
                    str(user_id or ""),
                    intent[:20],
                    target[:500],
                    instruction[:1000],
                    now,
                    now if due is None else float(due),
                    now,
                ),
            )
        return int(cur.lastrowid)

    def pending_commitments(self, limit: int = 3) -> list[dict[str, Any]]:
        now = time.time()
        rows = self.conn.execute(
            "SELECT * FROM commitments WHERE status = 'pending' AND due <= ?"
            " ORDER BY id ASC LIMIT ?",
            (now, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def update_commitment(
        self,
        commitment_id: int,
        status: str,
        evidence: dict[str, Any] | None = None,
        attempts: int | None = None,
        due: float | None = None,
    ) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE commitments SET status = ?, evidence = ?, attempts ="
                " COALESCE(?, attempts), due = COALESCE(?, due), updated = ?"
                " WHERE id = ?",
                (
                    status,
                    json.dumps(evidence or {}, ensure_ascii=False),
                    attempts,
                    due,
                    time.time(),
                    int(commitment_id),
                ),
            )

    def recent_commitments(
        self, scope: str, hours: float = 4.0
    ) -> list[dict[str, Any]]:
        cutoff = time.time() - max(0.5, hours) * 3600
        rows = self.conn.execute(
            "SELECT * FROM commitments WHERE scope = ? AND created >= ?"
            " ORDER BY id DESC LIMIT 10",
            (scope, cutoff),
        ).fetchall()
        return [dict(row) for row in rows]

    # --------------------------------------------------------------- highlights

    def add_highlight(
        self, kind: str, title: str, detail: str, url: str = ""
    ) -> int:
        title = (title or "").strip()[:80]
        detail = (detail or "").strip()[:400]
        if len(title) < 4 or len(detail) < 12:
            return 0
        tokens = set(tokenize(title + " " + detail))
        rows = self.conn.execute(
            "SELECT id, title, detail FROM highlights ORDER BY id DESC LIMIT 80"
        ).fetchall()
        for row in rows:
            old = set(tokenize(str(row["title"]) + " " + str(row["detail"])))
            if jaccard(tokens, old) > 0.7:
                return int(row["id"])
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO highlights(ts, kind, title, detail, url)"
                " VALUES (?, ?, ?, ?, ?)",
                (time.time(), kind[:20], title, detail, (url or "")[:500]),
            )
        return int(cur.lastrowid)

    def next_highlight(self, days: int = 3) -> dict[str, Any] | None:
        cutoff = time.time() - max(1, days) * 86400
        row = self.conn.execute(
            "SELECT * FROM highlights WHERE ts >= ?"
            " AND kind IN ('browse', 'video')"
            " ORDER BY COALESCE(told_at, 0) ASC, used_count ASC, ts DESC LIMIT 1",
            (cutoff,),
        ).fetchone()
        return dict(row) if row else None

    def recent_highlights(self, days: int = 5, limit: int = 10) -> list[dict[str, Any]]:
        cutoff = time.time() - max(1, days) * 86400
        rows = self.conn.execute(
            "SELECT * FROM highlights WHERE ts >= ? ORDER BY ts DESC LIMIT ?",
            (cutoff, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def mark_highlight_told(self, highlight_id: int) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE highlights SET told_at = ?, used_count = used_count + 1"
                " WHERE id = ?",
                (time.time(), int(highlight_id)),
            )

    # ---------------------------------------------------------------- profiles

    def get_profile(self, subject: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM profiles WHERE subject = ?", (subject,)
        ).fetchone()
        if row is None:
            return None
        data = _row_to_dict(row) or {}
        try:
            data["data"] = json.loads(data.get("data") or "{}")
        except (TypeError, json.JSONDecodeError):
            data["data"] = {}
        return data

    def save_profile(
        self,
        subject: str,
        kind: str,
        summary: str,
        data: dict[str, Any],
    ) -> None:
        payload = json.dumps(data or {}, ensure_ascii=False)
        with self.conn:
            self.conn.execute(
                "INSERT INTO profiles(subject, kind, summary, data, updated_at)"
                " VALUES (?, ?, ?, ?, ?)"
                " ON CONFLICT(subject) DO UPDATE SET"
                " kind = excluded.kind, summary = excluded.summary,"
                " data = excluded.data, updated_at = excluded.updated_at",
                (subject, kind, summary[:800], payload, time.time()),
            )
        self._store_profile_vector(subject, summary[:800], data)

    # ---------- 画像向量 ----------

    def _profile_text(self, summary: str, data: dict[str, Any]) -> str:
        from .profiles import profile_text

        return profile_text({"summary": summary, "data": data}, default="")

    def _store_profile_vector(
        self, subject: str, summary: str, data: dict[str, Any]
    ) -> None:
        text = self._profile_text(summary, data).strip()
        if not text:
            return
        try:
            vecs = self._embedder().encode([text])
            if vecs is None:
                return
            vec = vecs[0]
            with self.conn:
                self.conn.execute(
                    "INSERT INTO profile_emb(subject, dim, vec, updated_at)"
                    " VALUES (?, ?, ?, ?)"
                    " ON CONFLICT(subject) DO UPDATE SET"
                    " dim = excluded.dim, vec = excluded.vec,"
                    " updated_at = excluded.updated_at",
                    (subject, int(vec.shape[0]), vec.tobytes(), time.time()),
                )
        except Exception:
            log.debug("写入画像向量失败", exc_info=True)

    def backfill_profile_embeddings(self, batch: int = 64, limit: int = 0) -> int:
        embedder = self._embedder()
        if not embedder.available:
            return 0
        rows = self.conn.execute(
            "SELECT subject, summary, data FROM profiles WHERE subject NOT IN"
            " (SELECT subject FROM profile_emb) LIMIT ?",
            (limit or 100000,),
        ).fetchall()
        items: list[tuple[str, str]] = []
        for row in rows:
            try:
                data = json.loads(row["data"] or "{}")
            except (TypeError, json.JSONDecodeError):
                data = {}
            text = self._profile_text(str(row["summary"] or ""), data).strip()
            if text:
                items.append((str(row["subject"]), text))
        done = 0
        for start in range(0, len(items), batch):
            chunk = items[start : start + batch]
            vecs = embedder.encode([text for _, text in chunk])
            if vecs is None:
                break
            with self.conn:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO profile_emb(subject, dim, vec, updated_at)"
                    " VALUES (?, ?, ?, ?)",
                    [
                        (subject, int(vec.shape[0]), vec.tobytes(), time.time())
                        for (subject, _), vec in zip(chunk, vecs)
                    ],
                )
            done += len(chunk)
        if done:
            log.info("补完 %d 份画像的向量", done)
        return done

    def profile_embedding_stats(self) -> dict[str, int]:
        total = self.conn.execute("SELECT COUNT(*) FROM profiles").fetchone()[0]
        done = self.conn.execute("SELECT COUNT(*) FROM profile_emb").fetchone()[0]
        return {"profiles": int(total), "embedded": int(done)}

    def similar_profiles(
        self, text: str, limit: int = 6, kind: str = ""
    ) -> list[dict[str, Any]]:
        """按内容找画像：谁/哪个群跟这段话最搭。"""
        vecs = self._embedder().encode([text])
        if vecs is None:
            return []
        query = vecs[0]
        sql = "SELECT subject, vec FROM profile_emb"
        params: list[Any] = []
        if kind:
            sql = (
                "SELECT p.subject, p.vec FROM profile_emb p"
                " JOIN profiles f ON f.subject = p.subject WHERE f.kind = ?"
            )
            params.append(kind)
        rows = self.conn.execute(sql, params).fetchall()
        if not rows:
            return []
        import numpy as np

        dim = len(rows[0]["vec"]) // 4
        mat = np.frombuffer(
            b"".join(bytes(row["vec"]) for row in rows), dtype=np.float32
        ).reshape(len(rows), dim)
        sims = mat @ query
        order = np.argsort(-sims)
        out: list[dict[str, Any]] = []
        for index in order[: max(limit, 1)]:
            out.append(
                {
                    "subject": str(rows[int(index)]["subject"]),
                    "score": float(sims[int(index)]),
                }
            )
        return out

    def profiles_by_kind(self, kind: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM profiles WHERE kind = ? ORDER BY updated_at DESC", (kind,)
        ).fetchall()
        result = []
        for row in rows:
            data = dict(row)
            try:
                data["data"] = json.loads(data.get("data") or "{}")
            except (TypeError, json.JSONDecodeError):
                data["data"] = {}
            result.append(data)
        return result

    def profile_counts(self) -> tuple[int, int]:
        user = self.conn.execute(
            "SELECT COUNT(*) AS c FROM profiles WHERE kind = 'user'"
        ).fetchone()
        group = self.conn.execute(
            "SELECT COUNT(*) AS c FROM profiles WHERE kind = 'group'"
        ).fetchone()
        return (int(user["c"]) if user else 0, int(group["c"]) if group else 0)

    # ------------------------------------------------------------------- users

    def touch_user(self, user_id: str | int, nickname: str) -> dict[str, Any]:
        uid = str(user_id)
        now = time.time()
        with self.conn:
            self.conn.execute(
                "INSERT INTO users(user_id, nickname, first_seen, last_seen, msg_count)"
                " VALUES (?, ?, ?, ?, 1)"
                " ON CONFLICT(user_id) DO UPDATE SET"
                " nickname = CASE WHEN excluded.nickname <> '' THEN excluded.nickname ELSE users.nickname END,"
                " last_seen = excluded.last_seen, msg_count = users.msg_count + 1",
                (uid, nickname, now, now),
            )
        return self.get_user(uid) or {"user_id": uid, "nickname": nickname, "affinity": 0.0, "impression": ""}

    def get_user(self, user_id: str | int) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM users WHERE user_id = ?", (str(user_id),)
        ).fetchone()
        return _row_to_dict(row)

    def add_alias(self, alias: str, user_id: str | int) -> None:
        alias = (alias or "").strip()[:40]
        uid = str(user_id or "").strip()
        if not alias or not uid:
            return
        with self.conn:
            self.conn.execute(
                "INSERT INTO user_aliases(alias, user_id, created_at)"
                " VALUES (?, ?, ?)"
                " ON CONFLICT(alias) DO UPDATE SET"
                " user_id = excluded.user_id, created_at = excluded.created_at",
                (alias, uid, time.time()),
            )

    def aliases_for(self, user_id: str | int) -> list[str]:
        rows = self.conn.execute(
            "SELECT alias FROM user_aliases WHERE user_id = ? ORDER BY alias",
            (str(user_id),),
        ).fetchall()
        return [str(row["alias"]) for row in rows]

    def search_contacts(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            return []
        rows = self.conn.execute(
            "SELECT user_id, nickname, affinity, last_seen FROM users"
            " WHERE user_id = ? OR nickname LIKE ?"
            " OR user_id IN (SELECT user_id FROM user_aliases WHERE alias LIKE ?)"
            " ORDER BY CASE WHEN user_id = ? OR nickname = ? THEN 0 ELSE 1 END,"
            " last_seen DESC LIMIT ?",
            (query, f"%{query}%", f"%{query}%", query, query, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def update_user(
        self,
        user_id: str | int,
        affinity_delta: float = 0.0,
        impression: str | None = None,
    ) -> None:
        uid = str(user_id)
        user = self.get_user(uid)
        if user is None:
            self.touch_user(uid, "")
            user = self.get_user(uid) or {"affinity": 0.0, "impression": ""}
        affinity = clamp(float(user.get("affinity") or 0.0) + affinity_delta, -1.0, 1.0)
        new_impression = user.get("impression") or ""
        if impression:
            new_impression = impression.strip()[:300]
        with self.conn:
            self.conn.execute(
                "UPDATE users SET affinity = ?, impression = ? WHERE user_id = ?",
                (affinity, new_impression, uid),
            )

    def bump_affinity(self, user_id: str | int, delta: float) -> float:
        user = self.get_user(user_id) or {}
        affinity = clamp(float(user.get("affinity") or 0.0) + delta, -1.0, 1.0)
        with self.conn:
            self.conn.execute(
                "UPDATE users SET affinity = ? WHERE user_id = ?", (affinity, str(user_id))
            )
        return affinity

    # ---------------------------------------------------------------------- kv

    def get_kv(self, key: str, default: str = "") -> str:
        row = self.conn.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default

    def set_kv(self, key: str, value: Any) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO kv(key, value) VALUES (?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )

    def add_sent_note(self, scope: str, text: str, reason: str) -> None:
        """记下她主动/系统代发的一句话和原因，方便她之后解释。"""
        key = f"sent_notes:{scope}"
        try:
            raw = json.loads(self.get_kv(key, "[]") or "[]")
        except (TypeError, json.JSONDecodeError):
            raw = []
        if not isinstance(raw, list):
            raw = []
        raw.append(
            {
                "text": str(text or "")[:200],
                "reason": str(reason or "")[:200],
                "ts": time.time(),
            }
        )
        self.set_kv(key, json.dumps(raw[-10:], ensure_ascii=False))

    def recent_sent_notes(
        self, scope: str, minutes: int = 120, limit: int = 5
    ) -> list[dict[str, Any]]:
        key = f"sent_notes:{scope}"
        try:
            raw = json.loads(self.get_kv(key, "[]") or "[]")
        except (TypeError, json.JSONDecodeError):
            return []
        if not isinstance(raw, list):
            return []
        cutoff = time.time() - max(1, minutes) * 60
        items = [
            item
            for item in raw
            if isinstance(item, dict) and float(item.get("ts") or 0) >= cutoff
        ]
        return items[-limit:]

    def bump_kv(self, key: str, delta: int = 1) -> int:
        try:
            current = int(self.get_kv(key, "0"))
        except ValueError:
            current = 0
        current += delta
        self.set_kv(key, current)
        return current

    def pending_reflections(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT key, value FROM kv WHERE key LIKE 'unreflected:%'"
        ).fetchall()
        result = []
        for row in rows:
            try:
                count = int(row["value"])
            except ValueError:
                continue
            if count <= 0:
                continue
            scope = str(row["key"]).split(":", 1)[1]
            last = self.conn.execute(
                "SELECT MAX(ts) AS ts FROM messages WHERE scope = ?", (scope,)
            ).fetchone()
            result.append({"scope": scope, "count": count, "last_ts": float(last["ts"] or 0)})
        return result

    def proactive_candidates(
        self, min_affinity: float, active_days: int
    ) -> list[dict[str, Any]]:
        since = time.time() - max(active_days, 1) * 86400
        rows = self.conn.execute(
            "SELECT * FROM users WHERE affinity >= ? AND last_seen >= ?"
            " ORDER BY affinity DESC",
            (min_affinity, since),
        ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------ knowledge

    def add_knowledge(
        self,
        kind: str,
        title: str,
        source: str = "",
        summary: str = "",
        points: list[str] | None = None,
        takeaway: str = "",
    ) -> int | None:
        """看过/玩过的内容存成知识卡，不和聊天记忆混在一起。"""
        title = (title or "").strip()[:200]
        if not title:
            return None
        kind = (kind or "note").strip()[:20]
        summary = (summary or "").strip()[:1500]
        points = [str(p).strip()[:120] for p in (points or []) if str(p).strip()][:8]
        takeaway = (takeaway or "").strip()[:300]
        now = time.time()
        row = self.conn.execute(
            "SELECT id, summary, points FROM knowledge WHERE kind = ? AND title = ?",
            (kind, title),
        ).fetchone()
        if row is not None:
            old_points = []
            try:
                old_points = json.loads(row["points"] or "[]")
            except (TypeError, ValueError):
                pass
            merged = []
            for item in list(old_points) + points:
                text = str(item).strip()
                if text and text not in merged:
                    merged.append(text)
            self.conn.execute(
                "UPDATE knowledge SET source = COALESCE(NULLIF(?, ''), source),"
                " summary = CASE WHEN ? <> '' THEN ? ELSE summary END,"
                " points = ?, takeaway = CASE WHEN ? <> '' THEN ? ELSE takeaway END,"
                " updated = ? WHERE id = ?",
                (source, summary, summary, json.dumps(merged[:8], ensure_ascii=False),
                 takeaway, takeaway, now, int(row["id"])),
            )
            self.conn.commit()
            return int(row["id"])
        cur = self.conn.execute(
            "INSERT INTO knowledge(kind, title, source, summary, points, takeaway,"
            " created, updated) VALUES(?,?,?,?,?,?,?,?)",
            (kind, title, source[:500], summary,
             json.dumps(points, ensure_ascii=False), takeaway, now, now),
        )
        self.conn.commit()
        return int(cur.lastrowid or 0)

    def search_knowledge(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM knowledge ORDER BY updated DESC"
        ).fetchall()
        if not rows:
            return []
        q_tokens = set(tokenize(query or ""))
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            item = dict(row)
            text = " ".join(
                str(item.get(key) or "")
                for key in ("title", "summary", "points", "takeaway")
            )
            tokens = set(tokenize(text))
            overlap = len(q_tokens & tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            bonus = 0.6 if query and query in str(item.get("title") or "") else 0.0
            score = overlap + bonus
            if score > 0:
                scored.append((score, item))
        if not scored and re.search(r"(看|读|书|文章|视频|游戏|记得|上次|那个)", query or ""):
            scored = [(0.1, dict(row)) for row in rows[:limit]]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        out = []
        for _, item in scored[:limit]:
            try:
                item["points"] = json.loads(item.get("points") or "[]")
            except (TypeError, ValueError):
                item["points"] = []
            out.append(item)
        return out

    def set_knowledge_takeaway(self, title: str, takeaway: str) -> None:
        title = (title or "").strip()[:200]
        if not title:
            return
        self.conn.execute(
            "UPDATE knowledge SET takeaway = ?, updated = ?"
            " WHERE id = (SELECT id FROM knowledge WHERE title = ?"
            " ORDER BY updated DESC LIMIT 1)",
            ((takeaway or "").strip()[:300], time.time(), title),
        )
        self.conn.commit()

    # ------------------------------------------------------------------- upkeep

    def trim(self, keep_messages_per_scope: int = 3000) -> None:
        scopes = [r["scope"] for r in self.conn.execute("SELECT DISTINCT scope FROM messages")]
        with self.conn:
            for scope in scopes:
                self.conn.execute(
                    "DELETE FROM messages WHERE scope = ? AND id NOT IN"
                    " (SELECT id FROM messages WHERE scope = ? ORDER BY id DESC LIMIT ?)",
                    (scope, scope, keep_messages_per_scope),
                )
            self.conn.execute(
                "DELETE FROM memories WHERE kind = 'thought' AND id NOT IN"
                " (SELECT id FROM memories WHERE kind = 'thought' ORDER BY id DESC LIMIT 600)"
            )

    def stats(self) -> dict[str, int]:
        def count(table: str) -> int:
            row = self.conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()
            return int(row["c"]) if row else 0

        return {
            "messages": count("messages"),
            "memories": count("memories"),
            "knowledge": count("knowledge"),
            "users": count("users"),
        }

    def close(self) -> None:
        try:
            self.conn.commit()
            self.conn.close()
        except sqlite3.Error:
            pass
