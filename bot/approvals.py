"""别人的请求先报给主人，确认后再变成承诺去做。"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Awaitable, Callable

log = logging.getLogger("approvals")

KV_KEY = "pending_requests"
MAX_ITEMS = 20

APPROVE_RE = re.compile(
    r"^\s*(?:可以|行|行吧|好|好嘞|同意|批准|去做|做吧|去吧|都行|都做|"
    r"全部|没问题|准了|通过)[\s。！!，,]*$"
)
REJECT_RE = re.compile(
    r"^\s*(?:不行|不要|别做|算了|拒绝|不批准|不同意|免了|不接)[\s。！!，,]*$"
)
LIST_RE = re.compile(r"(列表|有哪些|什么待办|待确认|都有谁)")
INDEX_RE = re.compile(r"第\s*(\d+)\s*个")


class Approvals:
    def __init__(
        self,
        store: Any,
        engine: Any,
        owner_id: str,
        quiet_hours: str = "",
        on_approve: Callable[[dict[str, Any]], Awaitable[bool]] | None = None,
    ) -> None:
        self.store = store
        self.engine = engine
        self.owner_id = str(owner_id or "")
        self.quiet_hours = quiet_hours
        self.on_approve = on_approve

    # ------------------------------------------------------------ storage

    def _load(self) -> list[dict[str, Any]]:
        try:
            raw = json.loads(self.store.get_kv(KV_KEY, "[]") or "[]")
        except (TypeError, ValueError):
            return []
        if not isinstance(raw, list):
            return []
        cutoff = time.time() - 3 * 86400
        return [
            item
            for item in raw
            if isinstance(item, dict) and float(item.get("created") or 0) >= cutoff
        ][-MAX_ITEMS:]

    def _save(self, items: list[dict[str, Any]]) -> None:
        self.store.set_kv(
            KV_KEY, json.dumps(items[-MAX_ITEMS:], ensure_ascii=False)
        )

    def queue(
        self,
        scope: str,
        request: str,
        reply: str,
        user_id: str | None,
    ) -> bool:
        """把别人的请求记进待确认，等主人点头。"""
        if not self.owner_id or scope == f"private:{self.owner_id}":
            return False
        items = self._load()
        request = (request or "").strip()[:300]
        if not request:
            return False
        if any(
            item.get("scope") == scope
            and request[:40] == str(item.get("request") or "")[:40]
            for item in items
        ):
            return False
        user = self.store.get_user(str(user_id or "")) or {}
        items.append(
            {
                "id": str(int(time.time() * 1000))[-7:],
                "scope": scope,
                "request": request,
                "reply": (reply or "")[:300],
                "user_id": str(user_id or ""),
                "requester": str(
                    user.get("nickname") or user.get("alias") or user_id or "有人"
                ),
                "created": time.time(),
                "status": "new",
            }
        )
        self._save(items)
        log.info("别人的请求进待确认：%s", request[:60])
        return True

    # ------------------------------------------------------------ notify

    async def notify(self) -> None:
        """把新请求汇总成一条消息发给主人。"""
        items = self._load()
        new_items = [item for item in items if item.get("status") == "new"]
        if not new_items or not self.owner_id:
            return
        lines = ["有人找我做事，你看要不要接："]
        for index, item in enumerate(new_items, 1):
            scope = str(item.get("scope") or "")
            where = "私聊" if scope.startswith("private:") else f"群 {scope.partition(':')[2]}"
            lines.append(
                f"{index}. {where}的 {item.get('requester')}："
                f"{str(item.get('request'))[:80]}"
            )
        if len(new_items) == 1:
            lines.append("回「可以」我就去做，回「不行」就不接。")
        else:
            lines.append("回「可以」接第 1 个，或「第2个可以」指定；回「不行」都不接。")
        try:
            sent = await self.engine.deliver(
                f"private:{self.owner_id}",
                "\n".join(lines),
                allow_followup=False,
                reason="别人的请求待确认",
            )
        except Exception:
            log.exception("待确认请求通知主人失败")
            return
        if sent:
            for item in new_items:
                item["status"] = "reported"
            self._save(items)

    # ------------------------------------------------------------ owner reply

    async def handle_owner_reply(self, text: str) -> bool:
        """主人回「可以/不行/第2个」时处理待确认；没命中返回 False。"""
        raw = (text or "").strip()
        if not raw or len(raw) > 24:
            return False
        items = self._load()
        pending = [
            item
            for item in items
            if item.get("status") in {"reported", "new"}
        ]
        if not pending:
            return False

        if LIST_RE.search(raw):
            lines = ["现在待确认："]
            for index, item in enumerate(pending, 1):
                lines.append(
                    f"{index}. {item.get('requester')}：{str(item.get('request'))[:60]}"
                )
            await self.engine.deliver(
                f"private:{self.owner_id}",
                "\n".join(lines),
                allow_followup=False,
                reason="待确认列表",
            )
            return True

        approve = bool(APPROVE_RE.match(raw)) or (
            "可以" in raw and bool(INDEX_RE.search(raw))
        )
        reject = bool(REJECT_RE.match(raw))
        if not approve and not reject:
            return False

        match = INDEX_RE.search(raw)
        if match:
            index = int(match.group(1)) - 1
            picked = [pending[index]] if 0 <= index < len(pending) else []
        elif approve and any(word in raw for word in ("都", "全部")):
            picked = pending
        else:
            picked = pending[:1]
        if not picked:
            return False

        for item in picked:
            item["status"] = "approved" if approve else "rejected"
            item["decided"] = time.time()
        self._save(items)

        if approve:
            done = 0
            if self.on_approve is not None:
                for item in picked:
                    try:
                        if await self.on_approve(item):
                            done += 1
                    except Exception:
                        log.exception("接请求失败")
            word = (
                f"行，接了 {done} 件，我去做。"
                if done
                else "行，我记下了。"
            )
        else:
            word = "行，不接。"
        await self.engine.deliver(
            f"private:{self.owner_id}",
            word,
            allow_followup=False,
            reason="确认别人的请求",
        )
        return True
