from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import parse_qs, unquote, urlparse, urlencode, urlunparse

import websockets

try:  # websockets >= 13
    from websockets.asyncio.client import connect as ws_connect
    from websockets.asyncio.server import serve as ws_serve
except ImportError:  # websockets 12 及更早
    from websockets.client import connect as ws_connect  # type: ignore[no-redef]
    from websockets.server import serve as ws_serve  # type: ignore[no-redef]

from .chat import IncomingMessage

LOGIN_LOST_MARKS = (
    "身份验证失败",
    "请重新登录",
    "登录已失效",
    "-10003",
    "w21",
)


def _login_lost(text: str) -> bool:
    return any(mark in (text or "") for mark in LOGIN_LOST_MARKS)
from .config import QQConfig
from .util import new_id

log = logging.getLogger("onebot")

CQ_PATTERN = re.compile(r"\[CQ:([a-zA-Z_]+)((?:,[^\]]*)?)\]")
_ONEBOT_UNESCAPE = (
    ("&#91;", "["),
    ("&#93;", "]"),
    ("&#44;", ","),
    ("&amp;", "&"),
)


class OneBotError(RuntimeError):
    pass


def _unescape(text: str) -> str:
    for src, dst in _ONEBOT_UNESCAPE:
        text = text.replace(src, dst)
    return text


def _parse_cq(
    raw: str, self_id: str | None
) -> tuple[str, bool, list[dict[str, Any]], list[dict[str, Any]], str | None]:
    parts: list[str] = []
    images: list[dict[str, Any]] = []
    audios: list[dict[str, Any]] = []
    at_self = False
    reply_to: str | None = None
    cursor = 0
    for match in CQ_PATTERN.finditer(raw):
        parts.append(raw[cursor:match.start()])
        cursor = match.end()
        tag = match.group(1)
        params: dict[str, str] = {}
        for chunk in match.group(2).lstrip(",").split(","):
            if "=" in chunk:
                key, value = chunk.split("=", 1)
                params[key.strip()] = unquote(value.strip())
        if tag == "at":
            qq = params.get("qq", "")
            if self_id and qq == self_id:
                at_self = True
            else:
                parts.append(f"@{params.get('name') or qq} ")
        elif tag == "face":
            parts.append("[表情]")
        elif tag in ("image", "mface"):
            parts.append("[图片]")
            images.append(dict(params))
        elif tag == "record":
            parts.append("[语音]")
            audios.append(dict(params))
        elif tag in ("video", "file"):
            parts.append("[文件]")
        elif tag in ("json", "xml"):
            parts.append("[卡片]")
        elif tag == "reply":
            reply_to = params.get("id") or None
    parts.append(raw[cursor:])
    return _unescape("".join(parts)).strip(), at_self, images, audios, reply_to


def _parse_segments(
    message: Any, self_id: str | None
) -> tuple[str, bool, list[dict[str, Any]], list[dict[str, Any]], str | None]:
    if isinstance(message, str):
        return _parse_cq(message, self_id)
    if isinstance(message, dict):
        message = [message]
    if not isinstance(message, list):
        return "", False, [], [], None

    parts: list[str] = []
    images: list[dict[str, Any]] = []
    audios: list[dict[str, Any]] = []
    at_self = False
    reply_to: str | None = None
    for seg in message:
        if not isinstance(seg, dict):
            continue
        seg_type = seg.get("type")
        data = seg.get("data") or {}
        if not isinstance(data, dict):
            data = {}
        if seg_type == "text":
            parts.append(str(data.get("text") or ""))
        elif seg_type == "at":
            qq = str(data.get("qq") or "")
            if self_id and qq == self_id:
                at_self = True
            else:
                parts.append(f"@{data.get('name') or qq} ")
        elif seg_type == "face":
            parts.append("[表情]")
        elif seg_type in ("image", "mface"):
            parts.append("[图片]")
            images.append(dict(data))
        elif seg_type == "record":
            parts.append("[语音]")
            audios.append(dict(data))
        elif seg_type in ("video", "file"):
            parts.append("[文件]")
        elif seg_type in ("json", "xml"):
            parts.append("[卡片]")
        elif seg_type == "reply":
            reply_to = str(data.get("id") or "") or None
    return "".join(parts).strip(), at_self, images, audios, reply_to


def parse_message_event(data: dict[str, Any]) -> IncomingMessage | None:
    if data.get("post_type") != "message":
        return None
    message_type = data.get("message_type")
    if message_type not in {"private", "group"}:
        return None

    self_id = str(data.get("self_id") or "")
    user_id = str(data.get("user_id") or "")
    if not user_id or (self_id and user_id == self_id):
        return None

    text, at_self, images, audios, reply_to = _parse_segments(
        data.get("message"), self_id or None
    )
    if not text and images:
        text = "[图片]"
    if not text:
        return None

    sender = data.get("sender") or {}
    nickname = str(sender.get("card") or sender.get("nickname") or user_id)
    group_id = str(data.get("group_id")) if message_type == "group" else None
    if message_type == "group" and not group_id:
        return None

    return IncomingMessage(
        kind=message_type,
        user_id=user_id,
        nickname=nickname,
        text=text,
        at_self=at_self,
        group_id=group_id,
        message_id=str(data.get("message_id") or "") or None,
        reply_to=reply_to,
        ts=float(data.get("time") or time.time()),
        images=images[:4],
        audios=audios[:2],
    )


class OneBotClient:
    """OneBot v11 客户端，支持正向 WS（连 NapCat）和反向 WS（NapCat 连过来）。"""

    def __init__(
        self,
        cfg: QQConfig,
        on_message: Callable[[IncomingMessage], Awaitable[None]],
    ) -> None:
        self.cfg = cfg
        self.on_message = on_message
        self.self_id: str | None = str(cfg.self_id) if cfg.self_id else None
        self._ws: Any = None
        self._pending: dict[str, asyncio.Future] = {}
        self._stopping = False
        self._server: Any = None
        self._friends: set[str] = set()
        self._friends_at = 0.0
        self._groups: dict[str, str] = {}
        self._groups_at = 0.0
        self._muted_until = 0.0
        self._slow_until = 0.0
        self._next_send_at = 0.0
        self.login_lost = False

    async def get_friends(self, max_age: float = 300.0) -> set[str]:
        now = time.time()
        if self._friends_at and now - self._friends_at < max_age:
            return set(self._friends)
        try:
            data = await self.call("get_friend_list", {}, timeout=15)
        except OneBotError as exc:
            log.warning("获取好友列表失败：%s", exc)
            return set(self._friends)
        ids = set()
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("user_id"):
                    ids.add(str(item["user_id"]))
        self._friends = ids
        self._friends_at = now
        return ids

    async def is_friend(self, user_id: str | int) -> bool:
        return str(user_id) in await self.get_friends()

    async def get_groups(self, max_age: float = 1800.0) -> dict[str, str]:
        """群号 → 群名；拿不到就返回上次缓存。"""
        now = time.time()
        if self._groups_at and now - self._groups_at < max_age:
            return dict(self._groups)
        try:
            data = await self.call("get_group_list", {}, timeout=15)
        except OneBotError as exc:
            log.warning("获取群列表失败：%s", exc)
            return dict(self._groups)
        groups: dict[str, str] = {}
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                gid = str(item.get("group_id") or "").strip()
                name = str(item.get("group_name") or "").strip()
                if gid:
                    groups[gid] = name
        self._groups = groups
        self._groups_at = now
        return dict(groups)

    # ------------------------------------------------------------------ public

    async def run(self) -> None:
        if self.cfg.mode == "reverse":
            await self._reverse_loop()
        else:
            await self._forward_loop()

    async def stop(self) -> None:
        self._stopping = True
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
        await self._close_ws()

    @property
    def connected(self) -> bool:
        return self._ws is not None

    async def _pace(self) -> None:
        """风控之后的一小时，两次发送之间至少隔几秒。"""
        if time.time() >= self._slow_until:
            return
        wait = self._next_send_at - time.time()
        if wait > 0:
            await asyncio.sleep(min(wait, 8.0))
        self._next_send_at = time.time() + 6

    def _is_muted(self) -> bool:
        return time.time() < self._muted_until

    def _mute_for(self, seconds: float = 1800) -> None:
        self._muted_until = time.time() + seconds
        log.warning(
            "QQ 风控中，接下来 %.0f 分钟不再发消息（避免越试越糟）", seconds / 60
        )

    async def send_text(self, scope: str, text: str) -> None:
        if self._is_muted():
            log.info("风控冷却中，先不发：%s", scope)
            return
        await self._pace()
        kind, _, target = scope.partition(":")
        if not target:
            raise OneBotError(f"无法解析会话：{scope}")
        payload = {
            "message": [{"type": "text", "data": {"text": text}}],
            "auto_escape": False,
        }
        if kind == "group":
            payload["group_id"] = int(target)
            action = "send_group_msg"
        else:
            payload["user_id"] = int(target)
            action = "send_private_msg"
        try:
            data = await self.call(action, payload, timeout=25)
            return str(data.get("message_id") or "")
        except OneBotError as exc:
            if _login_lost(str(exc)):
                self._mark_login_lost(str(exc))
                return
            if "1200" in str(exc) or "1201" in str(exc):
                self._log_send_error(exc)
                self._note_mute(exc)
                return
            raise

    def _mark_login_lost(self, text: str) -> None:
        """QQ 登录态失效：不是风控，冷却没用，得重新登录。"""
        if self.login_lost:
            return
        self.login_lost = True
        log.error(
            "QQ 登录已失效，消息发不出去：%s\n"
            "扫码重新登录：python botctl.py qr（二维码在 data/qrcode.png）",
            text[:200],
        )
        try:
            flag = Path(__file__).resolve().parent.parent / "data" / "qq_login_needed.flag"
            flag.parent.mkdir(parents=True, exist_ok=True)
            flag.write_text(str(time.time()), encoding="utf-8")
        except OSError:
            pass

    def _note_mute(self, exc: Exception) -> None:
        text = str(exc)
        if "1200" in text or "1201" in text:
            self._mute_for(1800)
            # 解除之后先慢一点发，别一恢复就继续冲
            self._slow_until = time.time() + 3600
            log.warning("风控解除后一小时内放慢发送节奏")

    @staticmethod
    def _log_send_error(exc: Exception) -> None:
        text = str(exc)
        if "请先添加对方为好友" in text:
            log.warning("对方不是好友，私聊发不出去：%s", text)
        else:
            log.warning("QQ 限流/风控，消息没发出去：%s", text)

    async def send_segments(
        self, scope: str, segments: list[dict[str, Any]]
    ) -> str:
        if not segments:
            return ""
        if self._is_muted():
            log.info("风控冷却中，先不发：%s", scope)
            return ""
        kind, _, target = scope.partition(":")
        if not target:
            raise OneBotError(f"无法解析会话：{scope}")
        payload: dict[str, Any] = {
            "message": segments,
            "auto_escape": False,
        }
        if kind == "group":
            payload["group_id"] = int(target)
            action = "send_group_msg"
        else:
            payload["user_id"] = int(target)
            action = "send_private_msg"
        try:
            data = await self.call(action, payload, timeout=25)
            return str(data.get("message_id") or "")
        except OneBotError as exc:
            if _login_lost(str(exc)):
                self._mark_login_lost(str(exc))
                return ""
            if "1200" in str(exc) or "1201" in str(exc):
                self._log_send_error(exc)
                self._note_mute(exc)
                return ""
            raise

    async def send_qzone(
        self,
        content: str,
        images: list[str] | None = None,
        ugc_right: int = 4,
        target_uins: list[str] | None = None,
    ) -> str:
        data = await self.call(
            "send_qzone_msg",
            {
                "content": content,
                "images": images or [],
                "ugc_right": ugc_right,
                "target_uins": target_uins or [],
            },
            timeout=60,
        )
        return str(data.get("tid") or "")

    async def delete_qzone(self, tid: str) -> None:
        await self.call("delete_qzone_msg", {"tid": tid}, timeout=30)

    async def set_avatar(self, file: str) -> None:
        await self.call("set_qq_avatar", {"file": file}, timeout=60)

    async def get_record(
        self, file: str, out_format: str = "wav"
    ) -> dict[str, Any] | None:
        """取语音文件；NapCat 会转成 wav 或返回可下载地址。"""
        try:
            data = await self.call(
                "get_record",
                {"file": str(file), "out_format": out_format},
                timeout=30,
            )
        except OneBotError:
            return None
        return data if isinstance(data, dict) else None

    async def get_message(self, message_id: str) -> dict[str, Any] | None:
        """取一条被引用消息的正文、发送者和图片。"""
        try:
            data = await self.call(
                "get_msg", {"message_id": int(str(message_id))}, timeout=10
            )
        except (OneBotError, TypeError, ValueError):
            return None
        text, _, images, _, _ = _parse_segments(data.get("message"), self.self_id)
        if not text and images:
            text = "[图片]"
        sender = data.get("sender") or {}
        return {
            "text": text.strip(),
            "images": images,
            "nickname": str(sender.get("card") or sender.get("nickname") or ""),
            "user_id": str(sender.get("user_id") or ""),
        }

    async def call(
        self, action: str, params: dict[str, Any] | None = None, timeout: float = 20.0
    ) -> dict[str, Any]:
        ws = self._ws
        if ws is None:
            raise OneBotError("还没有连上 NapCat")
        echo = new_id()
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        self._pending[echo] = future
        try:
            await ws.send(
                json.dumps(
                    {"action": action, "params": params or {}, "echo": echo},
                    ensure_ascii=False,
                )
            )
            response = await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise OneBotError(f"调用 {action} 超时") from exc
        finally:
            self._pending.pop(echo, None)

        retcode = response.get("retcode")
        if response.get("status") == "failed" or retcode not in (0, None):
            raise OneBotError(
                f"{action} 失败：retcode={retcode} {response.get('message') or response.get('wording') or ''}"
            )
        data = response.get("data")
        return data if isinstance(data, (dict, list)) else {}

    # ----------------------------------------------------------------- forward

    async def _forward_loop(self) -> None:
        backoff = 1.0
        while not self._stopping:
            url = self._build_ws_url()
            headers = {}
            if self.cfg.access_token:
                headers["Authorization"] = f"Bearer {self.cfg.access_token}"
            try:
                ws = await self._connect(url, headers)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning(
                    "连不上 NapCat（%s）：%s；%.0f 秒后重试", url, exc, backoff
                )
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 2)
                continue

            self._ws = ws
            backoff = 1.0
            log.info("已连接 NapCat：%s", url)
            reader = asyncio.create_task(self._read_loop(ws))
            try:
                await self._hello()
                await reader
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("与 NapCat 的连接断开：%s", exc)
            finally:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
                self._ws = None
                self._fail_pending("连接已断开")
                await self._close_ws(ws)
            if not self._stopping:
                await asyncio.sleep(2.0)

    @staticmethod
    async def _connect(url: str, headers: dict[str, str]) -> Any:
        kwargs = dict(
            max_size=None,
            ping_interval=20,
            ping_timeout=20,
            open_timeout=15,
        )
        try:
            return await ws_connect(url, additional_headers=headers, **kwargs)
        except TypeError:
            return await ws_connect(url, extra_headers=headers, **kwargs)

    def _build_ws_url(self) -> str:
        url = self.cfg.ws_url
        if not self.cfg.access_token:
            return url
        parsed = urlparse(url)
        query = parse_qs(parsed.query)
        if "access_token" not in query:
            query["access_token"] = [self.cfg.access_token]
            parsed = parsed._replace(query=urlencode(query, doseq=True))
            return urlunparse(parsed)
        return url

    # ----------------------------------------------------------------- reverse

    async def _reverse_loop(self) -> None:
        async def handler(ws: Any, *args: Any) -> None:
            if not self._authorized(ws):
                log.warning("反向 WS 鉴权失败，已拒绝连接")
                await ws.close(code=1008, reason="unauthorized")
                return
            if self._ws is not None and self._ws is not ws:
                await self._close_ws(self._ws)
            self._ws = ws
            log.info("NapCat 已反向连接到本机")
            reader = asyncio.create_task(self._read_loop(ws))
            try:
                await self._hello()
                await reader
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("反向 WS 连接断开：%s", exc)
            finally:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
                if self._ws is ws:
                    self._ws = None
                self._fail_pending("连接已断开")

        while not self._stopping:
            try:
                async with ws_serve(
                    handler,
                    self.cfg.listen_host,
                    self.cfg.listen_port,
                    max_size=None,
                    ping_interval=20,
                    ping_timeout=20,
                ) as server:
                    self._server = server
                    log.info(
                        "反向 WS 服务已启动：ws://%s:%d",
                        self.cfg.listen_host,
                        self.cfg.listen_port,
                    )
                    while not self._stopping:
                        await asyncio.sleep(1)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.error("反向 WS 服务启动失败：%s", exc)
                await asyncio.sleep(5)

    def _authorized(self, ws: Any) -> bool:
        token = self.cfg.access_token
        if not token:
            return True
        auth = self._header(ws, "Authorization") or ""
        if auth == f"Bearer {token}" or auth == token:
            return True
        if self._header(ws, "X-Access-Token") == token:
            return True
        path = getattr(ws, "path", "") or ""
        request = getattr(ws, "request", None)
        if request is not None:
            path = getattr(request, "path", "") or path
        query = parse_qs(urlparse(path).query)
        return token in query.get("access_token", [])

    @staticmethod
    def _header(ws: Any, key: str) -> str | None:
        request = getattr(ws, "request", None)
        if request is not None:
            try:
                return request.headers.get(key)
            except Exception:
                pass
        headers = getattr(ws, "request_headers", None)
        if headers is not None:
            try:
                return headers.get(key)
            except Exception:
                pass
        return None

    # ------------------------------------------------------------------- common

    async def _read_loop(self, ws: Any) -> None:
        async for raw in ws:
            await self._handle_raw(raw)

    async def _hello(self) -> None:
        try:
            info = await self.call("get_login_info", {}, timeout=8)
        except OneBotError as exc:
            log.warning("获取登录信息失败：%s", exc)
            return
        user_id = info.get("user_id")
        if user_id:
            self.self_id = str(user_id)
        log.info("机器人账号：%s(%s)", info.get("nickname") or "?", self.self_id or "?")
        if self.login_lost:
            self.login_lost = False
            log.info("QQ 登录已恢复，继续收发消息")
        if self._muted_until:
            self._muted_until = 0.0
            log.info("登录恢复，解除之前的发送冷却")
        flag = Path(__file__).resolve().parent.parent / "data" / "qq_login_needed.flag"
        flag.unlink(missing_ok=True)

    async def _handle_raw(self, raw: Any) -> None:
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return
        if not isinstance(data, dict):
            return

        echo = data.get("echo")
        if echo is not None and echo in self._pending:
            future = self._pending[echo]
            if not future.done():
                future.set_result(data)
            return

        post_type = data.get("post_type")
        if post_type == "meta_event":
            if data.get("meta_event_type") == "lifecycle":
                log.info("NapCat 生命周期事件：%s", data.get("sub_type"))
            return
        if post_type != "message":
            return

        message = parse_message_event(data)
        if message is None:
            return
        if not self.self_id:
            self.self_id = str(data.get("self_id") or "") or None

        task = asyncio.create_task(self._dispatch(message))
        task.add_done_callback(self._log_task_error)

    async def _dispatch(self, message: IncomingMessage) -> None:
        try:
            await self.on_message(message)
        except Exception:
            log.exception("处理消息事件失败")

    @staticmethod
    def _log_task_error(task: asyncio.Task) -> None:
        try:
            exc = task.exception()
        except asyncio.CancelledError:
            return
        if exc is not None:
            log.error("消息任务异常：%s", exc)

    def _fail_pending(self, reason: str) -> None:
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(OneBotError(reason))
        self._pending.clear()

    @staticmethod
    async def _close_ws(ws: Any = None) -> None:
        if ws is None:
            return
        try:
            await ws.close()
        except Exception:
            pass
