from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator

log = logging.getLogger("tokens")

# 默认所有调用算聊天/普通使用；只有日程活动里会临时切到 "life"
bucket_var: ContextVar[str] = ContextVar("token_bucket", default="chat")

_usage_callback: Callable[[str, int, int, str], None] | None = None


def set_usage_callback(
    callback: Callable[[str, int, int, str], None] | None,
) -> None:
    global _usage_callback
    _usage_callback = callback


@contextmanager
def usage_bucket(name: str) -> Iterator[None]:
    token = bucket_var.set(name)
    try:
        yield
    finally:
        bucket_var.reset(token)


def record_usage(prompt: int, completion: int, model: str = "") -> None:
    prompt = max(0, int(prompt or 0))
    completion = max(0, int(completion or 0))
    if prompt + completion <= 0 or _usage_callback is None:
        return
    try:
        _usage_callback(bucket_var.get(), prompt, completion, model)
    except Exception:
        log.exception("记录 token 用量失败")
