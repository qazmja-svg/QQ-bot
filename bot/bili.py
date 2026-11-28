from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from .config import Config

BASE = "https://www.bilibili.com"
STATE_NAME = "bili_login.state"
LOGIN_SECONDS = 300


def marker_path(cfg: Config) -> Path:
    return cfg.db_path.parent / "bilibili_login.ok"


def state_path(cfg: Config) -> Path:
    return cfg.db_path.parent / STATE_NAME


def read_state(cfg: Config) -> dict[str, Any]:
    try:
        data = json.loads(state_path(cfg).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_state(cfg: Config, state: str, text: str = "") -> None:
    try:
        state_path(cfg).write_text(
            json.dumps(
                {"state": state, "text": text, "at": time.strftime("%H:%M:%S")},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass


def _profile_dir(cfg: Config) -> Path:
    profile = Path(cfg.browser.user_data_dir or "data/browser_profile")
    if not profile.is_absolute():
        profile = cfg.root / profile
    profile.mkdir(parents=True, exist_ok=True)
    return profile


async def _launch(playwright: Any, cfg: Config) -> Any:
    kwargs: dict[str, Any] = {
        "headless": False,
        "viewport": {"width": 1280, "height": 800},
        "locale": "zh-CN",
        "timezone_id": "Asia/Shanghai",
    }
    if cfg.browser.channel:
        kwargs["channel"] = cfg.browser.channel
    return await playwright.chromium.launch_persistent_context(
        str(_profile_dir(cfg)), **kwargs
    )


async def _stop_bot() -> bool:
    import botctl

    return await asyncio.to_thread(botctl.stop) == 0


async def _start_bot() -> None:
    import botctl

    await asyncio.to_thread(botctl.start)


async def login_flow(cfg: Config) -> bool:
    """弹一个可见的浏览器让用户扫码；扫到就保存登录态，然后把 Bot 拉回来。

    浏览器配置同一份，Bot 在跑的时候会占着，所以必要时先停 Bot。
    """
    from playwright.async_api import async_playwright

    _write_state(cfg, "starting", "正在打开浏览器…")
    stopped = False
    playwright = await async_playwright().start()
    context = None
    try:
        try:
            context = await _launch(playwright, cfg)
        except Exception:
            _write_state(cfg, "starting", "先停一下 Bot，再打开浏览器…")
            stopped = await _stop_bot()
            await asyncio.sleep(3)
            context = await _launch(playwright, cfg)
        pages = getattr(context, "pages", [])
        page = pages[0] if pages else await context.new_page()
        await page.goto(f"{BASE}/", wait_until="domcontentloaded")
        _write_state(cfg, "waiting", "在打开的窗口里扫码登录 B 站")
        print("已打开 B 站，请扫码登录。", flush=True)
        deadline = time.time() + LOGIN_SECONDS
        ok = False
        while time.time() < deadline:
            cookies = await context.cookies([BASE])
            values = {str(c.get("name")): str(c.get("value")) for c in cookies}
            if values.get("SESSDATA"):
                ok = True
                break
            await asyncio.sleep(2)
        if ok:
            marker_path(cfg).write_text(
                time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8"
            )
            _write_state(cfg, "ok", "登录成功")
            print("登录成功，已保存。", flush=True)
        else:
            marker_path(cfg).unlink(missing_ok=True)
            _write_state(cfg, "fail", "等了五分钟没扫到，重试一次")
            print("没检测到登录，可能没扫码。", flush=True)
        await asyncio.sleep(2)
        return ok
    except Exception as exc:
        _write_state(cfg, "fail", f"打开浏览器失败：{exc}")
        print(f"登录失败：{exc}", flush=True)
        return False
    finally:
        if context is not None:
            try:
                await context.close()
            except Exception:
                pass
        await playwright.stop()
        if stopped:
            await _start_bot()
