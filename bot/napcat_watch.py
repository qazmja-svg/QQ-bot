"""NapCat 看护：同步登录二维码；NapCat 真挂了就用快速登录重新拉起。"""

from __future__ import annotations

import asyncio
import logging
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Callable

log = logging.getLogger("napcat")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

QR_GLOB = "NapCat/*/versions/*/resources/app/napcat/cache/qrcode.png"
BAT_GLOB = "NapCat/*/napcat.quick.bat"


def _port_open(port: int, host: str = "127.0.0.1", timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def latest_qr(root: Path) -> Path | None:
    items = sorted(
        root.glob(QR_GLOB),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    return items[0] if items else None


def _napcat_process() -> bool:
    """NapCat 启动器进程还在不在（避免重复拉起导致两个 QQ 互相踢）。"""
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq NapCatWinBootMain.exe"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=NO_WINDOW,
        ).stdout
    except Exception:
        return False
    return "NapCatWinBootMain" in out


def _napcat_bat(root: Path) -> Path | None:
    items = sorted(
        root.glob(BAT_GLOB),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for bat in items:
        if (bat.parent / "NapCatWinBootMain.exe").exists():
            return bat
    return items[0] if items else None


def kill_napcat(root: Path) -> int:
    """只杀 NapCat 目录下的 QQ 进程，不碰用户自己装的 QQ。"""
    pattern = str(root / "NapCat") + "*"
    safe = pattern.replace("'", "''")
    script = (
        "Get-CimInstance Win32_Process | Where-Object {"
        " ($_.Name -eq 'QQ.exe' -or $_.Name -eq 'NapCatWinBootMain.exe')"
        " -and $_.ExecutablePath -like '" + safe + "' } | ForEach-Object {"
        " Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue;"
        " $_.ProcessId }"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-Command", script],
            capture_output=True,
            text=True,
            timeout=25,
            creationflags=NO_WINDOW,
        ).stdout
    except Exception:
        log.exception("清理 NapCat 进程失败")
        return 0
    return len([line for line in out.splitlines() if line.strip().isdigit()])


def launch(root: Path) -> bool:
    bat = _napcat_bat(root)
    if bat is None:
        return False
    lock = root / "data" / "napcat_launch.lock"
    try:
        last = lock.stat().st_mtime
    except OSError:
        last = 0.0
    if time.time() - last < 45:
        # 锁还在，但没有任何 NapCat 进程/端口：说明上次没起来，别让锁把后续点击全挡住
        if not _napcat_process() and not _port_open(6099) and not _port_open(3001):
            log.info("上次启动没留下进程，忽略启动锁重试")
        else:
            log.info("刚拉起过 NapCat，跳过重复启动")
            return False
    try:
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(str(time.time()), encoding="utf-8")
    except OSError:
        pass
    # 6099 不通但启动器还活着，多半是残留实例，先清掉再起，避免两个 QQ 互踢
    if not _port_open(6099) and _napcat_process():
        killed = kill_napcat(root)
        if killed:
            log.warning("启动前清掉 %d 个残留 NapCat 进程", killed)
            time.sleep(2)
    subprocess.Popen(
        ["cmd", "/c", str(bat)],
        cwd=str(bat.parent),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return True


def sync_qr(root: Path) -> bool:
    """把 NapCat 最新二维码复制到 data/qrcode.png。"""
    qr = latest_qr(root)
    if qr is None:
        return False
    target = root / "data" / "qrcode.png"
    try:
        if target.exists() and target.stat().st_mtime >= qr.stat().st_mtime:
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(qr, target)
    except OSError:
        return False
    return True


async def watch(
    root: Path, connected: Callable[[], bool], interval: float = 20.0
) -> None:
    down_since = 0.0
    last_launch = 0.0
    while True:
        await asyncio.sleep(interval)
        try:
            if connected():
                down_since = 0.0
                continue
            now = time.time()
            if not down_since:
                down_since = now
            if sync_qr(root):
                log.info("NapCat 等待扫码，二维码已同步到 data/qrcode.png")
            # 6099 是 NapCat 自己的 WebUI：它还在，说明只是在等扫码，别去打断
            if (
                now - down_since > 300
                and now - last_launch > 900
                and not _port_open(6099)
                and not _napcat_process()
            ):
                last_launch = now
                log.warning("NapCat 没在运行，先清残留进程，再用快速登录拉起")
                killed = kill_napcat(root)
                if killed:
                    log.info("清掉 %d 个残留的 NapCat 进程", killed)
                launch(root)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("NapCat 看护出错")
