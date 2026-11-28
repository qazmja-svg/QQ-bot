from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PID_FILE = DATA / "bot.pid"
STOP_FLAG = DATA / "stop.flag"
LOG_FILE = DATA / "bot.log"
CONSOLE_LOG = DATA / "console.log"
DASHBOARD_PORT = 8848
DASHBOARD_PID = DATA / "dashboard.pid"
DASHBOARD_LOG = DATA / "dashboard.log"


def _read_pid() -> int | None:
    try:
        return int(PID_FILE.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    process_query_limited_information = 0x1000
    still_active = 259
    handle = ctypes.windll.kernel32.OpenProcess(
        process_query_limited_information, False, pid
    )
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == still_active
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def _tail(path: Path, lines: int = 8) -> list[str]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            return [line.rstrip("\n") for line in deque(fh, maxlen=lines)]
    except OSError:
        return []


def _cfg():
    from bot.config import load_config

    return load_config()


def _ws_port(cfg) -> int:
    if cfg.qq.mode == "reverse":
        return cfg.qq.listen_port
    parsed = urlparse(cfg.qq.ws_url)
    return parsed.port or 3001


def start() -> int:
    cfg = _cfg()
    pid = _read_pid()
    if pid and _alive(pid):
        print(f"Bot 已经在后台运行（PID {pid}）。")
        print("查看状态：python botctl.py status")
        return 0

    if not cfg.deepseek.api_key:
        print("还没配置 DeepSeek API Key，后台启动会立刻退出。")
        print("请先填 config.toml 的 [deepseek] api_key，或设置 DEEPSEEK_API_KEY。")
        return 2

    DATA.mkdir(parents=True, exist_ok=True)
    STOP_FLAG.unlink(missing_ok=True)

    python = Path(sys.executable)
    pythonw = python.with_name("pythonw.exe")
    exe = pythonw if pythonw.exists() else python
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW

    console = CONSOLE_LOG.open("ab")
    try:
        proc = subprocess.Popen(
            [str(exe), str(ROOT / "run.py")],
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=console,
            stderr=console,
            close_fds=True,
            creationflags=flags,
        )
    finally:
        console.close()

    PID_FILE.write_text(str(proc.pid), encoding="utf-8")
    time.sleep(2.5)
    if not _alive(proc.pid):
        print("启动失败，最近的控制台输出：")
        for line in _tail(CONSOLE_LOG, 15):
            print("  " + line)
        PID_FILE.unlink(missing_ok=True)
        return 1

    ws_port = _ws_port(cfg)
    print(f"已在后台启动（PID {proc.pid}）。")
    print(f"  OneBot 端口：{ws_port}（{'已监听' if _port_open(ws_port) else '还没监听，等 NapCat 登录'}）")
    print(f"  日志：{LOG_FILE}")
    print("  状态：python botctl.py status")
    print("  停止：python botctl.py stop")
    return 0


def stop() -> int:
    pid = _read_pid()
    if not pid:
        print("没有找到 Bot 的 PID，可能没有用后台模式启动过。")
        return 0
    if not _alive(pid):
        print("Bot 已经停止。")
        PID_FILE.unlink(missing_ok=True)
        STOP_FLAG.unlink(missing_ok=True)
        return 0

    DATA.mkdir(parents=True, exist_ok=True)
    STOP_FLAG.write_text("stop", encoding="utf-8")
    print("正在通知 Bot 优雅退出…")
    for _ in range(60):
        if not _alive(pid):
            break
        time.sleep(0.25)

    if _alive(pid):
        print("等待超时，强制结束进程。")
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
        )
        time.sleep(0.5)

    STOP_FLAG.unlink(missing_ok=True)
    PID_FILE.unlink(missing_ok=True)
    print("Bot 已停止。")
    return 0


def say_cmd(args: list[str]) -> int:
    from bot.groupbook import GroupBook

    if len(args) < 2:
        print("用法：botctl.py say 群名/群号 内容")
        return 1
    cfg = _cfg()
    book = GroupBook(cfg.root)
    target = args[0]
    text = " ".join(args[1:]).strip()
    gid, error = book.resolve(target)
    if gid is None:
        print(error)
        return 1
    path = DATA / "outbox.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {"scope": f"group:{gid}", "text": text},
                ensure_ascii=False,
            )
            + chr(10)
        )
    print(f"已排入：{book.label(gid)}")
    return 0


def groups_cmd(args: list[str]) -> int:
    from bot.groupbook import GroupBook

    cfg = _cfg()
    book = GroupBook(cfg.root)
    action = (args[0] if args else "list").lower()
    if action in {"set", "alias"} and len(args) >= 3:
        gid, value = args[1], args[2]
        ok = (
            book.set_name(gid, value)
            if action == "set"
            else book.add_alias(gid, value)
        )
        print("已更新。" if ok else "没变化，检查群号和名称。")
        return 0

    known: set[str] = set()
    if cfg.db_path.exists():
        conn = sqlite3.connect(str(cfg.db_path), timeout=3)
        try:
            for row in conn.execute(
                "SELECT DISTINCT scope FROM messages WHERE scope LIKE 'group:%'"
            ):
                known.add(str(row[0]).partition(":")[2])
        finally:
            conn.close()
    known.update(book.data.keys())
    if not known:
        print("还没有群记录。")
        return 0
    for gid in sorted(known):
        item = book.data.get(gid) or {}
        name = str(item.get("name") or "").strip() or "（未命名）"
        aliases = "、".join(item.get("aliases") or [])
        print(f"{gid}  {name}" + (f"  别名：{aliases}" if aliases else ""))
    print("用法：botctl.py groups set 群号 群名 / groups alias 群号 别名")
    return 0


def signals_cmd(args: list[str]) -> int:
    from bot.lexicon import KINDS, SignalBook

    cfg = _cfg()
    book = SignalBook(cfg.root)
    action = (args[0] if args else "list").lower()
    if action in {"add", "remove"} and len(args) >= 3:
        kind = args[1].lower()
        if kind not in KINDS:
            print("类型只能是 playful 或 serious")
            return 1
        text = args[2]
        ok = (
            book.add(kind, text, "manual")
            if action == "add"
            else book.remove(kind, text)
        )
        print(("已加入：" if action == "add" else "已移除：") + text if ok else "没变化")
        return 0
    for kind, label in (("playful", "玩笑信号"), ("serious", "认真/生气信号")):
        words = book.words(kind)
        print(f"{label}：{len(words)} 个")
        print("  " + "、".join(words[:50]))
    print("用法：botctl.py signals [add|remove] [playful|serious] 词")
    return 0


def scenes_cmd(args: list[str]) -> int:
    from bot.scenes import SCENE_LABELS, SCENES, SceneNotes

    cfg = _cfg()
    sc = SceneNotes(cfg.root)
    for scene in SCENES:
        notes = sc.notes(scene, 20)
        print(f"{SCENE_LABELS.get(scene, scene)}：{len(notes)} 条")
        for note in notes:
            print(f"  - {note}")
    return 0


def skill_cmd(args: list[str]) -> int:
    skill_dir = DATA / "skills"
    files = sorted(skill_dir.glob("skill_*.json")) if skill_dir.exists() else []
    if not args or args[0] in {"list", "ls"}:
        if not files:
            print("技能库还是空的：等她自动课程练成第一个技能。")
            return 0
        for path in files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            state = "启用" if data.get("enabled", True) else "停用"
            print(
                f"{data.get('id')}  [{state}]  成功 {data.get('success_count', 0)}"
                f" / 失败 {data.get('fail_count', 0)}  {data.get('goal', '')[:60]}"
            )
        return 0
    action = args[0]
    if action == "practice":
        skill_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, str] = {}
        if len(args) >= 2:
            payload["skill_id"] = args[1]
        if len(args) >= 3:
            payload["topic"] = args[2]
        (skill_dir / "practice_now.flag").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        print("已排入自动课程，一分钟内开始练一次。")
        return 0
    if action in {"enable", "disable"} and len(args) >= 2:
        target = args[1]
        for path in files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if data.get("id") == target or path.stem == target:
                data["enabled"] = action == "enable"
                path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(f"{data.get('id')} 已{'启用' if data['enabled'] else '停用'}")
                return 0
        print("没找到这个技能")
        return 1
    print("用法：botctl.py skill [list | practice [id] [topic] | enable <id> | disable <id>]")
    return 1


def status() -> int:
    cfg = _cfg()
    pid = _read_pid()
    running = bool(pid and _alive(pid))
    ws_port = _ws_port(cfg)

    print("=" * 52)
    print(f"  {cfg.persona.name} · 运行状态")
    print("=" * 52)
    print(f"Bot 进程：{'运行中（PID ' + str(pid) + '）' if running else '未运行'}")
    print(f"DeepSeek Key：{'已配置' if cfg.deepseek.api_key else '未配置'}")
    print(
        "读图："
        + (
            f"开启（{cfg.vision.model}）"
            if cfg.vision.enabled
            else "关闭"
        )
    )
    print(
        "浏览器："
        + (
            f"开启（{cfg.browser.channel or 'chromium'}）"
            if cfg.browser.enabled
            else "关闭"
        )
    )
    print(
        "看视频："
        + (
            f"开启（每 {cfg.video.interval_seconds}s 抽帧，最多 {cfg.video.max_frames} 帧）"
            if cfg.video.enabled and cfg.vision.enabled
            else "关闭"
        )
    )
    print(
        "绘图："
        + (
            f"开启（{cfg.draw.provider}/{cfg.draw.model}）"
            if cfg.draw.enabled
            else "关闭"
        )
    )
    print(
        "手绘："
        + ("开启（PIL 子进程）" if cfg.pydraw.enabled else "关闭")
    )
    print(
        "听语音："
        + (
            f"开启（faster-whisper/{cfg.audio.model}）"
            if cfg.audio.enabled
            else "关闭"
        )
    )
    print(f"NapCat WebUI（6099）：{'可访问' if _port_open(6099) else '未监听'}")
    print(f"OneBot（{ws_port}）：{'可连接' if _port_open(ws_port) else '未监听'}")
    print(
        f"看板：http://127.0.0.1:{DASHBOARD_PORT}/"
        f"（{'运行中' if _port_open(DASHBOARD_PORT) else '未启动，python botctl.py dashboard'}）"
    )
    marker = DATA / "tieba_login.ok"
    print(
        "贴吧："
        + ("开启 · 已登录" if marker.exists() else "开启 · 未登录")
        + f" · 每天最多 {cfg.tieba.daily_limit} 条"
        if cfg.tieba.enabled
        else "贴吧：关闭"
    )

    today = time.strftime("%Y-%m-%d")
    life_spent = 0
    qzone_count = 0
    pending_tasks = 0
    try:
        if cfg.db_path.exists():
            conn = sqlite3.connect(str(cfg.db_path), timeout=2)
            try:
                def count(table: str) -> int:
                    row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
                    return int(row[0]) if row else 0

                print(f"记忆库：{count('memories')} 条记忆 / {count('users')} 个联系人 / {count('messages')} 条聊天")
                try:
                    rows = conn.execute(
                        "SELECT kind, COUNT(*) FROM profiles GROUP BY kind"
                    ).fetchall()
                    counts = {str(row[0]): int(row[1]) for row in rows}
                except sqlite3.Error:
                    counts = {}
                print(
                    f"画像：{counts.get('user', 0)} 人 · {counts.get('group', 0)} 个群"
                )
                row = conn.execute(
                    "SELECT value FROM kv WHERE key = ?",
                    (f"life_tokens:{today}",),
                ).fetchone()
                if row:
                    life_spent = int(row[0])
                row = conn.execute(
                    "SELECT value FROM kv WHERE key = ?",
                    (f"qzone_count:{today}",),
                ).fetchone()
                if row:
                    qzone_count = int(row[0])
                row = conn.execute(
                    "SELECT value FROM kv WHERE key = 'promises'"
                ).fetchone()
                if row:
                    try:
                        parsed = json.loads(row[0] or "[]")
                    except (TypeError, json.JSONDecodeError):
                        parsed = []
                    if isinstance(parsed, list):
                        pending_tasks = len(
                            [item for item in parsed if isinstance(item, dict)]
                        )
            finally:
                conn.close()
    except (sqlite3.Error, ValueError) as exc:
        print(f"记忆库：读取失败（{exc}）")
    print(
        f"待办：{pending_tasks} 条"
        + ("（python botctl.py tasks 看详情）" if pending_tasks else "")
    )

    try:
        if cfg.db_path.exists():
            conn = sqlite3.connect(str(cfg.db_path), timeout=2)
            try:
                row = conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(accepted), 0), MAX(created_at)"
                    " FROM trials WHERE domain = '2048'"
                ).fetchone()
            finally:
                conn.close()
            if row and int(row[0]):
                last_at = (
                    time.strftime("%m-%d %H:%M", time.localtime(float(row[2])))
                    if row[2]
                    else "—"
                )
                print(
                    f"2048 实验：{int(row[0])} 次，采纳 {int(row[1])} 次，最近 {last_at}"
                )
            conn = sqlite3.connect(str(cfg.db_path), timeout=2)
            try:
                row = conn.execute(
                    "SELECT COUNT(*),"
                    " COALESCE(SUM(CASE WHEN response_ts IS NOT NULL THEN 1 ELSE 0 END), 0)"
                    " FROM proactive_log WHERE kind = 'initiative' AND ts >= ?",
                    (time.time() - 7 * 86400,),
                ).fetchone()
            finally:
                conn.close()
            if row and int(row[0]):
                total, hit = int(row[0]), int(row[1])
                print(
                    f"主动消息：近 7 天发 {total} 条，接住 {hit} 条"
                    f"（{hit / total:.0%}）"
                )
    except sqlite3.Error:
        pass

    skill_dir = DATA / "skills"
    skill_files = list(skill_dir.glob("skill_*.json")) if skill_dir.exists() else []
    enabled_count = 0
    for path in skill_files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("enabled", True):
            enabled_count += 1
    if skill_files:
        last_result = ""
        try:
            conn = sqlite3.connect(str(cfg.db_path), timeout=2)
            try:
                row = conn.execute(
                    "SELECT value FROM kv WHERE key = 'curriculum_last_result'"
                ).fetchone()
            finally:
                conn.close()
            if row:
                last_result = str(row[0])
        except sqlite3.Error:
            pass
        print(
            f"技能库：{len(skill_files)} 个（启用 {enabled_count} 个）"
            + (f"；上次练习：{last_result[:70]}" if last_result else "")
        )

    try:
        from bot.persona import Persona

        persona = Persona.load(cfg.persona, cfg.persona_path)
        print(f"人格：{persona.name} · {persona.mood_label()}")
        print(
            "性格："
            + " · ".join(f"{key} {value:.2f}" for key, value in persona.traits.items())
        )
        print(
            "情绪："
            + " · ".join(
                f"{key} {persona.mood[key]:.2f}"
                for key in ("valence", "irritation", "energy")
            )
        )
        if persona.interests:
            top = sorted(
                persona.interests.items(), key=lambda item: item[1], reverse=True
            )[:6]
            print("兴趣：" + " · ".join(f"{topic} {weight:.2f}" for topic, weight in top))
        if persona.interest_keywords:
            pairs = []
            for topic, weight in sorted(
                persona.interests.items(), key=lambda item: item[1], reverse=True
            ):
                words = persona.interest_keywords.get(topic)
                if words:
                    pairs.append(f"{topic}→{'/'.join(words[:3])}")
                if len(pairs) >= 4:
                    break
            if pairs:
                print("关联词：" + " · ".join(pairs))
        print(f"说话习惯：{len(persona.style_notes)} 条")
    except Exception as exc:
        print(f"人格：读取失败（{exc}）")

    try:
        if cfg.life.enabled:
            plan_path = cfg.root / "data" / "life" / "plans" / f"{today}.json"
            if plan_path.exists():
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                items = plan.get("items") or []
                summary = "；".join(
                    f"{item.get('time')} {item.get('title')}"
                    f"{'[完成]' if item.get('done') else ''}"
                    for item in items
                )
                print("今天日程：" + (summary[:300] or "（空）"))
            else:
                print("今天日程：还没排")
            print(
                f"自主 token：{life_spent}/{cfg.life.daily_token_budget}"
            )
        else:
            print("日程：关闭")
    except Exception as exc:
        print(f"日程：读取失败（{exc}）")

    try:
        if cfg.social.enabled:
            print(
                f"QQ空间：今天 {qzone_count}/{cfg.social.qzone_daily_limit}"
            )
            if cfg.social.auto_avatar:
                avatar_dir = Path(cfg.social.avatar_dir)
                if not avatar_dir.is_absolute():
                    avatar_dir = cfg.root / avatar_dir
                candidates = 0
                if avatar_dir.exists():
                    candidates = sum(
                        1
                        for path in avatar_dir.iterdir()
                        if path.is_file()
                        and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
                    )
                print(
                    f"头像：候选 {candidates} 张，每 {cfg.social.avatar_interval_days} 天"
                )
            else:
                print("头像：关闭")
        else:
            print("QQ空间/头像：关闭")
    except Exception as exc:
        print(f"社交：读取失败（{exc}）")

    try:
        sticker_dir = cfg.root / "data" / "stickers"
        count = 0
        if sticker_dir.exists():
            count = sum(
                1
                for path in sticker_dir.iterdir()
                if path.is_file()
                and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp"}
            )
        print(f"表情包：{count} 张")
    except Exception as exc:
        print(f"表情包：读取失败（{exc}）")

    lines = _tail(LOG_FILE, 6)
    if lines:
        print("-" * 52)
        for line in lines:
            print("  " + line)
    print("=" * 52)
    return 0 if running else 1


def logs(count: int) -> int:
    lines = _tail(LOG_FILE, count)
    if not lines:
        lines = _tail(CONSOLE_LOG, count)
    if not lines:
        print("还没有日志。")
        return 1
    for line in lines:
        print(line)
    return 0


def restart() -> int:
    stop()
    time.sleep(1.0)
    return start()


def dashboard(args: list[str] | None = None) -> int:
    import webbrowser

    action = (args or ["start"])[0]
    url = f"http://127.0.0.1:{DASHBOARD_PORT}/"
    try:
        pid = int(DASHBOARD_PID.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        pid = 0

    if action == "stop":
        if pid and _alive(pid):
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/F"],
                capture_output=True,
                check=False,
            )
            print("看板已停止。")
        else:
            print("看板没在运行。")
        DASHBOARD_PID.unlink(missing_ok=True)
        return 0
    if action == "status":
        running = _port_open(DASHBOARD_PORT)
        print(f"看板：{url}（{'运行中' if running else '没启动'}）")
        return 0

    if _port_open(DASHBOARD_PORT):
        print(f"看板已经在跑：{url}")
        webbrowser.open(url)
        return 0

    DATA.mkdir(parents=True, exist_ok=True)
    python = Path(sys.executable)
    pythonw = python.with_name("pythonw.exe")
    exe = pythonw if pythonw.exists() else python
    flags = 0
    if os.name == "nt":
        flags = (
            subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NO_WINDOW
        )
    log = DASHBOARD_LOG.open("ab")
    try:
        proc = subprocess.Popen(
            [str(exe), str(ROOT / "dashboard.py"), "--port", str(DASHBOARD_PORT)],
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            close_fds=True,
            creationflags=flags,
        )
    finally:
        log.close()
    DASHBOARD_PID.write_text(str(proc.pid), encoding="utf-8")
    for _ in range(20):
        if _port_open(DASHBOARD_PORT):
            break
        time.sleep(0.2)
    if not _port_open(DASHBOARD_PORT):
        print("看板没起来，最近输出：")
        for line in _tail(DASHBOARD_LOG, 12):
            print("  " + line)
        DASHBOARD_PID.unlink(missing_ok=True)
        return 1
    print(f"看板已启动：{url}（PID {proc.pid}）")
    print("停掉：python botctl.py dashboard stop")
    webbrowser.open(url)
    return 0


def budget(args: list[str] | None = None) -> int:
    cfg = _cfg()
    action = (args or ["status"])[0]
    from bot.memory import MemoryStore

    store = MemoryStore(cfg.db_path)
    today = time.strftime("%Y-%m-%d")
    key = f"life_tokens:{today}"
    try:
        if action == "reset":
            store.set_kv(key, "0")
            print(f"今天（{today}）的自主 token 已清零。")
            print("游戏如果还是暂停，运行 python botctl.py game resume")
            return 0
        spent = int(store.get_kv(key, "0") or 0)
        print(f"今天（{today}）自主 token：{spent} / {cfg.life.daily_token_budget}")
        print("清零：python botctl.py budget reset")
        return 0
    finally:
        store.close()


def game(args: list[str] | None = None) -> int:
    cfg = _cfg()
    action = (args or ["status"])[0]
    folder = cfg.root / "data" / "games"

    if action == "stop":
        from bot.memory import MemoryStore

        store = MemoryStore(cfg.db_path)
        try:
            store.set_kv("game_stop", "1")
        finally:
            store.close()
        print("已叫她停下；当前这一轮做完就会停。")
        return 0

    notes = []
    files: list[Path] = []
    try:
        files = sorted(
            folder.glob("game_*.json"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        for path in files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict):
                notes.append(data)
    except OSError:
        pass
    if not notes:
        print("她还没开始玩网页解谜。")
        print("私聊跟她说：继续玩沂河往事，玩到通关")
        return 0

    note = notes[0]
    if action == "start":
        from bot.memory import MemoryStore

        store = MemoryStore(cfg.db_path)
        try:
            store.set_kv("game_start_pending", "1")
            store.set_kv("game_stop", "0")
        finally:
            store.close()
        print(f"已让她开一局《{cfg.game.title}》；重启 Bot 会立刻开始。")
        return 0
    if action == "resume":
        from bot.memory import MemoryStore

        note["status"] = "playing"
        try:
            files[0].write_text(
                json.dumps(note, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            print(f"写游戏笔记失败：{exc}")
            return 1
        store = MemoryStore(cfg.db_path)
        try:
            store.set_kv("game_stop", "0")
        finally:
            store.close()
        print("已标记为继续；最多 2 分钟内她会自己接着玩。")
        print("想立刻开始就重启 Bot：python botctl.py restart")
        return 0
    if action == "clues":
        clues = note.get("clues") or []
        if not clues:
            print("还没有记下线索。")
            return 0
        for item in clues:
            print(f"- {item}")
        return 0
    labels = {
        "playing": "在玩",
        "paused": "暂停",
        "done": "通关",
        "idle": "还没开始",
    }
    status = labels.get(str(note.get("status")), str(note.get("status")))
    print("=" * 52)
    print(f"  {note.get('title') or '网页解谜'} · {status}")
    print("=" * 52)
    print(f"轮数：{int(note.get('turns') or 0)}")
    print(f"进度：{note.get('progress') or '（还没记）'}")
    updated = float(note.get("updated") or 0)
    if updated:
        print(f"最后更新：{time.strftime('%m-%d %H:%M:%S', time.localtime(updated))}")
    print(f"当前页面：{note.get('last_url') or '（还没记录）'}")
    print(f"上一动作：{note.get('last_action') or '（无）'}")
    clues = note.get("clues") or []
    if clues:
        print("\n线索：")
        for item in clues[-10:]:
            print(f"- {item}")
    tried = note.get("tried") or []
    if tried:
        print("\n搜过的词：" + "、".join(tried[-20:]))
    failed = note.get("failed") or []
    if failed:
        print("\n卡住/重复过：")
        for item in failed[-5:]:
            print(f"- {item}")
    print("\n看全部线索：python botctl.py game clues")
    print("看板：http://127.0.0.1:8848/")
    return 0


def tieba(args: list[str] | None = None, dry: bool = False) -> int:
    cfg = _cfg()
    action = (args or ["status"])[0]
    marker = cfg.db_path.parent / "tieba_login.ok"

    if action == "status":
        limit = cfg.tieba.daily_limit
        count = 0
        try:
            from bot.memory import MemoryStore

            store = MemoryStore(cfg.db_path)
            try:
                count = int(
                    store.get_kv(
                        f"tieba_count:{time.strftime('%Y-%m-%d')}", "0"
                    )
                    or 0
                )
            finally:
                store.close()
        except Exception:
            pass
        print("贴吧： " + ("开启" if cfg.tieba.enabled else "关闭"))
        print("吧： " + ("、".join(cfg.tieba.forums) or "（没填）"))
        print(
            "登录态： "
            + ("已登录" if marker.exists() else "未登录（python botctl.py tieba login）")
        )
        print(f"今天已回：{count}/{limit} 条")
        print("试运行：python botctl.py tieba run --dry")
        return 0

    pid = _read_pid()
    running = bool(pid and _alive(pid))
    if running:
        print(f"Bot 正在运行（PID {pid}），贴吧的浏览器配置会被占用。")
        print("先停掉再操作：python botctl.py stop")
        print("做完后再：python botctl.py start")
        return 1

    if action == "login":
        import asyncio

        from bot.tieba import interactive_login

        try:
            ok = asyncio.run(interactive_login(cfg))
        except Exception as exc:
            print(f"登录取失败：{exc}")
            return 1
        return 0 if ok else 1

    if action == "run":
        return _tieba_run(cfg, dry=dry)

    print("用法：python botctl.py tieba [status|login|run [--dry]]")
    return 1


def _tieba_run(cfg, dry: bool) -> int:
    import asyncio

    from bot.browser import BrowserAgent
    from bot.llm import DeepSeekClient
    from bot.memory import MemoryStore
    from bot.persona import Persona
    from bot.tieba import TiebaAgent
    from bot.tokens import set_usage_callback, usage_bucket
    from bot.vision import VisionReader

    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)

    def record(bucket: str, prompt: int, completion: int, model: str) -> None:
        if bucket != "life":
            return
        total = prompt + completion
        if total > 0:
            store.bump_kv(
                f"life_tokens:{time.strftime('%Y-%m-%d')}", total
            )

    set_usage_callback(record)
    persona = Persona.load(cfg.persona, cfg.persona_path)
    llm = DeepSeekClient(cfg.deepseek)
    vision = VisionReader(cfg) if cfg.vision.enabled else None
    browser = BrowserAgent(cfg, llm, vision=vision) if cfg.browser.enabled else None
    agent = TiebaAgent(cfg, store, persona, llm, browser)

    async def run() -> str:
        try:
            with usage_bucket("life"):
                return await agent.run(dry_run=dry)
        finally:
            if browser is not None:
                await browser.close()
            if vision is not None:
                await vision.close()
            await llm.close()

    try:
        text = asyncio.run(run())
    except Exception as exc:
        print(f"贴吧运行失败：{exc}")
        return 1
    finally:
        store.close()

    print(text or "（这次没回，可能没登录、没挑到帖子或今天到上限了）")
    return 0


def alias(args: list[str]) -> int:
    cfg = _cfg()
    if not cfg.db_path.exists():
        print("还没有数据库，先启动一次 Bot。")
        return 1
    from bot.memory import MemoryStore

    store = MemoryStore(cfg.db_path)
    try:
        if args and args[0] == "add" and len(args) >= 3:
            store.add_alias(args[1], args[2])
            print(f"已记住：{args[1]} = QQ {args[2]}")
            return 0
        rows = store.conn.execute(
            "SELECT alias, user_id FROM user_aliases ORDER BY alias"
        ).fetchall()
        if not rows:
            print("还没有联系人别名。用法：python botctl.py alias add 小明 123456")
            return 0
        for row in rows:
            print(f"{row['alias']} = QQ {row['user_id']}")
        return 0
    finally:
        store.close()


def tasks() -> int:
    cfg = _cfg()
    if not cfg.db_path.exists():
        print("还没有数据库，先启动一次 Bot。")
        return 1
    from bot.memory import MemoryStore

    store = MemoryStore(cfg.db_path)
    try:
        try:
            raw = json.loads(store.get_kv("promises", "[]") or "[]")
        except (TypeError, json.JSONDecodeError):
            raw = []
        items = [item for item in raw if isinstance(item, dict)]
    finally:
        store.close()
    commitments: list[sqlite3.Row] = []
    try:
        conn = sqlite3.connect(str(cfg.db_path), timeout=3)
        conn.row_factory = sqlite3.Row
        try:
            commitments = conn.execute(
                "SELECT * FROM commitments ORDER BY id DESC LIMIT 12"
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        commitments = []
    if not items and not commitments:
        print("她手上没有挂着的待办。")
        return 0
    print("=" * 52)
    print(f"  挂着的待办（{len(items)}）")
    print("=" * 52)
    for item in sorted(items, key=lambda x: float(x.get("due") or 0)):
        status = str(item.get("status") or "pending")
        scope = str(item.get("scope") or "")
        request = str(item.get("request") or "").replace("\n", " ")[:80]
        reply = str(item.get("reply") or "").replace("\n", " ")[:60]
        due = float(item.get("due") or 0)
        attempts = int(item.get("attempts") or 0)
        when = time.strftime("%m-%d %H:%M", time.localtime(due)) if due else "—"
        print(f"\n[{status}] {scope}")
        print(f"  请求：{request}")
        if reply:
            print(f"  当时回：{reply}")
        print(f"  已试 {attempts} 次 · 下次 {when}")
    if commitments:
        print()
        print("=" * 52)
        print(f"  可验证任务（{len(commitments)}）")
        print("=" * 52)
        for row in commitments:
            status = str(row["status"] or "")
            intent = str(row["intent"] or "")
            target = str(row["target"] or "").strip()[:80]
            instruction = str(row["instruction"] or "").replace(chr(10), " ")[:80]
            evidence = str(row["evidence"] or "")[:120]
            print()
            print(f"[{status}] {intent} · {target or instruction}")
            if evidence and evidence != "{}":
                print(f"  证据：{evidence}")
    return 0


def stickers() -> int:
    cfg = _cfg()
    index = cfg.root / "data" / "stickers" / "index.json"
    try:
        items = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        items = []
    if not isinstance(items, list) or not items:
        print("她还没记住表情包。收到或发出第一张后会自动记下来。")
        return 0
    print("=" * 52)
    print(f"  记住的表情包（{len(items)}）")
    print("=" * 52)
    for item in items[:100]:
        if not isinstance(item, dict):
            continue
        caption = str(item.get("caption") or item.get("file") or "未命名")
        emotion = str(item.get("emotion") or "")
        meaning = str(item.get("meaning") or "")
        seen = int(item.get("seen") or 0)
        print(f"\n- {caption}" + (f"（{emotion}）" if emotion else ""))
        if meaning:
            print(f"  意思：{meaning}")
        if seen:
            print(f"  见过：{seen} 次")
    return 0


def profiles() -> int:
    cfg = _cfg()
    if not cfg.db_path.exists():
        print("还没有数据库，先启动一次 Bot。")
        return 1
    conn = sqlite3.connect(str(cfg.db_path), timeout=5)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT subject, kind, summary, data, updated_at FROM profiles"
            " ORDER BY kind, updated_at DESC"
        ).fetchall()
    except sqlite3.Error:
        rows = []
    finally:
        conn.close()
    if not rows:
        print("她还没写过画像。聊一段时间、跑过反思之后会自动生成。")
        return 0

    for kind, label in (("group", "群画像"), ("user", "人物画像")):
        subset = [row for row in rows if row["kind"] == kind]
        if not subset:
            continue
        print("=" * 52)
        print(f"  {label}（{len(subset)}）")
        print("=" * 52)
        for row in subset:
            try:
                data = json.loads(row["data"] or "{}")
            except (TypeError, json.JSONDecodeError):
                data = {}
            updated = time.strftime(
                "%Y-%m-%d %H:%M", time.localtime(float(row["updated_at"] or 0))
            )
            print(f"\n[{row['subject']}] 更新于 {updated}")
            print(row["summary"] or "（还没有摘要）")
            for key, name in (
                ("likes", "喜欢"),
                ("dislikes", "反感"),
                ("share_topics", "会接的话题"),
            ):
                values = data.get(key)
                if isinstance(values, list) and values:
                    print(f"  {name}：" + "、".join(str(item) for item in values))
            tone = data.get("tone") or data.get("share_style")
            if tone:
                print(f"  说话风格：{tone}")
            if data.get("share_ok") is False:
                print("  随手分享：不太欢迎")
            if data.get("proactive_ok") is False:
                print("  主动找他：不太欢迎")
    return 0


def audit() -> int:
    """让她立刻回看自己说过的话，自己总结哪里像 AI。"""
    import asyncio

    from bot.llm import DeepSeekClient
    from bot.memory import MemoryStore
    from bot.persona import Persona
    from bot.styleaudit import StyleAuditor
    from bot.tokens import set_usage_callback
    from bot.util import clean_reply

    cfg = _cfg()
    pid = _read_pid()
    if pid and _alive(pid):
        print(f"Bot 正在运行（PID {pid}），人格文件在它内存里，现在审会被覆盖。")
        print("要立刻审：python botctl.py stop → python botctl.py audit → start")
        print("不着急的话，它自己每 6 小时会审一次。")
        return 1

    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)

    def record(bucket: str, prompt: int, completion: int, model: str) -> None:
        if bucket != "life":
            return
        total = prompt + completion
        if total > 0:
            store.bump_kv(f"life_tokens:{time.strftime('%Y-%m-%d')}", total)

    set_usage_callback(record)
    persona = Persona.load(cfg.persona, cfg.persona_path)
    llm = DeepSeekClient(cfg.deepseek)
    auditor = StyleAuditor(cfg, store, persona, llm)

    async def run() -> None:
        try:
            await auditor.audit()
        finally:
            await llm.close()

    try:
        asyncio.run(run())
    except Exception as exc:
        print(f"语气自审失败：{exc}")
        store.close()
        return 1

    status = auditor.status()
    print("=" * 52)
    print("  语气自审")
    print("=" * 52)
    print(f"新学到的禁用套话：{'、'.join(status['fragments']) or '（暂时没有）'}")
    notes = [n for n in persona.style_notes if str(n.get("origin")) == "audit"]
    if notes:
        print("\n她给自己写的规矩：")
        for note in notes[-6:]:
            print(f"  - {clean_reply(str(note['text']), persona.name)}")
    store.close()
    return 0


def memory_tool(args: list[str] | None = None) -> int:
    """用向量整理长期记忆：补向量、找近似重复、合并。"""
    import asyncio
    import json

    from bot.llm import DeepSeekClient
    from bot.memory import MemoryStore

    cfg = _cfg()
    action = (args[0] if args else "status").lower()
    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
    if not store._embedder().available:
        print("没找到向量模型：data/models/bge-small-zh/")
        store.close()
        return 1

    if action == "status":
        stats = store.embedding_stats()
        print(f"记忆：{stats['memories']} 条，已有向量：{stats['embedded']} 条")
        pstats = store.profile_embedding_stats()
        print(f"画像：{pstats['profiles']} 份，已有向量：{pstats['embedded']} 份")
        groups = store.duplicate_groups(threshold=0.92, max_groups=8)
        print(f"近似重复：{len(groups)} 组")
        for group in groups[:6]:
            print("  -", " / ".join(item["text"][:26] for item in group[:3]))
        store.close()
        return 0

    if action == "embed":
        total = 0
        while True:
            done = store.backfill_embeddings()
            done += store.backfill_profile_embeddings()
            if not done:
                break
            total += done
        print(f"补完 {total} 条向量（记忆 + 画像）")
        store.close()
        return 0

    if action != "merge":
        print("用法：python botctl.py memory [status|embed|merge]")
        store.close()
        return 1

    groups = store.duplicate_groups(threshold=0.9, max_groups=6)
    if not groups:
        print("没找到需要合并的记忆。")
        store.close()
        return 0

    llm = DeepSeekClient(cfg.deepseek)
    merged_count = 0

    async def run() -> None:
        nonlocal merged_count
        try:
            for group in groups:
                texts = [item["text"] for item in group[:4]]
                body = "\n".join(f"- {text}" for text in texts)
                try:
                    data = await llm.chat_json(
                        [
                            {
                                "role": "system",
                                "content": "你只输出一个 JSON 对象，不要解释。",
                            },
                            {
                                "role": "user",
                                "content": (
                                    "下面几条是同一个人的重复记忆，合成一条，"
                                    "保留人名、数字、时间这些关键信息，"
                                    "不超过 80 字，不要加原文没有的内容。\n"
                                    '只输出 JSON：{"merged": "..."}\n' + body
                                ),
                            },
                        ],
                        temperature=0.3,
                        max_tokens=200,
                    )
                except Exception:
                    continue
                text = str(data.get("merged") or "").strip()
                if not text:
                    continue
                head = group[0]
                store.merge_memories(
                    [item["id"] for item in group],
                    text,
                    kind=str(head.get("kind") or "fact"),
                    subject=head.get("subject"),
                    scope=head.get("scope"),
                    importance=max(
                        float(item.get("importance") or 0.5) for item in group
                    ),
                )
                merged_count += 1
                print(f"合并 {len(group)} 条 → {text[:50]}")
        finally:
            await llm.close()

    asyncio.run(run())
    print(f"共合并 {merged_count} 组")
    store.close()
    return 0


def closers_cmd(args: list[str] | None = None) -> int:
    """收尾语学习：list 看学到的，learn 立刻从聊天里挖。"""
    import asyncio

    from bot.closers import learn_from_history, learned_phrases
    from bot.llm import DeepSeekClient
    from bot.memory import MemoryStore

    cfg = _cfg()
    action = (args[0] if args else "list").lower()
    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
    try:
        if action == "learn":
            llm = DeepSeekClient(cfg.deepseek) if cfg.deepseek.api_key else None

            async def run_learn():
                try:
                    return await learn_from_history(store, cfg.root, llm=llm)
                finally:
                    if llm is not None:
                        await llm.close()

            stats = asyncio.run(run_learn())
            print(
                f"候选 {stats['candidates']} 条，新增 {stats['added']} 条，"
                f"现在共 {stats['total']} 条"
            )
        rows = learned_phrases(store)
        if not rows:
            print("还没学到收尾语。")
            return 0
        print("学到的收尾语：")
        for phrase, count in rows:
            print(f"  {phrase}（{count} 次）")
        return 0
    finally:
        store.close()


def qr_cmd(args: list[str] | None = None) -> int:
    """同步 NapCat 最新登录二维码，并看当前登录状态。"""
    from bot.napcat_watch import _port_open, latest_qr, sync_qr

    cfg = _cfg()
    root = cfg.root
    if sync_qr(root):
        print("二维码已同步到 data/qrcode.png")
    qr = latest_qr(root)
    if qr is None:
        print("没找到 NapCat 的二维码文件（可能已经登录过）。")
    else:
        stamp = time.strftime("%H:%M:%S", time.localtime(qr.stat().st_mtime))
        print(f"最新二维码：{qr}（{stamp}）")
    flag = root / "data" / "qq_login_needed.flag"
    if _port_open(3001) and not flag.exists():
        print("登录状态：正常（OneBot 3001 已监听）")
    elif _port_open(6099):
        print("登录状态：NapCat 在等扫码，扫 data/qrcode.png")
    else:
        print("登录状态：NapCat 没在运行，运行 start_all.bat 或 python botctl.py qr boot")
        if (args and args[0] == "boot"):
            pass
    action = args[0] if args else ""
    if action in ("boot", "restart"):
        from bot.napcat_watch import _napcat_bat, _port_open, kill_napcat, launch

        if action == "restart":
            killed = kill_napcat(root)
            print(f"清掉 {killed} 个 NapCat 残留进程")
            time.sleep(3)
        bat = _napcat_bat(root)
        if bat is None:
            print("找不到 napcat.quick.bat")
            return 1
        # 手动重启是明确指令，不要被看护的 120 秒启动锁挡住
        (root / "data" / "napcat_launch.lock").unlink(missing_ok=True)
        print(f"拉起 NapCat：{bat}")
        launch(root)
        for _ in range(120):
            if _port_open(3001):
                print("OneBot 3001 已就绪")
                break
            time.sleep(1)
        else:
            print("120 秒内没连上，去看 data/qrcode.png 扫码")
    return 0


def mood_cmd(args: list[str] | None = None) -> int:
    """看/调她当前的情绪（valence 心情、irritation 烦躁、energy 精神）。"""
    import json

    from bot.persona import Persona

    cfg = _cfg()
    action = (args[0] if args else "status").lower()
    persona = Persona.load(cfg.persona, cfg.persona_path)
    if action not in ("reset", "set"):
        mood = persona.mood
        print(
            "当前情绪：valence %.2f · irritation %.2f · energy %.2f"
            % (
                float(mood.get("valence", 0)),
                float(mood.get("irritation", 0)),
                float(mood.get("energy", 0)),
            )
        )
        print("恢复：python botctl.py mood reset")
        return 0

    values = [0.25, 0.08, 0.85]
    for index, raw in enumerate(args[1:4]):
        try:
            values[index] = float(raw)
        except ValueError:
            print(f"数值看不懂：{raw}")
            return 1
    payload = {
        "valence": values[0],
        "irritation": values[1],
        "energy": values[2],
    }
    pid = _read_pid()
    if pid and _alive(pid):
        flag = cfg.root / "data" / "mood_apply.flag"
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.write_text(json.dumps(payload), encoding="utf-8")
        print("Bot 正在跑，已排队：下一轮 tick 生效。")
        return 0

    for key, value in payload.items():
        persona.mood[key] = value
    persona.save()
    print("已调整（Bot 没在跑，直接写进人格文件）。")
    return 0


def habits(args: list[str] | None = None) -> int:
    """把意思相近的说话习惯合并成一条。"""
    import asyncio

    from bot.habits import merge_habits
    from bot.llm import DeepSeekClient
    from bot.persona import Persona

    cfg = _cfg()
    action = (args[0] if args else "").lower()
    audit = action == "audit"
    pid = _read_pid()
    if pid and _alive(pid):
        flag = cfg.root / "data" / (
            "habits_audit.flag" if audit else "habits_merge.flag"
        )
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.write_text("1", encoding="utf-8")
        print("Bot 正在跑，已排队：它下一轮 tick 会自己处理。")
        print("结果：python botctl.py logs | grep -E '习惯审计|合并习惯'")
        return 0

    persona = Persona.load(cfg.persona, cfg.persona_path)
    llm = DeepSeekClient(cfg.deepseek)
    before = len(persona.style_notes)

    async def run():
        from bot.habits import audit_habits

        try:
            if audit:
                return await audit_habits(persona, llm)
            return await merge_habits(persona, llm, max_groups=10)
        finally:
            await llm.close()

    try:
        stats = asyncio.run(run())
    except Exception as exc:
        print(f"合并失败：{exc}")
        return 1
    print(
        f"合并 {stats['groups']} 组：合成 {stats['merged']} 条，"
        f"去重 {stats['dropped']} 条（{before} → {len(persona.style_notes)}）"
    )
    return 0


def feedback(action: str = "") -> int:
    """看板上的“像人/像AI”记录；export 会导出一份可读的 md。"""
    cfg = _cfg()
    from bot.memory import MemoryStore

    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
    conn = store.conn
    print("=" * 52)
    print(f"  评价记录（{cfg.db_path.name} → feedback 表）")
    print("=" * 52)
    for label, name in ((-1, "差评（像AI）"), (1, "好评（像人）")):
        row = conn.execute(
            "SELECT COUNT(*) FROM feedback WHERE label = ?", (label,)
        ).fetchone()
        print(f"{name}：{int(row[0] or 0)} 条")
    derived = []
    try:
        from bot.persona import Persona

        persona = Persona.load(cfg.persona, cfg.persona_path)
        derived = [
            str(n.get("text") or "")
            for n in persona.style_notes
            if n.get("origin") == "feedback"
        ]
    except Exception:
        derived = []
    rows = conn.execute(
        "SELECT id, text, label, note, ts FROM feedback ORDER BY id DESC LIMIT 20"
    ).fetchall()
    if not rows:
        print("\n还没有记录。看板里她每条回复下面点“像AI/像人”。")
    for row in rows:
        stamp = time.strftime("%m-%d %H:%M", time.localtime(float(row["ts"] or 0)))
        print(f"\n[{row['id']}] {stamp} {'像AI' if int(row['label']) < 0 else '像人'}")
        print(f"  {str(row['text'])[:160]}")
        if row["note"]:
            print(f"  你说：{str(row['note'])[:80]}")
    if derived:
        print("\n从评价里总结出的习惯：")
        for text in derived[-8:]:
            print(f"  - {text}")

    if action == "export":
        target = cfg.root / "data" / "feedback.md"
        bad_total = int(
            conn.execute("SELECT COUNT(*) FROM feedback WHERE label=-1").fetchone()[0]
        )
        good_total = int(
            conn.execute("SELECT COUNT(*) FROM feedback WHERE label=1").fetchone()[0]
        )
        lines = [
            "# 小满 · 评价记录",
            "",
            f"导出时间：{time.strftime('%Y-%m-%d %H:%M')}",
            f"像AI：{bad_total} 条 · 像人：{good_total} 条",
            "",
            "## 像AI",
            "",
        ]
        for row in conn.execute(
            "SELECT text, note, ts FROM feedback WHERE label = -1 ORDER BY id DESC"
        ).fetchall():
            stamp = time.strftime("%m-%d %H:%M", time.localtime(float(row["ts"] or 0)))
            lines.append(f"- {stamp}  {str(row['text'])[:200]}")
            if row["note"] and str(row["note"]) not in ("看板",):
                lines.append(f"  - 你说：{str(row['note'])[:100]}")
        lines += ["", "## 像人", ""]
        for row in conn.execute(
            "SELECT text, note, ts FROM feedback WHERE label = 1 ORDER BY id DESC"
        ).fetchall():
            stamp = time.strftime("%m-%d %H:%M", time.localtime(float(row["ts"] or 0)))
            lines.append(f"- {stamp}  {str(row['text'])[:200]}")
        if derived:
            lines += ["", "## 从评价里总结出的习惯", ""]
            lines += [f"- {text}" for text in derived]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n已导出：{target}")
    store.close()
    return 0


def cheap() -> int:
    """看今天魔搭这类便宜模型用了多少次（不是平台剩余额度）。"""
    cfg = cfg = _cfg()
    from bot.memory import MemoryStore

    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
    day = time.strftime("%Y-%m-%d")
    calls = store.get_kv(f"cheap_calls:{day}", "0")
    tokens = store.get_kv(f"cheap_tokens:{day}", "0")
    print("=" * 52)
    print(f"  便宜模型用量（{day}）")
    print("=" * 52)
    print(f"模型：{cfg.cheap.model if cfg.cheap.enabled else '未启用'}")
    print(f"调用：{calls} 次")
    print(f"token：{tokens}")
    print("平台剩余额度只能去 modelscope.cn 登录后看；这里只是本地计数。")
    store.close()
    return 0


def video(args: list[str] | None = None) -> int:
    """让她立刻去看一个视频（用生活日程里的视频链接）。"""
    cfg = _cfg()
    from bot.memory import MemoryStore

    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
    try:
        store.set_kv("video_now", "1")
    finally:
        store.close()
    urls = cfg.life.video_urls or []
    print(f"已让她看一个视频（{len(urls)} 个链接里随机挑一个）。")
    print("最多 2 分钟内开始，看进度：python botctl.py status / 看板")
    return 0


def consolidate() -> int:
    """让她立刻做一次“睡眠整理”：情景记忆 → 长期语义记忆。"""
    cfg = _cfg()
    from bot.memory import MemoryStore

    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
    try:
        store.set_kv("consolidate_now", "1")
    finally:
        store.close()
    print("已排上睡眠整理；最多 2 分钟内执行，结果看日志：")
    print("  grep 睡眠整理 data/bot.log")
    return 0


def speech_marathon(args: list[str]) -> int:
    """让她一轮一轮逛社区学说话，直到今天的自主预算用完。"""
    cfg = _cfg()
    from bot.memory import MemoryStore

    action = (args[0] if args else "status").lower()
    flag = cfg.root / "data" / "speech_marathon.flag"
    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
    today = time.strftime("%Y-%m-%d")
    spent = int(store.get_kv(f"life_tokens:{today}", "0") or 0)
    rounds = int(store.get_kv(f"speech_rounds:{today}", "0") or 0)
    budget = cfg.life.daily_token_budget
    pid = _read_pid()
    running = bool(pid and _alive(pid))

    if action == "after":
        speech_budget = 0
        if len(args) > 1 and str(args[1]).isdigit():
            speech_budget = int(args[1])
        store.set_kv("speech_after_game", "1")
        store.set_kv("speech_budget", speech_budget)
        store.set_kv("speech_start", 0)
        print(f"等她打完这一局就开始学说话，预算 {speech_budget or '今天剩余'} token。")
        store.close()
        return 0
    if action == "start":
        speech_budget = 0
        if len(args) > 1 and str(args[1]).isdigit():
            speech_budget = int(args[1])
        store.set_kv("speech_budget", speech_budget)
        store.set_kv("speech_start", 0)
        if not running:
            print("Bot 没在跑，先 python botctl.py start。")
            store.close()
            return 1
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.write_text(json.dumps({"ts": time.time()}), encoding="utf-8")
        print("已开始逛社区学说话。")
        print("  看进度：python botctl.py speech")
        print("  叫停：  python botctl.py speech stop")
    elif action == "stop":
        flag.unlink(missing_ok=True)
        print("已叫停。")
    elif action not in ("status",):
        print("用法：python botctl.py speech [start|stop|status]")
        store.close()
        return 1

    print()
    print(f"今天自主 token：{spent:,} / {budget:,}（剩 {max(0, budget - spent):,}）")
    print(f"学说话轮数：{rounds}")
    speech_budget = int(store.get_kv("speech_budget", "0") or 0)
    speech_start = int(float(store.get_kv("speech_start", "0") or 0))
    if speech_budget:
        used = max(0, spent - speech_start)
        print(f"学说话预算：{used:,} / {speech_budget:,}（剩 {max(0, speech_budget - used):,}）")
    print("状态：" + ("在逛" if flag.exists() else "没在逛"))
    if flag.exists() and not running:
        print("注意：Bot 没在跑，这个标记不会被执行。")
    store.close()
    return 0


def bili_cmd(args: list[str] | None = None) -> int:
    from bot.bili import login_flow, marker_path, read_state

    cfg = _cfg()
    action = (args or ["status"])[0]
    marker = marker_path(cfg)

    if action == "status":
        state = read_state(cfg)
        print(
            "B 站： "
            + ("已登录" if marker.exists() else "未登录（python botctl.py bili login）")
        )
        if marker.exists():
            print("登录时间：" + marker.read_text(encoding="utf-8").strip())
        if state.get("text"):
            print(f"上次：{state['at']} {state['text']}")
        print("CC 字幕只给登录用户，登录后她看视频才能读到台词。")
        return 0

    if action == "login":
        import asyncio

        try:
            ok = asyncio.run(login_flow(cfg))
        except Exception as exc:
            print(f"登录失败：{exc}")
            return 1
        return 0 if ok else 1

    print("用法：python botctl.py bili [status|login]")
    return 1


def bots_cmd(args: list[str] | None = None) -> int:
    import json

    from bot.memory import MemoryStore

    cfg = _cfg()
    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
    try:
        action = (args or ["list"])[0]
        raw = store.get_kv("auto_bots", "[]") or "[]"
        try:
            bots = json.loads(raw)
        except ValueError:
            bots = []
        if action == "clear":
            store.set_kv("auto_bots", "[]")
            print("自动识别的机器人名单已清空")
            return 0
        if action == "forget" and len(args or []) > 1:
            target = str(args[1])
            kept = [x for x in bots if str(x) != target]
            store.set_kv("auto_bots", json.dumps(kept, ensure_ascii=False))
            print(f"已移出：{target}")
            return 0
        print("自动识别的机器人：" + ("、".join(str(x) for x in bots) or "（还没有）"))
        print("手动名单（config.toml bot_users）：" + ("、".join(sorted(cfg.qq.bot_users)) or "（空）"))
        print("用法：python botctl.py bots list / clear / forget QQ号")
        return 0
    finally:
        store.close()


def money_cmd(args: list[str] | None = None) -> int:
    from bot.money import START, balance, earn, log_lines, spend
    from bot.memory import MemoryStore

    cfg = _cfg()
    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
    try:
        action = (args or ["status"])[0]
        if action == "add" and len(args or []) > 1:
            try:
                amount = float(args[1])
            except (TypeError, ValueError):
                print("要一个数字，比如：python botctl.py money add 20")
                return 1
            print(f"现在有 {earn(store, amount, '手动加的'):g} 元")
            return 0
        if action == "spend" and len(args or []) > 1:
            try:
                amount = float(args[1])
            except (TypeError, ValueError):
                print("要一个数字，比如：python botctl.py money spend 5")
                return 1
            ok = spend(store, amount, "手动扣的")
            print(
                f"扣了 {amount:g} 元，剩 {balance(store):g} 元"
                if ok
                else f"钱不够，现在只有 {balance(store):g} 元"
            )
            return 0
        if action != "status":
            print("用法：python botctl.py money [status|add 20|spend 5]")
            return 1
        current = balance(store)
        if store.get_kv("money", "") == "":
            store.set_kv("money", str(START))
        print(f"她现在有 {current:g} 元（起始 {START:g} 元）")
        lines = log_lines(store, 8)
        if lines:
            print("最近的账：")
            print("\n".join(lines))
        else:
            print("还没花过钱，也没挣过。")
        return 0
    finally:
        store.close()


def body_cmd(args: list[str] | None = None) -> int:
    import asyncio

    from bot.body import Body
    from bot.memory import MemoryStore

    cfg = _cfg()
    action = (args or ["status"])[0]
    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)
    try:
        body = Body(store, cfg)
        if action == "init":
            now = time.time()
            body.data.update(
                {
                    "energy": 0.35,
                    "hunger": 0.55,
                    "thirst": 0.5,
                    "bladder": 0.4,
                    "asleep": False,
                    "sleep_start": 0.0,
                    "woke_at": 0.0,
                    "last_tick": now,
                    "first_at": now,
                    "notes": [],
                }
            )
            body.save()
            store.add_memory(
                "今天起我能感觉到饿、渴、累，还会想上厕所；累了会自己睡着，"
                "第二天醒过来。以前我总说自己没有身体、没睡过。",
                kind="episode",
                subject="self",
                scope=None,
                importance=0.9,
                source="body",
            )
            print("已经让她第一次感觉到身体：" + body.summary())
            print("接下来 48 小时她都会带着“刚发现”的状态，之后就习惯了。")
            return 0
        if action == "reset":
            body.data.update(
                {
                    "energy": 0.75,
                    "hunger": 0.25,
                    "thirst": 0.2,
                    "bladder": 0.15,
                    "asleep": False,
                    "sleep_start": 0.0,
                    "last_tick": time.time(),
                    "first_at": 0.0,
                    "notes": [],
                }
            )
            body.save()
            print("身体状态已重置（不再是第一次）")
            return 0
        if action == "sleep":
            body.tick()
            if body.asleep:
                print("她这会儿在睡觉")
            else:
                body.wake_by_call()
                body.save()
                print("把她叫醒：" + body.summary())
            return 0
        if action != "status":
            print("用法：python botctl.py body [status|init|sleep|reset]")
            return 1
        body.tick()
        body.save()
        print("身体：" + body.summary())
        print("精力 %.2f / 饿 %.2f / 渴 %.2f / 厕所 %.2f" % (
            body.data["energy"], body.data["hunger"],
            body.data["thirst"], body.data["bladder"],
        ))
        print("状态：" + ("睡着" if body.asleep else "醒着"))
        print("第一次：" + ("是（刚有感觉，还没习惯）" if body.first_time() else "否"))
        return 0
    finally:
        store.close()


def main(argv: list[str] | None = None) -> int:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = sys.stdout

    parser = argparse.ArgumentParser(description="后台运行管理：启动 / 停止 / 状态")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("start", help="在后台启动 Bot（不占终端）")
    sub.add_parser("stop", help="优雅停止后台 Bot")
    sub.add_parser("restart", help="重启后台 Bot")
    sub.add_parser("status", help="查看进程、端口和记忆库状态")
    sub.add_parser("profiles", help="查看她写的人物画像和群画像")
    sub.add_parser("stickers", help="查看她记住的表情包")
    sub.add_parser("tasks", help="查看她手上挂着的待办和承诺")
    sub.add_parser("audit", help="让她立刻回看自己说过的话，找 AI 腔（只记日志）")
    sub.add_parser("cheap", help="看便宜模型今天用了多少次")
    sub.add_parser("video", help="让她立刻去看一个视频")
    sub.add_parser("consolidate", help="立刻做一次睡眠整理（情景→长期记忆）")
    feedback_parser = sub.add_parser("feedback", help="查看/导出你标过的像人/像AI 句子")
    feedback_parser.add_argument("args", nargs="*", help="留空查看；export 导出 md")
    sub.add_parser("mood", help="看/调当前情绪").add_argument("args", nargs="*")
    sub.add_parser("closers", help="查看/学习收尾语").add_argument(
        "args", nargs="*"
    )
    sub.add_parser("qr", help="同步 NapCat 登录二维码 / boot 拉起").add_argument(
        "args", nargs="*"
    )
    sub.add_parser("memory", help="向量整理记忆：status / embed / merge").add_argument(
        "args", nargs="*"
    )
    sub.add_parser("habits", help="合并意思相近的说话习惯").add_argument(
        "args", nargs="*"
    )
    speech_parser = sub.add_parser("speech", help="让她一轮一轮逛社区学说话")
    speech_parser.add_argument("args", nargs="*", help="status（默认）/ start [预算] / after [预算] / stop")
    dashboard_parser = sub.add_parser("dashboard", help="打开状态看板（想什么/在做什么）")
    dashboard_parser.add_argument(
        "args", nargs="*", help="start（默认）/ stop / status"
    )
    tieba_parser = sub.add_parser("tieba", help="贴吧登录 / 试运行 / 状态")
    tieba_parser.add_argument(
        "args", nargs="*", help="status（默认）/ login / run"
    )
    tieba_parser.add_argument(
        "--dry", action="store_true", help="只生成回帖，不真的发"
    )
    bili_parser = sub.add_parser("bili", help="B 站登录（CC 字幕要用登录态）")
    bili_parser.add_argument("args", nargs="*", help="status（默认）/ login")
    bots_parser = sub.add_parser("bots", help="看/清理自动识别的机器人")
    bots_parser.add_argument("args", nargs="*", help="list（默认）/ clear / forget QQ号")
    money_parser = sub.add_parser("money", help="看她的钱：status / add 20 / spend 5")
    money_parser.add_argument("args", nargs="*")
    body_parser = sub.add_parser("body", help="看/初始化她的身体（饿、渴、困、睡）")
    body_parser.add_argument(
        "args", nargs="*", help="status（默认）/ init 第一次有感觉 / sleep 叫醒 / reset"
    )
    game_parser = sub.add_parser("game", help="看她玩网页解谜的进度 / 叫她停")
    game_parser.add_argument(
        "args", nargs="*", help="status（默认）/ clues / start / stop / resume"
    )
    budget_parser = sub.add_parser("budget", help="查看或清零今天的自主 token")
    budget_parser.add_argument(
        "args", nargs="*", help="status（默认）/ reset"
    )
    alias_parser = sub.add_parser("alias", help="查看或添加联系人别名")
    alias_parser.add_argument(
        "args", nargs="*", help="add 别名 QQ号，或留空查看"
    )
    skill_parser = sub.add_parser("skill", help="查看/停用自动学到的技能")
    skill_parser.add_argument("args", nargs="*")
    sub.add_parser("scenes", help="查看学到的转发/接梗方式")
    signals_parser = sub.add_parser("signals", help="查看/增删玩笑与认真信号")
    signals_parser.add_argument("args", nargs="*")
    groups_parser = sub.add_parser("groups", help="查看/设置群名和群别名")
    groups_parser.add_argument("args", nargs="*")
    say_parser = sub.add_parser("say", help="让 Bot 去群里发一句话")
    say_parser.add_argument("args", nargs="*")
    logs_parser = sub.add_parser("logs", help="查看日志")
    logs_parser.add_argument("-n", type=int, default=40, help="显示最后多少行")

    args = parser.parse_args(argv)
    if args.command == "start":
        return start()
    if args.command == "stop":
        return stop()
    if args.command == "restart":
        return restart()
    if args.command == "status":
        return status()
    if args.command == "profiles":
        return profiles()
    if args.command == "stickers":
        return stickers()
    if args.command == "tasks":
        return tasks()
    if args.command == "closers":
        return closers_cmd(args.args)
    if args.command == "qr":
        return qr_cmd(args.args)
    if args.command == "mood":
        return mood_cmd(args.args)
    if args.command == "memory":
        return memory_tool(args.args)
    if args.command == "habits":
        return habits(args.args)
    if args.command == "audit":
        return audit()
    if args.command == "cheap":
        return cheap()
    if args.command == "video":
        return video()
    if args.command == "consolidate":
        return consolidate()
    if args.command == "feedback":
        return feedback(args.args[0] if args.args else "")
    if args.command == "speech":
        return speech_marathon(args.args)
    if args.command == "dashboard":
        return dashboard(args.args)
    if args.command == "tieba":
        return tieba(args.args, dry=args.dry)
    if args.command == "bili":
        return bili_cmd(args.args)
    if args.command == "body":
        return body_cmd(args.args)
    if args.command == "money":
        return money_cmd(args.args)
    if args.command == "bots":
        return bots_cmd(args.args)
    if args.command == "game":
        return game(args.args)
    if args.command == "budget":
        return budget(args.args)
    if args.command == "alias":
        return alias(args.args)
    if args.command == "skill":
        return skill_cmd(args.args)
    if args.command == "scenes":
        return scenes_cmd([])
    if args.command == "signals":
        return signals_cmd(args.args)
    if args.command == "groups":
        return groups_cmd(args.args)
    if args.command == "say":
        return say_cmd(args.args)
    if args.command == "logs":
        return logs(args.n)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
