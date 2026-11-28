"""看板设置面板的后端：写 config.toml、人设、初始记忆，控制 QQ 登录和 Bot。"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .providers import public_list as providers_public

log = logging.getLogger("setup")

ROOT = Path(__file__).resolve().parent.parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
AUMID = "AIBot.Desktop"
TRAITS = (
    "warmth", "snark", "curiosity", "patience", "pride",
    "playfulness", "directness", "moodiness", "mischief",
)


def _config(root: Path) -> Path:
    return root / "config.toml"


def _example(root: Path) -> Path:
    return root / "config.example.toml"


def _port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.6) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _pid_alive(pid: int) -> bool:
    try:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}"],
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=NO_WINDOW,
        ).stdout
    except Exception:
        return False
    return str(pid) in out


def bot_running(root: Path) -> bool:
    path = root / "data" / "bot.pid"
    try:
        return _pid_alive(int(path.read_text(encoding="utf-8").strip()))
    except (OSError, ValueError):
        return False


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value) if isinstance(value, float) else str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    text = (
        str(value)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
    )
    return f'"{text}"'


def update_toml(path: Path, updates: list[tuple[str, str, Any]]) -> None:
    """按段改 config.toml，尽量保留原文件里的注释和其它设置。"""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for section, key, value in updates:
        header = f"[{section}]"
        start = next(
            (index for index, line in enumerate(lines) if line.strip() == header),
            None,
        )
        if start is None:
            if lines and lines[-1].strip():
                lines.append("")
            lines.append(header)
            lines.append(f"{key} = {_toml_value(value)}")
            continue
        end = len(lines)
        for index in range(start + 1, len(lines)):
            if lines[index].lstrip().startswith("["):
                end = index
                break
        key_re = re.compile(rf"^(\s*){re.escape(key)}\s*=")
        for index in range(start + 1, end):
            if not key_re.match(lines[index]):
                continue
            # 旧值可能是多行数组；替换时必须把后续的列表项一起删掉，
            # 否则会留下孤立的 "xxx", 行，把 TOML 写坏。
            value_end = index
            old_value = lines[index].split("=", 1)[1].strip() if "=" in lines[index] else ""
            if old_value.startswith("[") and "]" not in old_value:
                probe = index + 1
                while probe < end:
                    value_end = probe
                    if "]" in lines[probe]:
                        break
                    probe += 1
            lines[index : value_end + 1] = [f"{key} = {_toml_value(value)}"]
            break
        else:
            lines.insert(end, f"{key} = {_toml_value(value)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_config(root: Path) -> dict[str, Any]:
    try:
        import tomllib
    except ImportError:  # Python 3.10
        return {}
    path = _config(root)
    if not path.exists():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def presets(root: Path) -> list[dict[str, Any]]:
    """人设模板；文件缺了就当没有模板，面板里照常手填。"""
    try:
        raw = json.loads(
            (root / "data" / "persona_presets.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return []
    items = raw.get("presets") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        persona = item.get("persona") or {}
        traits = persona.get("traits") or {}
        out_item = {
            "id": str(item.get("id") or ""),
            "label": str(item.get("label") or ""),
            "blurb": str(item.get("blurb") or ""),
            "persona": {
                "name": str(persona.get("name") or ""),
                "gender": str(persona.get("gender") or ""),
                "age": str(persona.get("age") or ""),
                "identity": str(persona.get("identity") or ""),
                "quirks": [str(x) for x in (persona.get("quirks") or [])],
                "interests": [str(x) for x in (persona.get("interests") or [])],
                "traits": {
                    key: float(traits.get(key, 0.5)) for key in TRAITS
                },
            },
            "memories": [str(x) for x in (item.get("memories") or [])],
        }
        out.append(out_item)
    return out


def _model_config(
    root: Path,
    key: str = "",
    model: str = "",
    base_url: str = "",
    api_style: str = "",
    provider: str = "",
):
    from .config import DeepSeekConfig

    data = _read_config(root)
    saved = data.get("deepseek") or {}
    merged_provider = (provider or str(saved.get("provider") or "deepseek")).strip()
    style = (api_style or str(saved.get("api_style") or "")).strip().lower()
    if style not in ("openai", "anthropic"):
        style = "anthropic" if merged_provider == "anthropic" else "openai"
    return DeepSeekConfig(
        provider=merged_provider,
        api_style=style,
        api_key=(key or str(saved.get("api_key") or "")).strip(),
        base_url=(base_url or str(saved.get("base_url") or "https://api.deepseek.com")).strip(),
        model=(model or str(saved.get("model") or "deepseek-chat")).strip(),
        max_tokens=16,
        timeout=30.0,
        max_concurrency=1,
    )


def test_api(
    root: Path,
    key: str = "",
    model: str = "",
    base_url: str = "",
    api_style: str = "",
    provider: str = "",
) -> dict[str, Any]:
    """用当前填的 Key 发一句最短的话，验证能不能通。"""
    from .llm import DeepSeekClient, LLMError

    cfg = _model_config(root, key, model, base_url, api_style, provider)
    if not cfg.api_key:
        return {"ok": False, "error": "还没填 API Key"}

    async def _run() -> str:
        client = DeepSeekClient(cfg)
        try:
            return await client.chat(
                [{"role": "user", "content": "只回复两个字：可以"}],
                temperature=0,
                max_tokens=16,
            )
        finally:
            await client.close()

    try:
        reply = asyncio.run(_run())
    except LLMError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:
        return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
    return {"ok": True, "reply": reply[:60]}


def list_models(
    root: Path,
    key: str = "",
    base_url: str = "",
    api_style: str = "",
    provider: str = "",
) -> dict[str, Any]:
    """向厂商的 /models 拉当前可用的模型名。"""
    from .llm import DeepSeekClient, LLMError

    cfg = _model_config(root, key=key, base_url=base_url, api_style=api_style, provider=provider)
    if not cfg.api_key:
        return {"ok": False, "error": "还没填 API Key"}

    async def _run() -> list[str]:
        client = DeepSeekClient(cfg)
        try:
            return await client.list_models()
        finally:
            await client.close()

    try:
        models = asyncio.run(_run())
    except LLMError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:
        return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
    return {"ok": True, "models": models[:300]}


DRAFT_PROMPT = """你在帮用户设计一个 QQ 聊天机器人的人格。用户会给一句很随意的描述，你据此写出一份具体、生活化的人设。

只输出一个 JSON 对象，不要解释、不要代码块，字段固定为：
{
  "name": "名字",
  "gender": "性别",
  "age": "年龄，用口语写，比如二十出头",
  "identity": "两到三句，写清她是谁、怎么过日子、说话什么调子",
  "quirks": ["三到五条具体的小毛病"],
  "interests": ["四到六个具体兴趣"],
  "traits": {"warmth":0.5,"snark":0.5,"curiosity":0.5,"patience":0.5,"pride":0.5,"playfulness":0.5,"directness":0.5,"moodiness":0.5,"mischief":0.5},
  "memories": ["三到五条客观事实，比如和主人的关系、住哪、习惯"]
}

要求：
- 写具体的生活细节，不要空泛形容词，不要写成客服。
- traits 是 0 到 1 的小数，按描述里的性格给，别全填 0.5。
- memories 只写用户描述里能推出来的事，不要编造隐私。
"""


def draft_persona(
    root: Path,
    brief: str,
    key: str = "",
    model: str = "",
    base_url: str = "",
    api_style: str = "",
    provider: str = "",
) -> dict[str, Any]:
    """一句话捏人：让模型把描述写成结构化人设。"""
    from .llm import DeepSeekClient, LLMError

    brief = (brief or "").strip()[:400]
    if len(brief) < 4:
        return {"ok": False, "error": "先写一句想要的人设"}
    cfg = _model_config(root, key, model, base_url, api_style, provider)
    if not cfg.api_key:
        return {"ok": False, "error": "先在「API」里填 Key，再让模型帮你写人设"}
    cfg.max_tokens = 1200
    cfg.timeout = 90.0

    async def _run() -> dict[str, Any]:
        client = DeepSeekClient(cfg)
        try:
            return await client.chat_json(
                [
                    {"role": "system", "content": DRAFT_PROMPT},
                    {"role": "user", "content": brief},
                ],
                temperature=0.7,
                max_tokens=1200,
            )
        finally:
            await client.close()

    try:
        data = asyncio.run(_run())
    except LLMError as exc:
        return {"ok": False, "error": str(exc)}
    except FileNotFoundError:
        return {
            "ok": False,
            "error": "程序目录缺 data 文件夹：在 AI BOT.exe 旁边新建一个空的 data 文件夹再试。",
        }
    except Exception as exc:
        return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}

    def _text(value: Any, limit: int) -> str:
        return str(value or "").strip()[:limit]

    def _list(value: Any, limit: int = 8) -> list[str]:
        if isinstance(value, str):
            value = re.split(r"[,，、\n]+", value)
        if not isinstance(value, list):
            return []
        return [str(item).strip()[:40] for item in value if str(item).strip()][:limit]

    traits_raw = data.get("traits") if isinstance(data.get("traits"), dict) else {}
    traits: dict[str, float] = {}
    for name in TRAITS:
        try:
            traits[name] = round(min(0.98, max(0.02, float(traits_raw.get(name, 0.5)))), 2)
        except (TypeError, ValueError):
            traits[name] = 0.5
    persona = {
        "name": _text(data.get("name"), 12),
        "gender": _text(data.get("gender"), 8),
        "age": _text(data.get("age"), 16),
        "identity": _text(data.get("identity"), 400),
        "quirks": _list(data.get("quirks"), 6),
        "interests": _list(data.get("interests"), 8),
        "traits": traits,
    }
    if not persona["identity"]:
        return {"ok": False, "error": "模型没写出人设，换个说法再试一次"}
    return {"ok": True, "persona": persona, "memories": _list(data.get("memories"), 6)}


def last_kick(root: Path) -> dict[str, str]:
    """从 NapCat 日志里找最近一次被 QQ 服务端踢下线的时间和原因。"""
    logs = sorted(
        root.glob("NapCat/*/versions/*/resources/app/napcat/logs/*.log"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[:3]
    for path in logs:
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        hits = [
            line for line in lines
            if "KickedOffLine" in line or "下线通知" in line
        ]
        if not hits:
            continue
        line = hits[-1]
        match = re.match(r"(\d{2}-\d{2} \d{2}:\d{2}:\d{2})", line)
        reason = line.split("]", 1)[-1].strip() if "]" in line else line
        return {
            "time": match.group(1) if match else "",
            "reason": reason[:120],
        }
    return {}



def install_napcat(root: Path) -> dict[str, Any]:
    """用包里带的一键安装器部署 NapCat（会下载 QQ，约 300MB）。"""
    from .napcat_watch import _napcat_bat

    if _napcat_bat(root) is not None:
        return {"ok": True, "already": True, "message": "NapCat 已经装好了"}
    base = root / "NapCat"
    base.mkdir(parents=True, exist_ok=True)
    installer = base / "NapCatInstaller.exe"
    if not installer.exists():
        archive = base / "NapCat.Shell.Windows.OneKey.zip"
        if not archive.exists():
            return {"ok": False, "error": "发布包里没有 NapCat 安装包"}
        try:
            import zipfile

            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(base)
        except (OSError, zipfile.BadZipFile) as exc:
            return {"ok": False, "error": f"解压安装包失败：{exc}"}
    log_path = root / "data" / "napcat_install.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(log_path, "ab")
    try:
        subprocess.Popen(
            [str(installer)],
            cwd=str(base),
            stdout=handle,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception as exc:
        handle.close()
        return {"ok": False, "error": f"启动安装器失败：{exc}"}
    return {
        "ok": True,
        "message": "开始自动安装 NapCat，要下载约 300MB，几分钟；装完点「启动 NapCat」",
    }


def setup_state(root: Path) -> dict[str, Any]:
    data = _read_config(root)
    deepseek = data.get("deepseek") or {}
    cheap = data.get("cheap") or {}
    qq = data.get("qq") or {}
    persona = data.get("persona") or {}
    seed = root / "data" / "seed_style_notes.json"
    seed_count = 0
    if seed.exists():
        try:
            raw = json.loads(seed.read_text(encoding="utf-8"))
            notes = raw.get("notes") if isinstance(raw, dict) else raw
            seed_count = len(notes or [])
        except (OSError, ValueError):
            seed_count = 0
    memory_path = root / "data" / "bot.db"
    memories = 0
    if memory_path.exists():
        try:
            import sqlite3

            conn = sqlite3.connect(str(memory_path), timeout=3)
            memories = int(
                conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            )
            conn.close()
        except Exception:
            memories = 0
    return {
        "configured": bool(deepseek.get("api_key")) or _config(root).exists(),
        "config_exists": _config(root).exists(),
        "presets": presets(root),
        "providers": providers_public(),
        "deepseek": {
            "has_key": bool(deepseek.get("api_key")),
            "provider": str(deepseek.get("provider") or "deepseek"),
            "api_style": str(
                deepseek.get("api_style")
                or ("anthropic" if deepseek.get("provider") == "anthropic" else "openai")
            ),
            "base_url": str(deepseek.get("base_url") or "https://api.deepseek.com"),
            "model": str(deepseek.get("model") or "deepseek-chat"),
        },
        "vision": {
            "model": str((data.get("vision") or {}).get("model") or ""),
        },
        "cheap": {"has_key": bool(cheap.get("api_key"))},
        "qq": {
            "self_id": str(qq.get("self_id") or ""),
            "admins": [str(item) for item in (qq.get("admins") or [])],
        },
        "persona": {
            "name": str(persona.get("name") or ""),
            "gender": str(persona.get("gender") or ""),
            "age": str(persona.get("age") or ""),
            "identity": str(persona.get("identity") or ""),
            "quirks": [str(item) for item in (persona.get("quirks") or [])],
            "interests": [str(item) for item in (persona.get("interests") or [])],
            "traits": {
                key: float((persona.get("traits") or {}).get(key, 0.5))
                for key in TRAITS
            },
        },
        "seed": {
            "count": seed_count,
            "enabled": not (root / "data" / "seed_disabled.flag").exists(),
        },
        "memories": memories,
        "bot_running": bot_running(root),
        "napcat": {
            "webui": _port_open(6099),
            "onebot": _port_open(3001),
            "login_needed": (root / "data" / "qq_login_needed.flag").exists(),
            "last_kick": last_kick(root),
        },
    }


def _write_memories(root: Path, texts: list[str]) -> int:
    texts = [text.strip()[:200] for text in texts if text.strip()]
    if not texts:
        return 0
    from .memory import MemoryStore

    store = MemoryStore(root / "data" / "bot.db")
    added = 0
    try:
        for text in texts[:60]:
            if store.add_memory(
                text,
                kind="fact",
                subject="self",
                scope=None,
                importance=0.65,
                source="setup",
            ):
                added += 1
    finally:
        store.close()
    return added


def apply_setup(root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    had_config = _config(root).exists()
    if not had_config and _example(root).exists():
        shutil.copyfile(_example(root), _config(root))
    saved = _read_config(root)

    updates: list[tuple[str, str, Any]] = []
    provider = str(payload.get("provider") or "").strip()
    if provider:
        updates.append(("deepseek", "provider", provider))
    api_style = str(payload.get("api_style") or "").strip().lower()
    if api_style:
        updates.append(
            ("deepseek", "api_style", api_style if api_style in ("openai", "anthropic") else "openai")
        )
    base_url = str(payload.get("base_url") or "").strip()
    if base_url:
        updates.append(("deepseek", "base_url", base_url.rstrip("/")))
    deepseek_key = str(payload.get("deepseek_key") or "").strip()
    if deepseek_key:
        updates.append(("deepseek", "api_key", deepseek_key))
    model = str(payload.get("model") or "").strip()
    if model:
        updates.append(("deepseek", "model", model))

    # 换了厂商但没单独配看图模型时，跟着换一个能看图的默认值。
    # Claude 直连的看图接口和这里用的 OpenAI 格式不一样，先关掉，避免每张图都报错。
    from .providers import provider as provider_info

    provider_id = provider or str((saved.get("deepseek") or {}).get("provider") or "deepseek")
    info = provider_info(provider_id)
    vision_models = [str(item) for item in (info.get("vision_models") or [])]
    current_vision = str((saved.get("vision") or {}).get("model") or "")
    if provider_id == "anthropic":
        if not had_config or current_vision in ("", "deepseek-flash"):
            updates.append(("vision", "enabled", False))
    elif vision_models and (
        not had_config or current_vision in ("", "deepseek-flash")
    ):
        updates.append(("vision", "model", vision_models[0]))
        updates.append(("vision", "enabled", True))
    cheap_key = str(payload.get("cheap_key") or "").strip()
    if cheap_key:
        updates.append(("cheap", "api_key", cheap_key))
        updates.append(("cheap", "enabled", True))

    self_id = str(payload.get("self_id") or "").strip()
    if self_id.isdigit():
        updates.append(("qq", "self_id", int(self_id)))
    admins = payload.get("admins") or []
    if isinstance(admins, str):
        admins = re.split(r"[,，\s]+", admins)
    admins = [str(item).strip() for item in admins if str(item).strip().isdigit()]
    if admins:
        updates.append(("qq", "admins", admins))

    persona = payload.get("persona") or {}
    for key in ("name", "gender", "age", "identity"):
        value = str(persona.get(key) or "").strip()
        if value:
            updates.append(("persona", key, value))
    for key in ("quirks", "interests"):
        value = persona.get(key)
        if isinstance(value, str):
            value = [item.strip() for item in re.split(r"[,，\n]+", value) if item.strip()]
        if isinstance(value, list):
            updates.append(("persona", key, [str(item)[:40] for item in value][:12]))
    traits = persona.get("traits") or {}
    for key in TRAITS:
        if key not in traits:
            continue
        try:
            value = min(0.98, max(0.02, float(traits[key])))
        except (TypeError, ValueError):
            continue
        updates.append(("persona.traits", key, round(value, 2)))

    if updates:
        update_toml(_config(root), updates)

    if self_id.isdigit():
        try:
            from .icon import ensure_avatar_icon

            ensure_avatar_icon(root, self_id)
        except Exception:
            log.debug("生成窗口图标失败", exc_info=True)

    flag = root / "data" / "seed_disabled.flag"
    flag.parent.mkdir(parents=True, exist_ok=True)
    if payload.get("inherit_style") is False:
        flag.write_text("1", encoding="utf-8")
    else:
        flag.unlink(missing_ok=True)

    if payload.get("reset_persona"):
        persona_path = root / "data" / "persona.json"
        if persona_path.exists():
            backup = persona_path.with_name(
                f"persona.json.bak-{time.strftime('%Y%m%d-%H%M%S')}"
            )
            persona_path.replace(backup)

    memories = payload.get("memories") or []
    if isinstance(memories, str):
        memories = memories.splitlines()
    added = _write_memories(root, [str(item) for item in memories])

    restarted = False
    if bot_running(root):
        try:
            subprocess.Popen(
                [sys.executable, str(root / "botctl.py"), "restart"],
                cwd=str(root),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            restarted = True
        except Exception:
            log.exception("重启 Bot 失败")

    return {"ok": True, "memories_added": added, "restarted": restarted}


SHORTCUT_TEMPLATE = """$shell = New-Object -ComObject WScript.Shell
$desktop = [Environment]::GetFolderPath("Desktop")
$startup = [Environment]::GetFolderPath("Startup")
$programs = [Environment]::GetFolderPath("Programs")
$target = "__PYTHONW__"
$icon = "__ICON__"
function Make-Shortcut($dir, $name, $script) {
  $path = Join-Path $dir $name
  $s = $shell.CreateShortcut($path)
  $s.TargetPath = $target
  $s.Arguments = '"' + (Join-Path "__ROOT__" $script) + '"'
  $s.WorkingDirectory = "__ROOT__"
  if ($icon -ne "") { $s.IconLocation = $icon }
  $s.Save()
  $path
}
Make-Shortcut $desktop "AI BOT.lnk" "launch_app.py"
__STARTUP_LINE__
Make-Shortcut $programs "AI BOT.lnk" "AI BOT.exe"
"""


def _set_aumid(lnk: Path) -> bool:
    """给快捷方式写 AppUserModel.ID，任务栏才会按这个应用取图标。"""
    try:
        from win32com.propsys import propsys
    except ImportError:
        log.info("没装 pywin32，任务栏图标可能还是 Python")
        return False
    try:
        store = propsys.SHGetPropertyStoreFromParsingName(
            str(lnk), None, 2, propsys.IID_IPropertyStore
        )
        key = propsys.PSGetPropertyKeyFromName("System.AppUserModel.ID")
        try:
            current = store.GetValue(key).GetValue()
        except Exception:
            current = ""
        if current == AUMID:
            return True
        store.SetValue(key, propsys.PROPVARIANTType(AUMID))
        store.Commit()
        return True
    except Exception:
        log.debug("写 AppUserModelID 失败", exc_info=True)
        return False


def ensure_app_shortcut(root: Path) -> None:
    """确保开始菜单里有带 AppUserModelID 的 AI BOT 快捷方式。"""
    programs = (
        Path(os.environ.get("APPDATA", str(Path.home())))
        / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    )
    lnk = programs / "AI BOT.lnk"
    if not lnk.exists():
        create_shortcuts(root, desktop_only=True)
    if lnk.exists():
        _set_aumid(lnk)


def create_shortcuts(root: Path, desktop_only: bool = False) -> dict[str, Any]:
    """在桌面和启动文件夹里生成 AI BOT 快捷方式（不弹控制台）。"""
    from .icon import icon_path

    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.exists():
        pythonw = Path(sys.executable)
    icon = icon_path(root)
    script = SHORTCUT_TEMPLATE
    script = script.replace("__PYTHONW__", str(pythonw))
    script = script.replace("__ROOT__", str(root))
    script = script.replace("__ICON__", str(icon or ""))
    if desktop_only:
        script = script.replace("__STARTUP_LINE__\n", "").replace(
            "__STARTUP_LINE__", ""
        )
    else:
        script = script.replace(
            "__STARTUP_LINE__",
            'Make-Shortcut $startup "AI BOT.lnk" "launch_bg.py"',
        )
    path = root / "data" / "_make_shortcuts.ps1"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(script, encoding="utf-8-sig")
        result = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-File", str(path)],
            capture_output=True,
            text=True,
            timeout=40,
            creationflags=NO_WINDOW,
        )
        programs = (
            Path(os.environ.get("APPDATA", str(Path.home())))
            / "Microsoft" / "Windows" / "Start Menu" / "Programs"
            / "AI BOT.lnk"
        )
        if programs.exists():
            _set_aumid(programs)
        return {"ok": result.returncode == 0, "output": result.stdout.strip()[-300:]}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        path.unlink(missing_ok=True)


def qq_action(root: Path, action: str) -> dict[str, Any]:
    from .napcat_watch import _napcat_bat, _port_open, kill_napcat, launch, sync_qr

    if action == "restart":
        killed = kill_napcat(root)
        time.sleep(2)
        started = launch(root)
        return {
            "ok": True,
            "killed": killed,
            "message": "已重新拉起，等二维码出现" if started else "刚启动过，等它起来（约十几秒）",
        }
    if action in ("start", "boot"):
        if _port_open(6099) or _port_open(3001):
            sync_qr(root)
            return {"ok": True, "already": True, "message": "NapCat 已经在运行"}
        if _napcat_bat(root) is None:
            return {
                "ok": False,
                "error": "没找到 NapCat，请把一键包解压到 NapCat 文件夹",
            }
        started = launch(root)
        return {
            "ok": True,
            "message": (
                "已发起启动，等二维码出现后扫码"
                if started
                else "NapCat 正在启动或等待扫码；十几秒还没起来就点「重新登录」"
            ),
        }
    sync_qr(root)
    return {"ok": True}


def bot_action(root: Path, action: str) -> dict[str, Any]:
    if action not in ("start", "stop", "restart"):
        return {"ok": False, "error": "unknown action"}
    if action == "stop":
        try:
            subprocess.Popen(
                [sys.executable, str(root / "botctl.py"), "stop"],
                cwd=str(root),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "message": "正在停止"}
    # 启动/重启：同步跑，拿到失败原因再回给看板
    import importlib

    try:
        botctl = importlib.import_module("botctl")
    except Exception as exc:
        return {"ok": False, "error": f"读不到 botctl：{exc}"}
    try:
        if action == "restart":
            botctl.stop()
            code = botctl.start()
        else:
            code = botctl.start()
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    if code == 0:
        return {"ok": True, "message": "已启动"}
    if code == 2:
        return {
            "ok": False,
            "error": "还没填 API Key：先到「2 API」填上 Key，保存后再回来启动。",
        }
    tail = "\n".join(botctl._tail(botctl.CONSOLE_LOG, 6))
    return {"ok": False, "error": "启动失败：" + (tail or "控制台没有输出，看 data/bot.log")}


def qr_path(root: Path) -> Path | None:
    from .napcat_watch import latest_qr, sync_qr

    if sync_qr(root):
        pass
    return latest_qr(root)
