"""生成可上传的干净发布目录：只留代码、脚本和训练好的说话习惯。

密钥、聊天记录、浏览器登录态、NapCat 二进制、向量模型都不会进发布包。
用法：python tools/make_release.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "release" / "QQBot"

FILES = (
    "run.py",
    "botctl.py",
    "dashboard.py",
    "dashboard.bat",
    "dashboard_window.bat",
    "launch_app.py",
    "launch_bg.py",
    "启动.bat",
    "AI BOT.exe",
    "创建快捷方式.bat",
    "requirements.txt",
    "config.example.toml",
    "README.md",
    "SETUP.md",
    "安装.bat",
    "start_all.bat",
    "start_all.ps1",
    "start_bot.bat",
    "stop_bot.bat",
    "zhu_tray.ps1",
    "autostart_install.ps1",
    "autostart_remove.ps1",
    "tieba_login.bat",
    "set_napcat_password.ps1",
)

PATCHES = {
    "bot/config.py": (
        ('initial_prompt: str = "小满，小明，QQ聊天"', 'initial_prompt: str = "QQ 聊天"'),
        ('_str(d.get("initial_prompt"), "小满，小明，QQ聊天")', '_str(d.get("initial_prompt"), "QQ 聊天")'),
        (
            'avatar_query: str = "金发双马尾 冰蓝眼睛 二次元 少女 头像 插画"',
            'avatar_query: str = "二次元 少女 头像 插画"',
        ),
    ),
    "botctl.py": (
        ("python botctl.py alias add 小明 123456", "python botctl.py alias add 小明 123456"),
    ),
    "set_napcat_password.ps1": (
        ('[string]$Account = "10001"', '[string]$Account = ""'),
    ),
    "start_all.ps1": (
        (
            '    $fallback = "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\pythonw.exe"\n'
            "    if (Test-Path $fallback) { $pythonw = $fallback }",
            "    $fallback = Join-Path $env:LOCALAPPDATA \"Programs\\Python\\Python312\\pythonw.exe\"\n"
            "    if (Test-Path $fallback) { $pythonw = $fallback }",
        ),
    ),
    "README.md": (
        (r"C:\Users\user", r"C:\Users\<你的用户名>"),
        ("123456789", "123456789"),
        ("小明", "小明"),
        ("小明", "群友A"),
    ),
    "zhu_tray.ps1": (
        ('$root = "D:\\ChatBot"', "$root = Split-Path -Parent $MyInvocation.MyCommand.Path"),
        (
            '$python = "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\python.exe"',
            '$python = (Get-Command python.exe -ErrorAction SilentlyContinue).Source',
        ),
        (
            '$pythonw = "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\pythonw.exe"',
            '$pythonw = (Get-Command pythonw.exe -ErrorAction SilentlyContinue).Source',
        ),
        ('$iconPath = Join-Path $root "data\\zhu.ico"', '$iconPath = Join-Path $root "zhu.ico"'),
    ),
}


def clean() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)


def copy_files() -> None:
    for name in FILES:
        source = ROOT / name
        if source.exists():
            shutil.copy2(source, OUT / name)
        else:
            print(f"跳过（不存在）：{name}")


def copy_bot() -> None:
    target = OUT / "bot"
    target.mkdir(parents=True, exist_ok=True)
    for source in (ROOT / "bot").glob("*.py"):
        shutil.copy2(source, target / source.name)


def copy_tools() -> None:
    (OUT / "tools").mkdir(parents=True, exist_ok=True)
    for name in (
        "fetch_model.py", "start_napcat.py", "make_icon.py",
        "make_shortcuts.py", "build_launcher.py", "launcher.cs",
        "make_portable.py",
    ):
        source = ROOT / "tools" / name
        if source.exists():
            shutil.copy2(source, OUT / "tools" / name)


def seed_notes() -> int:
    target = OUT / "data"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("persona_presets.json", "seed_scenes.json", "world.json"):
        source = ROOT / "data" / name
        if source.exists():
            shutil.copy2(source, target / name)
        else:
            print(f"提示：没有 {name}")
    persona = ROOT / "data" / "persona.json"
    if not persona.exists():
        return 0
    data = json.loads(persona.read_text(encoding="utf-8"))
    import re

    banned = re.compile(
        r"直说|不饶|讨饶|回一句|说一句|接一句|顶一句|补一句|带一句|"
        r"一句|话短|语气放平|说完就收|不辩解"
    )
    notes = [
        str(item.get("text") or "").strip()
        for item in data.get("style_notes") or []
        if isinstance(item, dict)
        and str(item.get("text") or "").strip()
        and not banned.search(str(item.get("text") or ""))
    ]
    (target / "seed_style_notes.json").write_text(
        json.dumps(
            {
                "version": 1,
                "note": "首次启动时若人格还没有说话习惯，会从这里继承；删掉本文件就不继承。",
                "notes": notes,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return len(notes)


def copy_docs() -> None:
    target = OUT / "docs"
    target.mkdir(parents=True, exist_ok=True)
    mapping = {
        "说人话.md": "说人话.md",
        "小满-世界设定.md": "世界设定模板.md",
    }
    for src, dst in mapping.items():
        source = ROOT / "docs" / src
        if source.exists():
            shutil.copy2(source, target / dst)


def copy_napcat_installer() -> None:
    source = ROOT / "NapCat" / "NapCat.Shell.Windows.OneKey.zip"
    if not source.exists():
        print("提示：没有 NapCat 一键包，发布包里不会带自动安装")
        return
    target = OUT / "NapCat"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target / source.name)


def patch_files() -> None:
    for name, rules in PATCHES.items():
        path = OUT / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for old, new in rules:
            if old not in text:
                print(f"提示：{name} 里没找到待替换内容：{old[:40]}")
                continue
            text = text.replace(old, new)
        path.write_text(text, encoding="utf-8")


def main() -> int:
    clean()
    copy_files()
    copy_bot()
    copy_tools()
    copy_docs()
    copy_napcat_installer()
    patch_files()
    count = seed_notes()
    icon = ROOT / "data" / "zhu.ico"
    if icon.exists():
        shutil.copy2(icon, OUT / "zhu.ico")
    total = sum(
        path.stat().st_size for path in OUT.rglob("*") if path.is_file()
    )
    print(f"发布目录：{OUT}")
    print(f"继承的说话习惯：{count} 条")
    print(f"文件数：{sum(1 for p in OUT.rglob('*') if p.is_file())}，大小：{total / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
