"""生成自带 Python 运行时的便携版：解压后双击就用，不需要装 Python。

用法：python tools/make_portable.py [--no-model]
输出：release/AI BOT 便携版/ 和 release/AI BOT 便携版.zip
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "release" / "QQBot"
OUT = ROOT / "release" / "AI BOT 便携版"
CACHE = ROOT / "build_cache"
PY_VERSION = "3.12.10"
PY_ZIP = f"python-{PY_VERSION}-embed-amd64.zip"
PY_URLS = (
    f"https://cdn.npmmirror.com/binaries/python/{PY_VERSION}/{PY_ZIP}",
    f"https://mirrors.huaweicloud.com/python/{PY_VERSION}/{PY_ZIP}",
    f"https://www.python.org/ftp/python/{PY_VERSION}/{PY_ZIP}",
)
PIP_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
EXTRA = ("onnxruntime", "numpy", "tokenizers")


def download_python() -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE / PY_ZIP
    if target.exists() and zipfile.is_zipfile(target):
        print(f"已有 {target.name}")
        return target
    target.unlink(missing_ok=True)
    for url in PY_URLS:
        print(f"下载 {url}")
        try:
            with urllib.request.urlopen(url, timeout=45) as resp, target.open("wb") as handle:
                shutil.copyfileobj(resp, handle)
            if zipfile.is_zipfile(target):
                print(f"完成 {target.stat().st_size / 1024 / 1024:.1f} MB")
                return target
            print("下载不完整，换下一个源")
        except Exception as exc:
            print(f"失败：{exc}")
        target.unlink(missing_ok=True)
    raise SystemExit("Python 运行时下载失败，检查网络")


def extract_runtime(archive: Path) -> Path:
    runtime = OUT / "runtime"
    if runtime.exists():
        shutil.rmtree(runtime)
    runtime.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(runtime)
    return runtime


def install_deps(runtime: Path) -> None:
    site = runtime / "Lib" / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    req = ROOT / "requirements.txt"
    python = sys.executable
    args = [
        python, "-m", "pip", "install", "--upgrade", "--no-warn-script-location",
        "--target", str(site),
        "-i", PIP_INDEX,
        "-r", str(req), *EXTRA,
    ]
    print("安装依赖到运行时（第一次会慢几分钟）…")
    result = subprocess.run(args)
    if result.returncode != 0:
        raise SystemExit("依赖安装失败")


def fix_pth(runtime: Path) -> None:
    candidates = sorted(runtime.glob("python3*._pth"))
    if not candidates:
        raise SystemExit("运行时里没找到 ._pth")
    pth = candidates[0]
    pth.write_text(
        "python312.zip\n.\nLib\\site-packages\nimport site\n",
        encoding="utf-8",
    )
    print(f"已写 {pth.name}")


def copy_app() -> None:
    if not SRC.exists():
        raise SystemExit("没有 release/QQBot，先跑 python tools/make_release.py")
    for item in SRC.iterdir():
        target = OUT / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


def copy_model() -> None:
    source = ROOT / "data" / "models" / "bge-small-zh"
    if not source.exists():
        print("没有本地向量模型，跳过（语义记忆会退回关键词）")
        return
    target = OUT / "data" / "models" / "bge-small-zh"
    target.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if item.is_file():
            shutil.copy2(item, target / item.name)
    size = sum(p.stat().st_size for p in target.iterdir() if p.is_file())
    print(f"已带向量模型 {size / 1024 / 1024:.1f} MB")


def build_launcher() -> None:
    csc = next(
        (path for path in (
            r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
            r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe",
        ) if Path(path).exists()),
        None,
    )
    if csc is None:
        print("没有 csc.exe，沿用旧启动器（可能找不到 runtime）")
        return
    icon = ROOT / "data" / "bot.ico"
    if not icon.exists():
        icon = ROOT / "data" / "zhu.ico"
    target = OUT / "AI BOT.exe"
    args = [
        csc, "-nologo", "-target:winexe", f"-out:{target}",
        f"-win32icon:{icon}", "-r:System.Windows.Forms.dll",
        str(ROOT / "tools" / "launcher.cs"),
    ]
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        raise SystemExit("启动器编译失败")
    print(f"已编译 {target.name}")


def write_notes() -> None:
    (OUT / "使用说明.txt").write_text(
        "AI BOT 便携版\n"
        "========================================\n\n"
        "1. 解压到一个正常文件夹（路径别带奇怪符号）\n"
        "2. 双击 AI BOT.exe\n"
        "3. 打开后点「设置」：挑个人设模板，或者写一句话让模型帮你写完整；\n"
        "   填自己的 DeepSeek API Key；扫码登录一个 QQ 小号；点「保存并生效」\n"
        "4. QQ 功能需要先装 NapCat：https://github.com/NapNeko/NapCatQQ/releases\n\n"
        "第一次运行如果被 SmartScreen 拦，点「更多信息」→「仍要运行」。\n"
        "API Key 只保存在本机，费用走你自己的 DeepSeek 账户。\n",
        encoding="utf-8-sig",
    )


def make_zip() -> Path:
    target = ROOT / "release" / "AI BOT 便携版.zip"
    if target.exists():
        target.unlink()
    print("压缩中…")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                z.write(path, (Path("AI BOT") / path.relative_to(OUT)).as_posix())
    print(f"压缩包：{target}（{target.stat().st_size / 1024 / 1024:.0f} MB）")
    return target


def main() -> int:
    with_model = "--no-model" not in sys.argv
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    archive = download_python()
    runtime = extract_runtime(archive)
    copy_app()
    install_deps(runtime)
    fix_pth(runtime)
    build_launcher()
    write_notes()
    if with_model:
        copy_model()
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"便携目录：{OUT}（{total / 1024 / 1024:.0f} MB）")
    make_zip()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
