"""本地调参器：让 2048 的策略参数靠对局结果自己变好。

纯本地计算，不花 token；在独立进程里跑，避免拖慢聊天的事件循环。
每次实验记进 trials 账本，采纳的策略写回 2048_policy.json 并留历史，可回滚。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .game2048 import Local2048Session
from .memory import MemoryStore

log = logging.getLogger("tuner")

DOMAIN = "2048"
DEFAULTS = {
    "gain": 3.0,
    "empty": 8.0,
    "corner": 2.0,
    "mono": 1.0,
    "depth": 2.0,
    "spawn_sample": 8.0,
}
RANGES = {
    "gain": (1.0, 6.0),
    "empty": (3.0, 20.0),
    "corner": (0.0, 6.0),
    "mono": (0.0, 4.0),
}
SETTINGS = {
    "enabled": True,
    "minutes": 15,
    "games": 20,
    "candidates": 12,
    "hour": 4,
    "min_gain": 60,
}


class _FakeStore:
    def get_kv(self, key: str, default: str = "") -> str:
        return default

    def set_kv(self, key: str, value: Any) -> None:
        return None


class _FakePersona:
    name = "调参"

    def render_card(self) -> str:
        return ""

    def appraise(self, *args: Any, **kwargs: Any) -> None:
        return None


class _FakeLLM:
    async def chat_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}


def _policy_path(root: Path) -> Path:
    return root / "data" / "games" / "2048_policy.json"


def _history_path(root: Path) -> Path:
    return root / "data" / "games" / "2048_policy_history.jsonl"


def _settings_path(root: Path) -> Path:
    return root / "data" / "games" / "2048_tuner.json"


def load_settings(root: Path) -> dict[str, Any]:
    data = dict(SETTINGS)
    try:
        raw = json.loads(_settings_path(root).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return data
    if isinstance(raw, dict):
        for key in data:
            if key in raw:
                data[key] = raw[key]
    return data


def load_policy(root: Path) -> dict[str, float]:
    policy = dict(DEFAULTS)
    try:
        raw = json.loads(_policy_path(root).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return policy
    if not isinstance(raw, dict):
        return policy
    for key in policy:
        try:
            policy[key] = float(raw.get(key, policy[key]))
        except (TypeError, ValueError):
            pass
    return policy


def write_policy(root: Path, policy: dict[str, float]) -> None:
    path = _policy_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(tmp, path)


def _session(root: Path) -> Local2048Session:
    cfg = SimpleNamespace(
        root=root,
        game=SimpleNamespace(),
        life=SimpleNamespace(),
    )
    return Local2048Session(
        cfg, _FakeStore(), _FakePersona(), _FakeLLM(), None, "tuner"
    )


def play_game(session: Local2048Session, seed: int, max_moves: int = 4000) -> int:
    random.seed(seed)
    session.board.reset()
    moves = 0
    while not session.board.over and moves < max_moves:
        direction = session._pick_direction()
        if direction is None:
            break
        session.board.move(direction)
        moves += 1
    return session.board.score


def evaluate(
    root: Path, policy: dict[str, float], seeds: list[int]
) -> list[int]:
    """在临时目录里用给定参数跑几局，返回分数。"""
    work = Path(tempfile.mkdtemp(prefix="2048tune-"))
    try:
        write_policy(work, policy)
        session = _session(work)
        return [play_game(session, seed) for seed in seeds]
    finally:
        import shutil

        shutil.rmtree(work, ignore_errors=True)


def _mutate(
    base: dict[str, float], rng: random.Random
) -> dict[str, float]:
    """一次只动一个参数：一次改四个，等于什么都没说明。"""
    cand = dict(base)
    key = rng.choice(list(RANGES))
    low, high = RANGES[key]
    value = base[key] * math.exp(rng.gauss(0.0, 0.3))
    cand[key] = round(min(high, max(low, value)), 2)
    return cand


def _append_history(root: Path, item: dict[str, Any]) -> None:
    path = _history_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(item, ensure_ascii=False) + "\n")


def run_tuning(
    root: Path,
    minutes: float | None = None,
    games: int | None = None,
    candidates: int | None = None,
    seed_base: int | None = None,
) -> dict[str, Any]:
    settings = load_settings(root)
    minutes = float(minutes if minutes is not None else settings["minutes"])
    games = max(2, int(games if games is not None else settings["games"]))
    candidates = int(
        candidates if candidates is not None else settings["candidates"]
    )
    min_gain = float(settings.get("min_gain", 120))
    store = MemoryStore(root / "data" / "bot.db")
    base = load_policy(root)
    if seed_base is None:
        seed_base = int(time.time()) % 100000
    depth = int(base.get("depth", 2))
    if depth >= 3:
        games = min(games, 2)
    dev_seeds = [seed_base + i for i in range(games)]
    val_seeds = [seed_base + 500 + i for i in range(games)]
    deadline = time.time() + max(1.0, minutes) * 60.0
    rng = random.Random(seed_base)

    log.info(
        "开始调参：%.0f 分钟，开发/验证各 %d 局，最多 %d 个候选，当前参数 %s",
        minutes,
        games,
        candidates,
        base,
    )
    base_dev = evaluate(root, base, dev_seeds)
    base_dev_mean = sum(base_dev) / len(base_dev)
    base_val = evaluate(root, base, val_seeds)
    base_val_mean = sum(base_val) / len(base_val)
    log.info(
        "基线：开发 %s（%.0f），验证 %s（%.0f）",
        base_dev,
        base_dev_mean,
        base_val,
        base_val_mean,
    )

    accepted = 0
    tried = 0
    while tried < candidates and time.time() < deadline:
        cand = _mutate(base, rng)
        if cand == base:
            continue
        if time.time() + 15 > deadline:
            break
        tried += 1
        try:
            scores = evaluate(root, cand, dev_seeds)
        except Exception:
            log.exception("候选评估失败：%s", cand)
            continue
        mean = sum(scores) / len(scores)
        wins = sum(1 for a, b in zip(scores, base_dev) if a > b)
        margin = max(min_gain, 0.02 * max(1.0, base_dev_mean))
        ok = (
            mean >= base_dev_mean + margin
            and wins >= max(2, (len(dev_seeds) + 1) // 2)
        )
        note = f"dev wins={wins}/{len(scores)} margin={margin:.0f}"
        prev_dev_mean = base_dev_mean
        prev_val_mean = base_val_mean
        val_mean: float | None = None
        val_wins = 0
        val_scores: list[int] = []
        if ok:
            # 开发集过了还不算数，换一批从没见过的种子再验一遍
            try:
                val_scores = evaluate(root, cand, val_seeds)
            except Exception:
                log.exception("验证评估失败：%s", cand)
                val_scores = []
            if val_scores:
                val_mean = sum(val_scores) / len(val_scores)
                val_wins = sum(1 for a, b in zip(val_scores, base_val) if a > b)
                val_margin = max(min_gain, 0.02 * max(1.0, prev_val_mean))
                need = max(2, int(math.ceil(len(val_seeds) * 0.55)))
                ok = (
                    val_mean >= prev_val_mean + val_margin
                    and val_wins >= need
                )
                note += (
                    f" val wins={val_wins}/{len(val_scores)}"
                    f" ({val_mean:.0f} vs {prev_val_mean:.0f})"
                )
            else:
                ok = False
        store.add_trial(
            DOMAIN,
            cand,
            base,
            "avg_score",
            val_mean if val_mean is not None else mean,
            prev_val_mean if val_mean is not None else prev_dev_mean,
            len(val_seeds if val_mean is not None else dev_seeds),
            ok,
            note=note,
        )
        log.info(
            "候选 %d：%s → 开发 %.0f，验证 %s（赢 %d/%d）%s",
            tried,
            {k: cand[k] for k in ("gain", "empty", "corner", "mono")},
            mean,
            f"{val_mean:.0f}" if val_mean is not None else "—",
            val_wins,
            len(val_seeds) if val_mean is not None else 0,
            "采纳" if ok else "放弃",
        )
        if not ok:
            continue
        _append_history(
            root,
            {
                "ts": time.time(),
                "params": cand,
                "baseline": base,
                "dev_scores": scores,
                "val_scores": val_scores,
                "dev_mean": mean,
                "val_mean": val_mean,
            },
        )
        write_policy(root, cand)
        base = cand
        base_dev = scores
        base_dev_mean = mean
        if val_scores:
            base_val = val_scores
            base_val_mean = val_mean if val_mean is not None else mean
        accepted += 1

    summary = {
        "tried": tried,
        "accepted": accepted,
        "policy": base,
    }
    log.info("调参结束：试了 %d 个，采纳 %d 个，当前参数 %s", tried, accepted, base)
    return summary


def rollback(root: Path) -> dict[str, float] | None:
    """把策略退回上一次采纳前的参数。"""
    path = _history_path(root)
    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError:
        return None
    for line in reversed(lines):
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        baseline = item.get("baseline")
        if isinstance(baseline, dict) and baseline:
            write_policy(root, {k: float(v) for k, v in baseline.items()})
            return baseline
    return None


async def tuner_scheduler(root: Path) -> None:
    """每天在空闲时段跑一次本地调参；失败不重试，第二天再说。"""
    while True:
        try:
            settings = load_settings(root)
            if not settings.get("enabled", True):
                await asyncio.sleep(1800)
                continue
            today = time.strftime("%Y-%m-%d")
            store = MemoryStore(root / "data" / "bot.db")
            last = store.get_kv("tuner_last_day", "")
            hour = int(settings.get("hour", 4))
            if today == last or time.localtime().tm_hour < hour:
                await asyncio.sleep(1800)
                continue
            minutes = int(settings.get("minutes", 15))
            log.info("开始后台调参：%d 分钟", minutes)
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            flags = 0
            if os.name == "nt":
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "bot.tuner",
                "--minutes",
                str(minutes),
                cwd=str(root),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                creationflags=flags,
            )
            try:
                out, _ = await asyncio.wait_for(
                    proc.communicate(), timeout=minutes * 60 + 300
                )
            except asyncio.TimeoutError:
                proc.kill()
                out, _ = await proc.communicate()
                log.warning("调参超时，已结束")
            text = (out or b"").decode("utf-8", "replace").strip()
            if text:
                log.info("调参输出：%s", text[-400:].replace("\n", " | "))
            store.set_kv("tuner_last_day", today)
        except Exception:
            log.exception("后台调参出错")
        await asyncio.sleep(1800)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="2048 本地调参")
    parser.add_argument("--minutes", type=float, default=None)
    parser.add_argument("--games", type=int, default=None)
    parser.add_argument("--candidates", type=int, default=None)
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-6s %(name)s %(message)s",
        datefmt="%H:%M:%S",
    )
    root = Path(args.root).resolve()
    if args.rollback:
        policy = rollback(root)
        if not policy:
            print("没有可回滚的记录")
            return 1
        print("已回滚到：", policy)
        return 0
    run_tuning(
        root,
        minutes=args.minutes,
        games=args.games,
        candidates=args.candidates,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
