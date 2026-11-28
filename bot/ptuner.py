"""主动消息的慢速调参：按周看“发出去有没有被接住”，再决定频率。

社交结果没法像 2048 那样离线重放，所以这里不做随机搜索，而是每周一次：
- 上个周期的策略有没有变差 → 变差就退回改之前的参数；
- 有足够样本就按回复率微调一次间隔，下一周继续观察。
每次复盘都记进 trials，参数写进 data/proactive_policy.json，热加载生效。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from .config import load_config
from .memory import MemoryStore

log = logging.getLogger("ptuner")

DOMAIN = "proactive"
POLICY_KEYS = (
    "base_interval_minutes",
    "min_interval_minutes",
    "max_interval_minutes",
    "followup_chance",
    "daily_limit",
    "target_affinity",
)
SETTINGS = {
    "enabled": True,
    "period_days": 7,
    "min_sent": 8,
    "min_days": 5,
}


def _settings_path(root: Path) -> Path:
    return root / "data" / "proactive_tuner.json"


def _policy_path(root: Path) -> Path:
    return root / "data" / "proactive_policy.json"


def _history_path(root: Path) -> Path:
    return root / "data" / "proactive_policy_history.jsonl"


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


def load_policy(root: Path) -> dict[str, Any]:
    """config.toml 当底，proactive_policy.json 覆盖。"""
    cfg = load_config(root / "config.toml")
    p = cfg.proactive
    policy = {key: getattr(p, key) for key in POLICY_KEYS}
    try:
        raw = json.loads(_policy_path(root).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return policy
    if not isinstance(raw, dict):
        return policy
    for key in POLICY_KEYS:
        if key not in raw:
            continue
        try:
            if key in {"followup_chance", "target_affinity"}:
                policy[key] = round(max(0.0, min(float(raw[key]), 1.0)), 3)
            else:
                policy[key] = int(raw[key])
        except (TypeError, ValueError):
            pass
    return policy


def write_policy(root: Path, policy: dict[str, Any]) -> None:
    path = _policy_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(tmp, path)


def _append_history(root: Path, item: dict[str, Any]) -> None:
    path = _history_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(item, ensure_ascii=False) + "\n")


def propose(
    policy: dict[str, Any], stats: dict[str, Any], min_gain: int = 0
) -> tuple[dict[str, Any], str]:
    """根据这周的回复情况，只动一个旋钮。"""
    p = dict(policy)
    rate = float(stats.get("reply_rate") or 0.0)
    sent_per_day = float(stats.get("sent_per_day") or 0.0)
    limit = max(1, int(p.get("daily_limit") or 1))
    changed = ""
    if rate < 0.30 and sent_per_day >= max(2.0, limit * 0.4):
        p["base_interval_minutes"] = int(
            round(int(p["base_interval_minutes"]) * 1.2)
        )
        changed = "回复率偏低，先把间隔拉长"
    elif rate > 0.60 and sent_per_day < limit * 0.6:
        p["base_interval_minutes"] = int(
            round(int(p["base_interval_minutes"]) * 0.85)
        )
        changed = "回复率不错，可以稍微勤一点"
    low = int(p.get("min_interval_minutes") or 60)
    high = int(p.get("max_interval_minutes") or 300)
    p["base_interval_minutes"] = max(
        low, min(int(p["base_interval_minutes"]), max(low, high))
    )
    return p, changed


def run_review(
    root: Path,
    force: bool = False,
    period_days: float | None = None,
    min_sent: int | None = None,
) -> dict[str, Any]:
    settings = load_settings(root)
    period_days = float(
        period_days if period_days is not None else settings["period_days"]
    )
    min_sent = int(min_sent if min_sent is not None else settings["min_sent"])
    min_days = float(settings.get("min_days", 5))
    store = MemoryStore(root / "data" / "bot.db")

    now = time.time()
    start = float(store.get_kv("ptuner_period_start", "0") or 0)
    if start <= 0:
        store.set_kv("ptuner_period_start", now)
        log.info("主动调参：开始记录本周数据")
        return {"status": "started"}
    elapsed = now - start
    if not force and elapsed < period_days * 86400:
        return {"status": "waiting", "days": elapsed / 86400}

    stats = store.proactive_stats(start, now)
    days = max(elapsed / 86400, 1.0 / 24.0)
    if stats["sent"] < min_sent or days < min_days:
        log.info(
            "主动调参：样本不足（%d 条 / %.1f 天），再攒攒",
            stats["sent"],
            days,
        )
        return {"status": "insufficient", **stats}

    policy = load_policy(root)
    last_change: dict[str, Any] = {}
    try:
        raw = store.get_kv("ptuner_last_change", "")
        last_change = json.loads(raw) if raw else {}
    except (TypeError, json.JSONDecodeError):
        last_change = {}
    try:
        base_score = float(store.get_kv("ptuner_base_score", "0") or 0)
    except ValueError:
        base_score = 0.0

    score = float(stats["replied_per_day"])
    action = "keep"
    note = (
        f"发出 {stats['sent']} 条，接住 {stats['replied']} 条"
        f"（{stats['reply_rate']:.0%}），投诉 {stats['complaints']} 条"
    )

    if (
        last_change
        and base_score > 0
        and score < base_score * 0.8
        and stats["complaints"] == 0
    ):
        # 改完反而更差，退回改之前
        previous = last_change.get("from") or {}
        if isinstance(previous, dict) and previous:
            write_policy(root, {k: previous[k] for k in POLICY_KEYS if k in previous})
            _append_history(
                root,
                {
                    "ts": now,
                    "action": "rollback",
                    "policy": previous,
                    "score": score,
                    "base_score": base_score,
                },
            )
            store.set_kv("ptuner_last_change", "")
            action = "rollback"
            note += f"；比上周 {base_score:.1f} 差，已退回"
            new_policy = previous
            accepted = False
        else:
            new_policy = policy
            accepted = False
    else:
        new_policy, changed = propose(policy, stats)
        accepted = new_policy != policy and bool(changed)
        if accepted:
            write_policy(root, new_policy)
            _append_history(
                root,
                {
                    "ts": now,
                    "action": "change",
                    "from": policy,
                    "to": new_policy,
                    "score": score,
                    "reason": changed,
                },
            )
            store.set_kv(
                "ptuner_last_change",
                json.dumps({"from": policy, "to": new_policy, "at": now}),
            )
            store.set_kv("ptuner_base_score", score)
            note += f"；{changed}，下一周看效果"
        else:
            note += "；这周先不动"

    store.add_trial(
        DOMAIN,
        new_policy,
        policy,
        "replied_per_day",
        score,
        base_score if base_score > 0 else None,
        stats["sent"],
        accepted,
        note=note,
    )
    store.set_kv("ptuner_period_start", now)
    store.set_kv(
        "ptuner_last_stats",
        json.dumps(stats, ensure_ascii=False),
    )
    log.info(
        "主动复盘：%s；下周参数间隔 %d 分钟",
        note,
        new_policy["base_interval_minutes"],
    )
    return {"status": action, "stats": stats, "policy": new_policy, "note": note}


def rollback(root: Path) -> dict[str, Any] | None:
    store = MemoryStore(root / "data" / "bot.db")
    try:
        raw = store.get_kv("ptuner_last_change", "")
        change = json.loads(raw) if raw else {}
    except (TypeError, json.JSONDecodeError):
        change = {}
    previous = change.get("from") if isinstance(change, dict) else None
    if not isinstance(previous, dict) or not previous:
        return None
    write_policy(root, {k: previous[k] for k in POLICY_KEYS if k in previous})
    store.set_kv("ptuner_last_change", "")
    return previous


async def ptuner_scheduler(root: Path) -> None:
    while True:
        try:
            settings = load_settings(root)
            if settings.get("enabled", True):
                run_review(root)
        except Exception:
            log.exception("主动调参复盘出错")
        await asyncio.sleep(6 * 3600)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="主动消息周复盘")
    parser.add_argument("--root", default=".")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--period-days", type=float, default=None)
    parser.add_argument("--min-sent", type=int, default=None)
    parser.add_argument("--rollback", action="store_true")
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
            print("没有可回滚的主动消息参数")
            return 1
        print("已回滚到：", policy)
        return 0
    result = run_review(
        root,
        force=args.force,
        period_days=args.period_days,
        min_sent=args.min_sent,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
