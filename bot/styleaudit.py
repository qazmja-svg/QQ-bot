from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from .config import Config
from .llm import DeepSeekClient, LLMError
from .memory import MemoryStore
from .persona import Persona
from .tokens import usage_bucket
from .util import jaccard, tokenize

log = logging.getLogger("styleaudit")

MAX_FRAGMENTS = 40
FRAGMENT_RE = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9]{2,8}$")
SAFE_FRAGMENTS = {
    "行吧", "好吧", "好好", "好", "嗯", "行", "可以", "没事", "算了", "真的",
    "哈哈", "嗯嗯", "在吗", "晚安", "早安", "谢谢", "随便", "怎么了", "有道理",
}
MIN_MESSAGES = 12
RULE_BAN_RE = re.compile(r"[“”「」『』\"]|啊？|嗯…|哦。|翻到了|突然问")

_LEARNED: list[str] = []
_LOADED = False


def _default_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "style_audit.json"


def _ensure_loaded() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    path = _default_path()
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    fragments = [
        str(item.get("text") if isinstance(item, dict) else item)
        for item in data.get("fragments") or []
    ]
    _LEARNED[:] = [f for f in fragments if FRAGMENT_RE.match(f)][:MAX_FRAGMENTS]


def learned_hits(text: str) -> list[str]:
    if not text:
        return []
    _ensure_loaded()
    return [fragment for fragment in _LEARNED if fragment in text]


def learned_fragments() -> list[str]:
    return list(_LEARNED)


AUDIT_SYSTEM = (
    "你在审自己最近说过的话，找出哪些地方不像人在聊天。"
    "只看结构和姿态，不挑错别字、不挑用词土不土。只输出 JSON，不解释。"
)


class StyleAuditor:
    """让她隔一段时间回看自己说过的话，自己总结哪里在演 AI，并写进说话习惯。"""

    def __init__(
        self,
        cfg: Config,
        store: MemoryStore,
        persona: Persona,
        llm: DeepSeekClient,
        interval_hours: float = 6.0,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.persona = persona
        self.llm = llm
        self.path: Path = cfg.root / "data" / "style_audit.json"
        self.interval = max(1.0, interval_hours) * 3600
        self._lock = asyncio.Lock()
        self._load()

    # ------------------------------------------------------------- persistence

    def _load(self) -> None:
        global _LOADED
        _LOADED = True
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.warning("风格自审文件损坏，先忽略：%s", self.path)
            return
        fragments = [
            str(item.get("text") if isinstance(item, dict) else item)
            for item in data.get("fragments") or []
        ]
        _LEARNED[:] = [f for f in fragments if FRAGMENT_RE.match(f)][:MAX_FRAGMENTS]

    def _save(self, issues: int = 0) -> None:
        payload = {
            "fragments": list(_LEARNED),
            "issues_seen": issues,
            "updated_at": time.time(),
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError as exc:
            log.warning("写风格自审文件失败：%s", exc)

    # ----------------------------------------------------------------- budget

    def _remaining_budget(self) -> int | None:
        life = getattr(self.cfg, "life", None)
        if life is None or not getattr(life, "enabled", False):
            return None
        try:
            spent = int(
                self.store.get_kv(f"life_tokens:{time.strftime('%Y-%m-%d')}", "0") or 0
            )
        except ValueError:
            spent = 0
        return max(0, int(life.daily_token_budget) - spent)

    # ------------------------------------------------------------------ audit

    async def maybe_audit(self) -> None:
        if self._remaining_budget() is not None and self._remaining_budget() < 4000:
            log.info("自主预算不够，先不做语气自审")
            return
        last = float(self.store.get_kv("last_style_audit", "0") or 0)
        if time.time() - last < self.interval:
            return
        await self.audit()

    async def audit(self) -> None:
        async with self._lock:
            try:
                await self._audit_locked()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("语气自审失败")

    async def _audit_locked(self) -> None:
        rows = self.store.recent_bot_messages(120)
        last_id = int(self.store.get_kv("last_style_audit_id", "0") or 0)
        fresh = [row for row in rows if int(row["id"]) > last_id]
        lines: list[str] = []
        seen: set[str] = set()
        for row in fresh:
            for piece in str(row["content"] or "").split("\n"):
                text = piece.strip()
                if len(text) < 4 or text in seen:
                    continue
                seen.add(text)
                lines.append(f"{len(lines) + 1}. {text}")
        if len(lines) < MIN_MESSAGES:
            log.info("自己说的话还不够多（%d 条），这次先不审", len(lines))
            return

        lines = lines[-60:]
        user = f"""下面是我最近说过的话，逐条看，找出不像人在聊天的地方：

{chr(10).join(lines)}

不像人的通常是这几种姿态：
- 先复述对方做了什么（或给对方的情绪起个名字），再给一句评价，像在点评
- 用"如果……早就……"这种对比去说教
- 用一个词、一句格言、一组对仗把事总结掉
- 把后台流程当成聊天内容说出来（轮数、页面、任务、搜索、进度）
- 点评对方是怎么说话的（语气、节奏、收得快不快）
- 每条都是完整、对称、收得干干净净的两句话，像写好的段落
- 情绪上来了还在分析因果、讲道理，而不是先给反应
- 用拟人化的俏皮比喻去劝人（把某件事说成"跟谁较劲"这类）

对每条有明显问题的，写清是哪种姿态，并用一句你会说的话改掉。
另外总结最多 3 条你自己以后要守的规矩：具体、能直接照着做，不要"更自然""更口语化"这种空话。
规矩必须是"遇到什么情况就怎么做"，**一条里不许出现引号、不许引用任何台词或口头禅、不许把某句话当模板**；写不出不带引号的规矩，就少写一条，也不要硬凑。
最后给出最多 5 个你反复说、但其实是套话的短词（2~8 个字，例如某种固定的口头评价），以后不要再用。

只输出 JSON：
{{"issues": [{{"line": "原句", "sign": "哪里不像人", "fix": "改后的说法"}}], "rules": ["..."], "fragments": ["..."]}}"""

        try:
            with usage_bucket("life"):
                data = await self.llm.chat_json(
                    [
                        {"role": "system", "content": AUDIT_SYSTEM},
                        {"role": "user", "content": user},
                    ],
                    temperature=0.35,
                    max_tokens=1600,
                )
        except LLMError as exc:
            log.warning("语气自审调用失败：%s", exc)
            return

        issues = data.get("issues") if isinstance(data.get("issues"), list) else []
        rules = data.get("rules") if isinstance(data.get("rules"), list) else []
        added = self._apply_rules(rules)
        learned = self._apply_fragments(data.get("fragments"), fresh)

        now = time.time()
        self.store.set_kv("last_style_audit", now)
        if fresh:
            self.store.set_kv("last_style_audit_id", max(int(r["id"]) for r in fresh))
        self.persona.save()
        self._save(len(issues))

        summary = (
            f"回看自己 {len(lines)} 句话，挑出 {len(issues)} 处像 AI 的地方"
            + (f"，新禁用 {len(learned)} 个套话" if learned else "")
        )
        self.persona.record("style_audit", summary)
        log.info("语气自审：%s", summary)

    def _apply_rules(self, rules: list[Any]) -> int:
        """自审只提建议，不直接写进人设；规矩由人定，避免把口癖固化。"""
        for raw in rules[:3]:
            text = str(raw or "").strip()
            if not text:
                continue
            log.info("自审建议（未采纳）：%s", text[:60])
        return 0

    def _apply_fragments(self, raw: Any, fresh: list[dict[str, Any]]) -> list[str]:
        global _LEARNED
        if not isinstance(raw, list):
            return []
        bot_lines = [str(row["content"] or "") for row in fresh]
        human = self.store.recent_human_texts(200)
        accepted: list[str] = []
        for item in raw[:5]:
            fragment = str(item or "").strip()
            if not FRAGMENT_RE.match(fragment) or fragment in SAFE_FRAGMENTS:
                continue
            if fragment in _LEARNED:
                continue
            if any(fragment in note["text"] for note in self.persona.style_notes):
                continue
            hits = sum(1 for line in bot_lines if fragment in line)
            if hits < 2:
                continue
            if human and sum(1 for line in human if fragment in line) > len(human) * 0.1:
                continue
            if any(jaccard(set(tokenize(fragment)), set(tokenize(f))) > 0.7 for f in _LEARNED):
                continue
            accepted.append(fragment)
        if accepted:
            _LEARNED = (_LEARNED + accepted)[-MAX_FRAGMENTS:]
        return accepted

    # ---------------------------------------------------------------- schedule

    async def run_scheduler(self) -> None:
        log.info("语气自审已启动：每 %.0f 小时回看一次自己的话", self.interval / 3600)
        await asyncio.sleep(600)
        while True:
            try:
                await self.maybe_audit()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("语气自审调度出错")
            await asyncio.sleep(1800)

    def status(self) -> dict[str, Any]:
        return {
            "fragments": list(_LEARNED),
            "last_audit": self.store.get_kv("last_style_audit", "0"),
            "remaining_budget": self._remaining_budget(),
        }


FEEDBACK_MIN = 8
FEEDBACK_GAP = 45 * 60

SUMMARY_PROMPT = """下面是用户明确标过“像AI”的句子（他嫌的不是错别字，是说话的样子），还有他标过“像人”的句子。

【像AI的】
{bad}

【像人的】
{good}

从“像AI”的那批里找出共同的结构毛病，写成最多 2 条她以后要守的说话规矩。
从“像人”的那批里归纳最多 1 条他认可的样子（说不出来就不写）。

规矩的要求：
- 只写说话方式：句长、节奏、语气轻重；用肯定句写“该说什么样的话、往哪个方向说”，不要写“不铺垫”“不解释”这种评价词；不要写“先…再…”的流程或“当/被/对方…时就…”的条件句；好例子：“夸到具体的事上”，坏例子：“先笑一下，再问出处”；
- 不许出现引号、不许引用任何台词或例句、不许把某句话当模板；
- 不要写“更自然”“更口语化”“有温度”这种空话；
- 不要写人生道理、沟通技巧、价值观；
- 宁可少写一条，也不要硬凑。

只输出 JSON：
{{"rules": ["..."], "why": "一句话说这批句子共同的问题，30字以内"}}"""


def _match_usage(
    text: str, usages: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """评价里的那句话，在最近回复里找最贴近的一条。"""
    if len(text) < 4:
        return None
    best: dict[str, Any] | None = None
    for use in usages:
        use_text = use.get("text") or ""
        if text in use_text or (len(use_text) >= 6 and use_text in text):
            if best is None or len(use_text) < len(best.get("text") or ""):
                best = use
    return best


def apply_style_outcomes(persona: Persona, store: MemoryStore) -> int:
    """把“像人/像AI”的评价结算到当时用到的习惯上，好用的加重，难用的减重。"""
    try:
        rows = store.unapplied_feedback(80)
    except Exception:
        log.debug("读未结算评价失败", exc_info=True)
        return 0
    if not rows:
        return 0
    try:
        usages = store.recent_style_usage(hours=96, limit=400)
    except Exception:
        usages = []
    changed = 0
    for row in rows:
        text = str(row.get("text") or "").strip()
        label = 1 if int(row.get("label") or 0) >= 0 else -1
        matched = _match_usage(text, usages)
        if matched is not None:
            delta = 0.35 if label > 0 else -0.2
            for note_text in matched.get("notes") or []:
                if persona.adjust_style_note(str(note_text), delta):
                    changed += 1
        try:
            store.mark_style_outcome(int(row["id"]))
        except Exception:
            log.debug("标记评价结算失败", exc_info=True)
    if changed:
        removed = persona.prune_style_notes()
        persona.save()
        log.info(
            "说话习惯结算：调整 %d 条权重，清掉 %d 条", changed, removed
        )
    return changed


def decay_style_bank(persona: Persona, store: MemoryStore) -> int:
    """一天一次：久没用到的习惯轻轻变淡，压到底的清掉。"""
    try:
        last = float(store.get_kv("style_decay_at", "0") or 0)
    except ValueError:
        last = 0.0
    if time.time() - last < 86400:
        return 0
    touched = persona.decay_style_weights()
    removed = persona.prune_style_notes()
    store.set_kv("style_decay_at", time.time())
    if touched or removed:
        persona.save()
        log.info("说话习惯衰退：变淡 %d 条，清掉 %d 条", touched, removed)
    return touched


async def summarize_feedback(
    llm: DeepSeekClient,
    persona: Persona,
    store: MemoryStore,
    min_feedback: int = FEEDBACK_MIN,
    gap_minutes: int = 45,
    force: bool = False,
) -> int:
    """把用户点过的评价归纳成 1~2 条新习惯；来源是他的判断，不是她自己。"""
    try:
        bad_rows = store.recent_feedback(-1, 30)
        good_rows = store.recent_feedback(1, 15)
    except Exception:
        return 0
    if not force and len(bad_rows) < max(2, min_feedback):
        return 0
    last_id = int(store.get_kv("fb_summary_last_id", "0") or 0)
    newest = max(int(row["id"]) for row in bad_rows)
    if not force and newest <= last_id:
        return 0
    last_at = float(store.get_kv("fb_summary_at", "0") or 0)
    if not force and time.time() - last_at < max(1, gap_minutes) * 60:
        return 0

    bad = "\n".join(f"- {str(row['text'])[:100]}" for row in bad_rows[:20])
    good = "\n".join(f"- {str(row['text'])[:100]}" for row in good_rows[:10]) or "（还没有）"
    try:
        with usage_bucket("life"):
            data: dict[str, Any] = await llm.chat_json(
                [
                    {
                        "role": "system",
                        "content": "你只输出一个 JSON 对象，不解释，不要代码块。",
                    },
                    {
                        "role": "user",
                        "content": SUMMARY_PROMPT.format(bad=bad, good=good),
                    },
                ],
                temperature=0.3,
                max_tokens=500,
            )
    except LLMError as exc:
        log.warning("评价总结失败：%s", exc)
        return 0

    rules = data.get("rules") if isinstance(data.get("rules"), list) else []
    recent = [str(n.get("text") or "") for n in persona.style_notes[-8:]]
    added = 0
    for raw in rules[:2]:
        rule = str(raw or "").strip()
        if len(rule) < 8 or len(rule) > 60:
            continue
        if RULE_BAN_RE.search(rule):
            log.info("评价总结的规矩带引号或口头禅，不收：%s", rule[:40])
            continue
        tokens = set(tokenize(rule))
        if any(jaccard(tokens, set(tokenize(old))) > 0.45 for old in recent if old):
            continue
        if persona.add_style_note(rule, origin="feedback"):
            added += 1

    store.set_kv("fb_summary_last_id", newest)
    store.set_kv("fb_summary_at", time.time())
    if added:
        persona.save()
        why = str(data.get("why") or "").strip()[:60]
        persona.record("feedback", f"从评价里总结：{why or '归纳出新的说法'}")
        log.info("评价总结：新增 %d 条习惯", added)
    else:
        log.info("评价总结：这次没归纳出可用的规矩")
    return added
