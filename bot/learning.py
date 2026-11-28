from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from typing import Any

from .config import Config
from .llm import DeepSeekClient, LLMError
from .memory import MemoryStore
from .persona import Persona
from .profiles import profile_text
from .style_edit import review_writing
from .styleaudit import (
    apply_style_outcomes,
    decay_style_bank,
    summarize_feedback,
)
from .util import clamp, clean_reply, friendly_time, in_quiet_hours

log = logging.getLogger("learning")

ALLOWED_KINDS = {"fact", "preference", "episode", "relation", "opinion"}

THOUGHT_SMELL_RE = re.compile(
    r"说到底|不是.{1,10}而是|仿佛|像.{1,8}一样|某种(?:程度|意义)|命运的齿轮|"
    r"这一刻|不禁|某一刻|像是|似乎在|内心深处|说起来|归根结底"
)


def THOUGHT_OK(text: str, min_len: int = 10) -> bool:
    text = (text or "").strip()
    if len(text) < min_len or len(text) > 160:
        return False
    if text.count("，") + text.count("。") > 4:
        return False
    return not THOUGHT_SMELL_RE.search(text)

GROUP_BAN_RE = re.compile(
    r"省略号|标点|表情|先应一声|先回一句|先接一句|口癖|语气词"
)


class Learner:
    """反思 + 自主思考：把聊天沉淀成记忆，让性格和说话方式慢慢变化。"""

    def __init__(
        self, cfg: Config, store: MemoryStore, persona: Persona, llm: DeepSeekClient
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.persona = persona
        self.llm = llm
        self._reflect_locks: dict[str, asyncio.Lock] = {}
        self._reflect_tasks: dict[str, asyncio.Task] = {}
        self._last_save = time.time()
        self._last_trim = time.time()
        self.last_thought_at = 0.0
        self.social: Any | None = None

    # ---------------------------------------------------------------- triggers

    def note_user_message(self, scope: str) -> None:
        count = self.store.bump_kv(f"unreflected:{scope}")
        if count >= self.cfg.learning.reflect_every_messages:
            self.maybe_reflect(scope)

    def maybe_reflect(self, scope: str) -> None:
        task = self._reflect_tasks.get(scope)
        if task is not None and not task.done():
            return
        self._reflect_tasks[scope] = asyncio.create_task(self._reflect_guarded(scope))

    async def _reflect_guarded(self, scope: str) -> None:
        try:
            await self.reflect(scope)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("整理 %s 的记忆时出错", scope)
        finally:
            self._reflect_tasks.pop(scope, None)

    # --------------------------------------------------------------- reflection

    async def reflect(self, scope: str) -> None:
        lock = self._reflect_locks.setdefault(scope, asyncio.Lock())
        async with lock:
            last = float(self.store.get_kv(f"last_reflect:{scope}", "0") or 0)
            if time.time() - last < 90:
                return
            messages = self.store.recent_messages(scope, 40)
            user_messages = [m for m in messages if m["role"] == "user"]
            if len(user_messages) < 3:
                self.store.set_kv(f"unreflected:{scope}", 0)
                return

            users: dict[str, str] = {}
            for msg in user_messages:
                uid = str(msg["speaker_id"])
                users.setdefault(uid, str(msg["speaker_name"] or uid))
            nicknames = "、".join(f"{uid}({name})" for uid, name in users.items())

            group_profile = (
                self.store.get_profile(scope) if scope.startswith("group:") else None
            )
            user_profiles = {
                uid: self.store.get_profile(f"user:{uid}") for uid in users
            }
            profile_lines: list[str] = []
            if scope.startswith("group:"):
                profile_lines.append(
                    "这个群：" + profile_text(group_profile, "（还没写过）")
                )
            for uid, name in users.items():
                profile_lines.append(
                    f"{uid}({name})：" + profile_text(user_profiles[uid], "（还没写过）")
                )
            profile_block = "\n".join(profile_lines) or "（还没有画像）"

            existing = self.store.recent_memories(scope=scope, limit=12)
            existing_lines = "\n".join(
                f"- [{m['kind']}] {m['text']}" for m in existing if m["kind"] != "thought"
            ) or "（还没有）"
            self_memories = self.store.recent_memories(
                scope=scope, subject="self", limit=6
            )
            self_lines = "\n".join(
                f"- {m['text'][:110]}"
                for m in self_memories
                if m["kind"] != "thought"
            ) or "（最近没看到什么）"

            transcript = []
            for msg in messages[-36:]:
                content = str(msg["content"]).replace("\n", " ")[:200]
                speaker = self.persona.name if msg["role"] == "bot" else msg["speaker_name"]
                transcript.append(f"{speaker}：{content}")

            traits = "、".join(f"{k}={v:.2f}" for k, v in self.persona.traits.items())
            system = (
                f"你是{self.persona.name}。现在没人跟你说话，你在翻刚才的聊天记录，"
                "整理长期记忆、更新对自己的认识。你不是助手，不要写总结报告。"
                "只输出一个 JSON 对象，不要解释，不要代码块。"
            )
            interests = "、".join(
                f"{topic}={weight:.2f}"
                for topic, weight in sorted(
                    self.persona.interests.items(), key=lambda item: item[1], reverse=True
                )[:10]
            ) or "（还没有）"
            user = f"""【你现在的性格参数】{traits}
【你此刻的心情】{self.persona.mood_label()}
【你现在在意的东西（权重0~1）】{interests}
【你对自己的理解】{self.persona.self_narrative or '（还没写过）'}
【你最近的说话习惯】{'; '.join(n['text'] for n in self.persona.style_notes[-8:]) or '（还没有）'}

【说话方式学习】
- 留意聊天里真正像人说话的地方：口头禅、语气词、半截话、具体用词、突然岔开。
- 学来的是你自己的风格，不是模仿对方；保持傲娇的分寸：嘴硬完要回一句真的，不学纯冷、纯损的说法。
- style_notes 最多 2 条，写具体用词/节奏，不要写“更自然”“更口语化”这种空话。
- 不要把损人、阴阳、扎人的说法收成习惯；对方听不下去的，不学。
- 不要学“不是A而是B”的对仗、对联式警句和“说到底／本质上”这类总结词；发现自己在用，就改成直说。
- 不要学一个词定性的短评（“这个狠”“我服”“绝了”“有道理”）和抽象大词（“价值”“本质”“底层逻辑”）；要学就学具体说法。
- 被指出问题时，学到的是具体改法，不要把“行，我认”“直接认”这类认错话本身收成口头禅。
- 不要学市井词、江湖腔、评书腔（甩、揣、手痒、拍桌、拿捏、整活）；只有对方自己这么说、语境合适时才跟一句，拿不准就用普通词。
- 不要学把天聊死的收口（“就那样？”“还行吧？”“随便”）；别人问什么就先答什么，别把话堵死。
- 不要学“半截卡在这儿”这种把对话当实物的说法；劝人说话就一句“想说就说”，不要补解释。
- 不要学格言式总结（“A比B强”“谁不会X，Y才Z”“才顶用”）和“接话/接住话”这种沟通教练词；想听就说“你说，我听着”。
- 可以学对方边想边说的停顿和改口（嗯……、等下、不对），一条消息最多一处；不要学“这个问题很有意思”这种 AI 思考腔。
- 不要把动词升级成扒、扔、塞、掏、捞、挖来给抽象东西加戏；找段子就写找，发给我就写发。
- 不要学儿化音、京腔（这儿、玩儿、事儿、点儿、可…着呢）和“攒着”；只有对方自己这么说时才跟。段子说“存着/留着”。
- 不要学把三件事塞一句、技术黑话和“那种感觉/这个事”这种模糊指代；学短句、具体、先说结论。
- 可以学对方短促的答应/收口方式（好好、好好好、行行、成、好吧），单独回也行；但不要学“好的”“收到”“没问题”这种客服腔。

【你目前的画像（群和人，可以更新，没变化就留空）】
{profile_block}

【已有记忆，不要重复】
{existing_lines}

【你最近自己看到/经历的事】
{self_lines}

【刚才的聊天】
{chr(10).join(transcript)}

【可以使用的 subject】self、{nicknames}
（subject 是这条记忆属于谁；关于群聊本身、没有具体对象的事写 "global"）

只输出下面这个结构的 JSON：
{{
  "memories": [
    {{"kind": "fact|preference|episode|relation|opinion", "subject": "self 或 QQ号 或 global", "text": "一句话，60字以内", "importance": 0.6}}
  ],
  "trait_delta": {{"warmth": 0.0, "snark": 0.0, "curiosity": 0.0, "patience": 0.0, "pride": 0.0, "playfulness": 0.0, "directness": 0.0, "moodiness": 0.0, "mischief": 0.0}},
  "style_notes": ["具体的说话习惯变化，30字以内"],
  "self_narrative": "如果对自己的认识变了，写50-200字新版本；否则空字符串",
  "mood_delta": {{"valence": 0.0, "irritation": 0.0, "energy": 0.0}},
  "interest_changes": {{"游戏": 0.05, "新话题": 0.3}},
  "interest_keywords": {{"世界赛": ["S16", "Faker", "T1"]}},
  "scope_summary": "这段聊天最近的前情，50~150字；没有变化就空字符串",
  "relationships": [{{"user_id": "QQ号", "affinity_delta": 0.0, "impression": "对TA的新印象，40字以内"}}],
  "group_profile": {{"summary": "长期群画像：把旧画像和这次的新观察合并，写这个群稳定在聊什么、气氛、在意什么；没有新增就空字符串", "recent": "最近几天的变化，30字内，没有就空", "evidence": "这次看到的一条具体事例，30字内", "share_ok": true, "share_topics": ["这个群会接的话题"], "tone": "群里的说话风格", "likes": ["群友爱聊的"], "dislikes": ["群友反感的"]}},
  "user_profiles": [{{"user_id": "QQ号", "summary": "长期人物画像：把旧画像和这次的新观察合并，保留以前确认过的性格、说话方式、在意的事；没有新增就空字符串", "recent": "最近这段时间的状态/变化，30字内，没有就空", "evidence": "这次看到的一条具体事例，30字内", "likes": ["他在意的"], "dislikes": ["他反感的"], "tone": "他说话的特点", "proactive_ok": true}}]
}}

规则：
1. 记忆最多 6 条，只记长期有用的（身份、喜好、约定、重要事件、稳定看法），不记寒暄和整段对话复述；只写聊天里明确出现的事，不推测、不补全，不确定就不写。不要把你自己说过的话、猜的、开玩笑的当成事实；fact 只能来自对方明确说的、或图片/资料里确实看到的。你编的书名、设定、数字不要记。
2. subject 只能是列出的 QQ号、self 或 global，不能编造。
3. trait_delta 每项在 -0.03 ~ 0.03 之间，只有聊天里确实体现出变化时才给，否则全 0。
3b. mood_delta 每项在 -0.02 ~ 0.02 之间；普通聊天不要动精力，只有明显被鼓舞/被消耗时才写，否则全 0。
4. style_notes 最多 2 条，只写“说话方式”：句长、节奏、接话顺序、夸人/拒绝/吐槽的分寸、语气词密度。用肯定句写“她会怎么做”，不要写“不铺垫”“不解释”“不绕”这种评价词。不要写“遇到什么情况就回什么”的固定应对，也不要写“先…再…”的流程或“当/被/对方…时就…”的条件句；只写“该说什么样的话、往哪个方向说”。好例子：“夸到具体的事上，不空夸”；坏例子：“先笑一下，再问出处”。不要带台词、引号或具体句子，也不要写“更自然”“更口语化”这种空话。
5. self_narrative 不要每次都改，只有自我认知真的变了才写。
6. impression 要像人话，不要写“该用户”。
7. 没有可记的就让 memories 为空数组，不要硬凑。
8. interest_changes 是兴趣权重的增减：聊得投入、反复出现的话题 +0.05~0.15；开始觉得无聊的 -0.05~0.15；全新的、你确实被勾起兴趣的话题给 0.3~0.5 的初始权重。每次最多改 3 个；已有话题单项不超过 ±0.2。没有变化就给空对象。
9. group_profile 只在群聊里写。summary 是**长期群画像**：在旧画像基础上补充/修正，60~200 字，保留以前就成立的东西；没有新认识就空字符串，不要用最近几句重写。recent 写最近几天的变化；evidence 写这次看到的一条具体事例。
10. user_profiles 只写上面列出的 QQ 号。summary 是**长期人物画像**：结合旧画像和这次观察，保留稳定性格、说话方式、在意的事，40~200 字；没有新认识就空字符串，不要只看最近几句话重写。recent 写最近状态（30 字内）；evidence 写一条具体事例（30 字内）。
11. 画像只是你自己的观察，不要编造隐私，不确定就写“看起来”“好像”。别写“该用户”。
12. share_ok / proactive_ok 默认 true，只有聊天里明确表现出反感，才写 false。
13. interest_keywords 只写专有名词：选手、战队、赛事、游戏、作品、角色、梗名；不要写“比赛、选手、游戏、好玩”这种泛词。每个兴趣最多 6 个，没有就空对象。
14. 只有聊天里或你最近看到的内容里确实出现、且和该兴趣相关的专有名词才写；不确定是不是同一个人/队就不要写。
15. scope_summary 只写这个会话最近的前情：在聊什么、我上一句是什么立场/结论、有什么没做完的事或约定。50~150字，给下次回复用；没有变化就空字符串，不要写别的会话，也不要把你自己编的细节写成事实。"""

            data = await self.llm.chat_json(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.35,
                max_tokens=2200,
            )

            memory_count = self._apply_memories(scope, users, data.get("memories"))
            changes = self.persona.apply_reflection(
                data, max_delta=self.cfg.learning.max_trait_delta
            )
            keyword_count = self._apply_interest_keywords(
                data.get("interest_keywords")
            )
            relation_count = self._apply_relationships(users, data.get("relationships"))
            profile_count = self._apply_profiles(scope, users, data)
            scope_summary = str(data.get("scope_summary") or "").strip()
            if scope_summary:
                self.store.set_kv(
                    f"chat_summary:{scope}", scope_summary[:400]
                )
            self.persona.save()

            self.store.set_kv(f"unreflected:{scope}", 0)
            self.store.set_kv(f"last_reflect:{scope}", time.time())
            summary = (
                f"{scope} 整理完成：{memory_count} 条新记忆，{relation_count} 条关系更新"
                + (f"，{profile_count} 份画像" if profile_count else "")
                + (f"，{keyword_count} 个兴趣关联词" if keyword_count else "")
                + (f"，性格变化：{'；'.join(changes)}" if changes else "")
            )
            self.persona.record("reflect_summary", summary, {"scope": scope})
            log.info(summary)

    def _merge_profile(
        self,
        subject: str,
        kind: str,
        patch: dict[str, Any],
        nickname: str = "",
    ) -> bool:
        old = self.store.get_profile(subject) or {}
        old_summary = str(old.get("summary") or "").strip()
        summary = str(patch.get("summary") or "").strip()[:300]
        # 长期画像：新摘要太短或没写，就保留旧的，不用最近几句话覆盖
        if len(summary) < 20:
            summary = old_summary
        data = dict(old.get("data") or {})
        data.setdefault("first_seen", time.strftime("%Y-%m-%d"))
        recent = str(patch.get("recent") or "").strip()[:120]
        if recent:
            data["recent"] = recent
            data["recent_at"] = time.strftime("%Y-%m-%d")
        evidence = str(patch.get("evidence") or "").strip()[:80]
        if evidence:
            items = data.get("evidence")
            items = items if isinstance(items, list) else []
            if evidence not in items:
                items.append(evidence)
            data["evidence"] = items[-6:]
        for key in ("likes", "dislikes", "share_topics"):
            raw = patch.get(key)
            if not isinstance(raw, list):
                continue
            values = [str(item).strip()[:40] for item in raw if str(item).strip()]
            if not values:
                continue
            # 长期画像：新旧合并，不把以前喜欢的东西整个冲掉
            current = data.get(key)
            current = current if isinstance(current, list) else []
            merged: list[str] = []
            for item in list(current) + values:
                if item and item not in merged:
                    merged.append(item)
            data[key] = merged[:8]
        for key in ("tone", "share_style"):
            value = patch.get(key)
            if isinstance(value, str) and value.strip():
                data[key] = value.strip()[:120]
        for key in ("share_ok", "proactive_ok"):
            if isinstance(patch.get(key), bool):
                data[key] = patch[key]
        if nickname:
            data["nickname"] = nickname[:40]
        if not summary and not data:
            return False
        data["updates"] = int(data.get("updates") or 0) + 1
        if summary == old_summary and data == (old.get("data") or {}):
            return False
        self.store.save_profile(subject, kind, summary, data)
        return True

    def _apply_profiles(
        self, scope: str, users: dict[str, str], data: dict[str, Any]
    ) -> int:
        count = 0
        if scope.startswith("group:"):
            patch = data.get("group_profile")
            if isinstance(patch, dict) and self._merge_profile(scope, "group", patch):
                count += 1
        raw = data.get("user_profiles")
        if isinstance(raw, list):
            for item in raw[:8]:
                if not isinstance(item, dict):
                    continue
                uid = str(item.get("user_id") or "").strip()
                if uid not in users:
                    continue
                if self._merge_profile(
                    f"user:{uid}", "user", item, nickname=users[uid]
                ):
                    count += 1
        return count

    def _apply_interest_keywords(self, raw: Any) -> int:
        if not isinstance(raw, dict):
            return 0
        count = 0
        for topic, values in list(raw.items())[:6]:
            if not isinstance(values, list):
                continue
            count += self.persona.add_interest_keywords(str(topic), values[:6])
        return count

    def _apply_memories(
        self, scope: str, users: dict[str, str], raw: Any
    ) -> int:
        if not isinstance(raw, list):
            return 0
        count = 0
        for item in raw[:8]:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind") or "fact").lower()
            if kind not in ALLOWED_KINDS:
                kind = "fact"
            text = str(item.get("text") or "").strip()
            if not text or len(text) > 300:
                continue
            subject_raw = str(item.get("subject") or "global").strip()
            if subject_raw == "self":
                subject: str | None = "self"
                memory_scope: str | None = None
            elif subject_raw in users:
                subject = subject_raw
                memory_scope = None
            elif subject_raw in {"global", "群聊", ""}:
                subject = None
                memory_scope = scope
            else:
                continue
            try:
                importance = clamp(float(item.get("importance", 0.5)), 0.1, 0.95)
            except (TypeError, ValueError):
                importance = 0.5
            if self.store.add_memory(
                text=text,
                kind=kind,
                subject=subject,
                scope=memory_scope,
                importance=importance,
                source="reflect",
                visibility=self.store.visibility_for(scope),
                origin_scope=scope,
            ) is not None:
                count += 1
        return count

    def _apply_relationships(self, users: dict[str, str], raw: Any) -> int:
        if not isinstance(raw, list):
            return 0
        count = 0
        for item in raw[:4]:
            if not isinstance(item, dict):
                continue
            uid = str(item.get("user_id") or "").strip()
            if uid not in users:
                continue
            try:
                delta = clamp(float(item.get("affinity_delta", 0.0)), -0.15, 0.15)
            except (TypeError, ValueError):
                delta = 0.0
            impression = str(item.get("impression") or "").strip()[:120] or None
            if delta == 0.0 and not impression:
                continue
            self.store.update_user(uid, affinity_delta=delta, impression=impression)
            count += 1
        return count

    # ----------------------------------------------------------- 自主思考/学习

    async def autonomous_thought(self) -> None:
        self.persona.tick()
        recent = self.store.recent_memories(visibility="global", limit=20)
        seeds = [
            f"[{m['kind']}] {m['text']}"
            for m in recent
            if m["kind"] != "thought"
        ][:4]
        topics = self.cfg.learning.curiosity_topics
        cursor = int(self.store.get_kv("thought_cursor", "0") or 0)
        topic = topics[cursor % len(topics)] if topics else "自己最近在想什么"
        self.store.set_kv("thought_cursor", cursor + 1)

        previous = [m["text"] for m in self.store.recent_thoughts(5)]
        previous_block = "\n".join(f"- {t[:120]}" for t in previous) or "（之前没想过什么）"

        system = (
            f"{self.persona.render_card()}\n\n"
            "现在你一个人待着，没有别人看着。你不是在回复谁，只是在心里想事情。"
        )
        user = f"""现在是 {friendly_time(with_date=True)}。
你脑子里冒出的话题：{topic}
最近还留在你心里的：{'; '.join(seeds) or '没什么特别的'}

你之前想过的（别重复，可以接着往下想）：
{previous_block}

写一句或两句，40~90 字，像在手机备忘录里随手打的一行字，不是在写日记。

要求：
- 说一件具体的事或一个具体的抱怨，不要泛泛地谈"人生""记忆""存在"；
- 不用比喻，不用排比，不用反问句，不总结，不升华，不留金句；
- 不要"说到底、不是……而是、仿佛、像……一样、某种程度上、命运的齿轮"这类写法；
- 可以碎、可以没头没尾、可以说一半，但要是你会真的冒出来的念头；
- 不提自己是 AI。

只输出这句话。"""

        text = await self.llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=1.05,
            max_tokens=260,
        )
        text = clean_reply(text, self.persona.name)
        text = text.strip("“”\"'").strip()
        if not THOUGHT_OK(text, min_len=10):
            log.info("随想太像文章，让她重说一句：%s", text[:60])
            retry = user + "\n\n上一版太像文章了，重写一句更短、更白的。"
            try:
                text = await self.llm.chat(
                    [{"role": "system", "content": system}, {"role": "user", "content": retry}],
                    temperature=1.0,
                    max_tokens=160,
                )
            except LLMError as exc:
                log.warning("随想重说失败：%s", exc)
                return
            text = clean_reply(text, self.persona.name).strip("“”\"'").strip()
        if text:
            text = await review_writing(
                self.llm, self.persona, text, "随想"
            )
        if not THOUGHT_OK(text, min_len=8):
            log.warning("随想两版都不像话，丢弃：%s", text[:80])
            return
        text = text[:220]
        self.store.add_memory(
            text=text,
            kind="thought",
            subject="self",
            scope=None,
            importance=0.45 + min(len(text) / 600.0, 0.25),
            source="thought",
            visibility="private",
        )
        self.persona.reflect_thought(text)
        self.persona.record("thought", text)
        self.persona.save()
        if self.social is not None:
            try:
                await self.social.maybe_post(
                    text, kind="thought", title="独处随想"
                )
            except Exception:
                log.exception("发空间时出错")
        self.store.set_kv("last_thought", time.time())
        self.store.bump_kv(f"thoughts:{time.strftime('%Y-%m-%d')}")
        self.last_thought_at = time.time()
        log.info("独处随想：%s", text.replace("\n", " ")[:120])

    # ---------------------------------------------------------------- scheduler

    def apply_style_deletions(self) -> int:
        """看板上点了删除的说话习惯，在这里落到人格里。"""
        path = self.cfg.root / "data" / "style_delete.jsonl"
        if not path.exists():
            return 0
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return 0
        path.unlink(missing_ok=True)
        texts: set[str] = set()
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = str(item.get("text") or "").strip()
            if text:
                texts.add(text)
        if not texts:
            return 0
        before = len(self.persona.style_notes)
        self.persona.style_notes = [
            note for note in self.persona.style_notes
            if str(note.get("text")) not in texts
        ]
        removed = before - len(self.persona.style_notes)
        if removed:
            self.persona.save()
            self.persona.record("style_delete", f"从看板删掉 {removed} 条说话习惯")
            log.info("从看板删掉 %d 条说话习惯", removed)
        return removed

    async def _maybe_think(self) -> None:
        if self.cfg.learning.max_thoughts_per_day <= 0:
            return
        if in_quiet_hours(self.cfg.learning.quiet_hours):
            return
        now = time.time()
        last_raw = self.store.get_kv("last_thought", "")
        if not last_raw:
            self.store.set_kv("last_thought", now - self.cfg.learning.thought_interval_minutes * 60 + 300)
            return
        try:
            last = float(last_raw)
        except ValueError:
            last = 0.0
        if now - last < self.cfg.learning.thought_interval_minutes * 60:
            return
        today = self.store.get_kv(f"thoughts:{time.strftime('%Y-%m-%d')}", "0")
        try:
            if int(today) >= self.cfg.learning.max_thoughts_per_day:
                return
        except ValueError:
            pass
        await self.autonomous_thought()

    async def _reflect_pending(self) -> None:
        now = time.time()
        for row in self.store.pending_reflections():
            scope = row["scope"]
            count = int(row["count"])
            idle = now - float(row["last_ts"] or now)
            threshold = self.cfg.learning.reflect_every_messages
            if count >= threshold or (
                count >= 3 and idle >= self.cfg.learning.reflect_idle_minutes * 60
            ):
                try:
                    await self.reflect(scope)
                except LLMError as exc:
                    log.warning("反思调用失败：%s", exc)
                except Exception:
                    log.exception("反思 %s 失败", scope)

    async def run_scheduler(self) -> None:
        if not getattr(self.cfg.learning, "enabled", True):
            log.info("学习模块已关闭")
            return
        log.info(
            "学习调度已启动：每 %d 条消息整理一次，每 %d 分钟独处想事情",
            self.cfg.learning.reflect_every_messages,
            self.cfg.learning.thought_interval_minutes,
        )
        while True:
            try:
                self.persona.tick()
                self.apply_style_deletions()
                removed = self.persona.prune_script_style_notes()
                sleepy = self.persona.prune_sleepy_style_notes()
                blunt = self.persona.prune_blunt_style_notes()
                if removed or sleepy or blunt:
                    self.persona.save()
                    log.info(
                        "清掉 %d 条固定结构、%d 条困睡、%d 条短句直怼习惯",
                        removed,
                        sleepy,
                        blunt,
                    )
                apply_style_outcomes(self.persona, self.store)
                decay_style_bank(self.persona, self.store)
                force_fb = (
                    self.store.get_kv("feedback_summary_now", "0") == "1"
                )
                if force_fb:
                    self.store.set_kv("feedback_summary_now", "0")
                await summarize_feedback(
                    self.llm,
                    self.persona,
                    self.store,
                    min_feedback=self.cfg.learning.feedback_min,
                    gap_minutes=self.cfg.learning.feedback_minutes,
                    force=force_fb,
                )
                await self.learn_from_groups()
                await self._reflect_pending()
                await self._maybe_think()
                if self.store.get_kv("consolidate_now", "0") == "1":
                    self.store.set_kv("consolidate_now", "0")
                    await self.consolidate_memory(force=True)
                else:
                    await self.consolidate_memory()
                if time.time() - self._last_save > 300:
                    self.persona.save()
                    self._last_save = time.time()
                if time.time() - self._last_trim > 6 * 3600:
                    self.store.trim()
                    self._last_trim = time.time()
                    log.info("已清理过旧的聊天流水")
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("学习调度出错")
            await asyncio.sleep(60)

    # ------------------------------------------------------------ 群友说话

    GROUP_LEARN_GAP = 90 * 60
    GROUP_MIN_MESSAGES = 12
    GROUP_MIN_SPEAKERS = 3

    async def learn_from_groups(self) -> int:
        """看群里的人怎么说话，只学说话方式，不学内容，也不学某一个人的口癖。"""
        if not hasattr(self, "_rule_re"):
            from .styleaudit import RULE_BAN_RE

            self._rule_re = RULE_BAN_RE
        now = time.time()
        last = float(self.store.get_kv("group_learn_at", "0") or 0)
        if now - last < self.GROUP_LEARN_GAP:
            return 0
        scopes = self.store.active_group_scopes(7)
        if not scopes:
            return 0
        cursor = int(self.store.get_kv("group_learn_cursor", "0") or 0)
        scope = scopes[cursor % len(scopes)]
        self.store.set_kv("group_learn_cursor", cursor + 1)
        rows = self.store.recent_messages(scope, 150)
        humans = [
            row
            for row in rows
            if row["role"] == "user" and len(str(row["content"] or "").strip()) >= 4
        ]
        speakers = {str(row["speaker_id"]) for row in humans}
        if len(humans) < self.GROUP_MIN_MESSAGES or len(speakers) < self.GROUP_MIN_SPEAKERS:
            return 0
        last_id = int(self.store.get_kv(f"group_learn_id:{scope}", "0") or 0)
        newest = int(humans[-1]["id"])
        if newest <= last_id:
            return 0

        transcript = "\n".join(
            f"{str(row['speaker_name'] or row['speaker_id'])[:12]}：{str(row['content'])[:80]}"
            for row in humans[-70:]
        )
        recent_notes = "；".join(
            str(n.get("text") or "") for n in self.persona.style_notes[-10:]
        ) or "（还没有）"
        prompt = f"""下面是群里几个人在闲聊。你要学的是“他们怎么说话”，不是学他们说什么。

{transcript}

你现在的说话习惯：{recent_notes}

只归纳 1~2 条能长期用的说话方式，而且必须是**不止一个人**也这么说的，不能是某一个人的口癖。
要求：
- 只写方式：句长、接话顺序、答应和收口的语气、调侃的分寸；不要写成“遇到什么就回什么”的固定应对，也不要写“先…再…”的流程或“当/被/对方…时就…”的条件句；
- 不许出现引号、不许引用任何原句或固定台词；
- 不学骂人、地域、性别对立、荤段子、广告、复读刷屏、饭圈黑话；
- 不学内容、不学梗、不学他们讨论的事；
- 已经有的习惯不要重复写；
- 所有人群聊里都有的通用节奏不算（比如先简短应一声再补一句），要写这群人**特有**的；
- 换成别的群也成立的说法，太通用，别写；
- 没有合适的就返回空数组，不要硬凑。

只输出 JSON：
{{"patterns": ["..."], "why": "一句话说明这群人说话的特点，20字以内"}}"""
        try:
            data = await self.llm.chat_json(
                [
                    {"role": "system", "content": "你只输出一个 JSON 对象，不解释，不要代码块。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
                max_tokens=500,
            )
        except LLMError as exc:
            log.warning("学群友说话失败：%s", exc)
            return 0

        from .util import jaccard as _jaccard, tokenize as _tokenize

        patterns = data.get("patterns") if isinstance(data.get("patterns"), list) else []
        group_notes = [
            n for n in self.persona.style_notes if n.get("origin") == "group"
        ]
        if len(group_notes) >= 3:
            oldest = min(group_notes, key=lambda n: float(n.get("ts") or 0))
            self.persona.style_notes.remove(oldest)
            log.info("群友习惯已满 3 条，先换掉最早那条：%s", oldest.get("text"))
        existing = [str(n.get("text") or "") for n in self.persona.style_notes]
        added = 0
        for raw in patterns[:1]:
            text = str(raw or "").strip()
            if len(text) < 8 or len(text) > 40 or text.count("，") > 2:
                continue
            if GROUP_BAN_RE.search(text) or self._rule_re.search(text):
                log.info("群友习惯带引号或口头禅，不收：%s", text[:40])
                continue
            tokens = set(_tokenize(text))
            if any(_jaccard(tokens, set(_tokenize(old))) > 0.45 for old in existing if old):
                continue
            if self.persona.add_style_note(text, origin="group"):
                existing.append(text)
                added += 1

        self.store.set_kv("group_learn_at", now)
        self.store.set_kv(f"group_learn_id:{scope}", newest)
        if added:
            self.persona.save()
            why = str(data.get("why") or "").strip()[:40]
            self.persona.record("group", f"跟群友学说话：{why or '归纳出新的说法'}")
            log.info("跟群友学说话：新增 %d 条（%s）", added, why or "-")
        else:
            log.info("跟群友学说话：这次没挑到能用的")
        return added

    async def consolidate_memory(self, force: bool = False) -> int:
        """睡眠整理：把最近的情景记忆浓缩成更长期的语义记忆，原情景慢慢淡出。"""
        now = time.time()
        if not force:
            last = float(self.store.get_kv("last_consolidate", "0") or 0)
            if now - last < 20 * 3600:
                return 0
            if not in_quiet_hours(self.cfg.learning.quiet_hours):
                # 安静时段整理，别在聊天时插进来
                return 0
        cutoff = now - 7 * 86400
        rows = self.store.conn.execute(
            "SELECT id, subject, kind, text, importance, created_at FROM memories"
            " WHERE region = 'episodic' AND created_at > ?"
            " ORDER BY importance DESC, id DESC LIMIT 60",
            (cutoff,),
        ).fetchall()
        if len(rows) < 12:
            self.store.set_kv("last_consolidate", now)
            return 0

        lines = []
        subjects: set[str] = set()
        for row in rows:
            subject = str(row["subject"] or "global")
            subjects.add(subject)
            lines.append(f"- [{subject}] {str(row['text'])[:100]}")
        prompt = f"""下面是最近一周发生过的事（情景记忆），很碎。

{chr(10).join(lines)}

把这些经历里**长期成立**的东西提炼出来，最多 4 条：
- 只写稳定的：这个人的习惯、偏好、长期态度、反复发生的事；
- 一次性的、偶然的、当天的情绪不要写；
- 不要编，原记录里没有的不要补；
- subject 只能用：{('、'.join(sorted(subjects))) or 'self 或 global'}。

只输出 JSON：
{{"memories": [{{"kind": "fact|preference|relation|opinion", "subject": "上面的某个", "text": "一句话，40字内", "importance": 0.6}}]}}"""
        try:
            data = await self.llm.chat_json(
                [
                    {"role": "system", "content": "你只输出一个 JSON 对象，不解释。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=700,
            )
        except LLMError as exc:
            log.warning("睡眠整理失败：%s", exc)
            return 0

        added = 0
        items = data.get("memories") if isinstance(data.get("memories"), list) else []
        for item in items[:4]:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()[:120]
            subject = str(item.get("subject") or "global").strip()
            kind = str(item.get("kind") or "fact").strip()
            if len(text) < 6 or kind not in ALLOWED_KINDS:
                continue
            if subject not in subjects and subject not in ("self", "global"):
                continue
            try:
                importance = float(item.get("importance") or 0.6)
            except (TypeError, ValueError):
                importance = 0.6
            added_id = self.store.add_memory(
                text,
                kind=kind,
                subject=subject,
                scope=None,
                importance=min(0.8, max(0.5, importance)),
                source="consolidate",
            )
            if added_id:
                added += 1

        # 原情景降低权重，让它慢慢淡出，而不是删掉
        ids = [int(row["id"]) for row in rows]
        with self.store.conn:
            self.store.conn.executemany(
                "UPDATE memories SET importance = MAX(0.05, importance * 0.85)"
                " WHERE id = ?",
                [(item_id,) for item_id in ids],
            )
        self.store.set_kv("last_consolidate", now)
        await self._merge_duplicates()
        try:
            from .closers import learn_from_history

            await learn_from_history(self.store, self.cfg.root, llm=self.llm)
        except Exception:
            log.debug("收尾语学习失败", exc_info=True)
        if added:
            log.info("睡眠整理：%d 条情景浓缩成 %d 条长期记忆", len(rows), added)
            self.persona.record(
                "consolidate", f"睡眠整理：{len(rows)} 条情景 → {added} 条长期记忆"
            )
        return added

    async def _merge_duplicates(self) -> None:
        """睡眠整理时顺手合并一组语义重复的记忆，一次只来一组。"""
        try:
            groups = self.store.duplicate_groups(threshold=0.92, max_groups=1)
        except Exception:
            log.debug("找重复记忆失败", exc_info=True)
            return
        if not groups:
            return
        group = groups[0]
        texts = [str(item.get("text") or "") for item in group[:4]]
        body = "\n".join(f"- {text}" for text in texts)
        prompt = (
            "下面是同一个人的重复记忆，合成一条，保留人名、数字、时间，"
            "不超过 80 字，不要加原文没有的内容。\n"
            '只输出 JSON：{"merged": "..."}\n' + body
        )
        try:
            data = await self.llm.chat_json(
                [
                    {"role": "system", "content": "你只输出一个 JSON 对象。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=200,
            )
        except LLMError:
            return
        merged = str(data.get("merged") or "").strip()
        if not merged:
            return
        head = group[0]
        self.store.merge_memories(
            [int(item["id"]) for item in group],
            merged,
            kind=str(head.get("kind") or "fact"),
            subject=head.get("subject"),
            scope=head.get("scope"),
            importance=max(float(item.get("importance") or 0.5) for item in group),
        )
        log.info("记忆去重：%d 条合成一条：%s", len(group), merged[:40])

    def status(self) -> dict[str, Any]:
        return {
            "reflecting": [s for s, t in self._reflect_tasks.items() if not t.done()],
            "thoughts_today": self.store.get_kv(f"thoughts:{time.strftime('%Y-%m-%d')}", "0"),
        }

    async def close(self) -> None:
        for task in list(self._reflect_tasks.values()):
            task.cancel()
        if self._reflect_tasks:
            await asyncio.gather(*self._reflect_tasks.values(), return_exceptions=True)
        self.persona.save()
