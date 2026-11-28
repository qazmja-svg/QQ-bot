"""技能库：让她把“做成过的一件事”存成可复用的浏览器步骤。

只允许浏览器动作白名单，不碰文件、命令和支付；学成的技能存在
data/skills/*.json，失败三次自动停用，避免死磕一个坏步骤。
"""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Any

from .llm import LLMError
from .memory import MemoryStore
from .persona import Persona
from .util import jaccard, tokenize

log = logging.getLogger("skills")

ALLOWED_ACTIONS = {
    "browser_search",
    "browser_open",
    "browser_read",
    "browser_digest",
    "browser_click",
    "browser_type",
    "browser_press",
    "browser_back",
}
MAX_STEPS = 6
MAX_CONSECUTIVE_FAILURES = 3

PLAN_PROMPT = """你要把一件事拆成浏览器上的具体步骤，存成以后能重复用的技能。

可用动作（只能从这些里选，不要发明新动作）：
- {"action": "browser_search", "query": "搜索词"}：打开搜索结果页
- {"action": "browser_open", "url": "https://..."}：打开一个网址
- {"action": "browser_read"}：读当前页面的文字
- {"action": "browser_digest"}：把当前页面压成摘要
- {"action": "browser_click", "target": "页面上的文字或按钮"}：点一下
- {"action": "browser_type", "target": "输入框提示文字", "text": "要输入的内容"}：输入
- {"action": "browser_press", "key": "Enter"}：按键
- {"action": "browser_back"}：后退

要求：
- 最多 6 步，越直接越好。优先一步到位：能用站内网址就直接 browser_open；不确定再用一次 browser_search，然后 browser_read。
- 不要安排“搜索→点进站点→再在站内输入”这种长链，页面元素名字经常对不上，容易停在首页。
- 常用直达网址（{topic} 会替换成当天的话题）：
  - 贴吧吧主页：https://tieba.baidu.com/f?kw={topic}
  - 贴吧搜帖：https://tieba.baidu.com/f/search/res?ie=utf-8&qw={topic}
  - B 站搜索：https://search.bilibili.com/all?keyword={topic}
  - 通用搜索：https://www.bing.com/search?q={topic}
- URL 必须是 http/https；不要编不存在的固定网址。
- 最后一步要能看到能验证的内容（browser_read 或 browser_digest）。
- verify 用一句中文写清“看到什么算成功”，要具体，比如“页面里出现帖子和回复数”。

只输出 JSON：
{"steps": [{"action": "browser_search", "query": "..."}], "verify": "..."}"""

JUDGE_PROMPT = """判断这次浏览器操作有没有完成目标。

目标：{goal}
成功标准：{verify}

最后看到的页面内容：
{text}

只输出 JSON：{{"ok": true 或 false, "why": "20字以内说明"}}"""


def _now_id() -> str:
    return f"skill_{int(time.time())}_{random.randint(100, 999)}"


class SkillLibrary:
    def __init__(
        self,
        root: Path,
        store: MemoryStore,
        llm: Any,
        browser: Any,
        persona: Persona | None = None,
    ) -> None:
        self.root = root
        self.store = store
        self.llm = llm
        self.browser = browser
        self.persona = persona
        self.dir = root / "data" / "skills"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.dir / "history.jsonl"

    # ------------------------------------------------------------- persistence

    def load_all(self) -> list[dict[str, Any]]:
        skills: list[dict[str, Any]] = []
        for path in sorted(self.dir.glob("skill_*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict) and data.get("id"):
                data["_path"] = str(path)
                skills.append(data)
        return skills

    def get(self, skill_id: str) -> dict[str, Any] | None:
        for skill in self.load_all():
            if skill.get("id") == skill_id:
                return skill
        return None

    def save(self, skill: dict[str, Any]) -> None:
        path = self.dir / f"{skill['id']}.json"
        tmp = path.with_suffix(".tmp")
        payload = {k: v for k, v in skill.items() if not k.startswith("_")}
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp.replace(path)

    def _history(self, item: dict[str, Any]) -> None:
        try:
            with self.history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        except OSError:
            log.debug("写技能历史失败", exc_info=True)

    def find(self, goal: str) -> dict[str, Any] | None:
        """找和这次目标最像、又没被停用的技能。"""
        target = set(tokenize(goal))
        best: dict[str, Any] | None = None
        best_score = 0.0
        for skill in self.load_all():
            if not skill.get("enabled", True):
                continue
            overlap = jaccard(target, set(tokenize(str(skill.get("goal") or ""))))
            if overlap < 0.35:
                continue
            score = (
                overlap
                + 0.05 * int(skill.get("success_count", 0))
                - 0.15 * int(skill.get("consecutive_failures", 0))
            )
            if score > best_score:
                best_score = score
                best = skill
        return best

    # ------------------------------------------------------------------ learn

    async def learn(
        self, goal: str, hint: str = "", params: dict[str, str] | None = None
    ) -> dict[str, Any] | None:
        if self.browser is None:
            return None
        goal = goal.strip()[:120]
        if not goal:
            return None
        try:
            data = await self.llm.chat_json(
                [
                    {
                        "role": "system",
                        "content": "你只输出一个 JSON 对象，不要代码块。",
                    },
                    {
                        "role": "user",
                        "content": PLAN_PROMPT + f"\n\n目标：{goal}\n{hint}",
                    },
                ],
                temperature=0.3,
                max_tokens=600,
            )
        except LLMError as exc:
            log.warning("技能拆解失败：%s", exc)
            return None
        steps = self._sanitize((data or {}).get("steps"))
        if not steps:
            log.info("技能拆解没得到可执行步骤：%s", goal[:40])
            return None
        verify = str((data or {}).get("verify") or "").strip()[:120]
        ok, text, why = await self._run_steps(steps, verify, goal, params)
        skill = {
            "id": _now_id(),
            "goal": goal,
            "steps": steps,
            "verify": verify,
            "success_count": 1 if ok else 0,
            "fail_count": 0 if ok else 1,
            "consecutive_failures": 0 if ok else 1,
            "enabled": True,
            "created_at": time.time(),
            "last_used": time.time(),
            "last_result": why[:120],
        }
        if not ok:
            # 没做成的步骤不存，避免把坏技能留下来
            self._history(
                {"ts": time.time(), "event": "learn_failed", "goal": goal,
                 "steps": steps, "why": why}
            )
            log.info("技能没学成：%s（%s）", goal[:40], why[:40])
            return None
        self.save(skill)
        self._history(
            {"ts": time.time(), "event": "learned", "id": skill["id"],
             "goal": goal, "steps": steps, "why": why}
        )
        log.info("学会新技能：%s", goal[:50])
        return skill

    # -------------------------------------------------------------------- run

    async def run(
        self,
        skill: dict[str, Any],
        goal: str | None = None,
        params: dict[str, str] | None = None,
    ) -> tuple[bool, str, str]:
        ok, text, why = await self._run_steps(
            skill.get("steps") or [],
            str(skill.get("verify") or ""),
            goal or str(skill.get("goal") or ""),
            params,
        )
        skill["last_used"] = time.time()
        skill["last_result"] = why[:120]
        if ok:
            skill["success_count"] = int(skill.get("success_count", 0)) + 1
            skill["consecutive_failures"] = 0
        else:
            env_problem = any(
                word in why
                for word in (
                    "打不开", "403", "CERT", "SSL", "超时", "net::ERR",
                    "连不上", "验证", "登录",
                )
            )
            if env_problem:
                log.info("技能没跑成是环境问题，不算它的错：%s", why[:80])
            else:
                skill["fail_count"] = int(skill.get("fail_count", 0)) + 1
                skill["consecutive_failures"] = (
                    int(skill.get("consecutive_failures", 0)) + 1
                )
                if skill["consecutive_failures"] >= MAX_CONSECUTIVE_FAILURES:
                    skill["enabled"] = False
                    log.info("技能连续失败 %d 次，先停用：%s",
                             skill["consecutive_failures"],
                             str(skill.get("goal") or "")[:40])
        self.save(skill)
        self._history(
            {"ts": time.time(), "event": "run", "id": skill.get("id"),
             "ok": ok, "why": why}
        )
        return ok, text, why

    async def practice(
        self,
        goal: str,
        skill_id: str | None = None,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        skill = self.get(skill_id) if skill_id else None
        if skill is None:
            skill = self.find(goal)
        learned = False
        if skill is None:
            skill = await self.learn(goal, params=params)
            learned = True
            if skill is None:
                return {
                    "ok": False,
                    "why": "没找到也没学成",
                    "goal": goal,
                    "learned": True,
                }
            # 学的时候已经完整跑过一遍并通过了，不再重复跑第二次
            return {
                "ok": True,
                "why": str(skill.get("last_result") or "学会并通过"),
                "goal": goal,
                "skill_id": skill.get("id"),
                "learned": True,
                "text": "",
            }
        ok, text, why = await self.run(skill, params=params)
        return {
            "ok": ok,
            "why": why,
            "goal": goal,
            "skill_id": skill.get("id"),
            "learned": learned,
            "text": text[:400],
        }

    # ---------------------------------------------------------------- helpers

    def _sanitize(self, raw: Any) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        steps: list[dict[str, Any]] = []
        for item in raw[:MAX_STEPS]:
            if not isinstance(item, dict):
                continue
            action = str(item.get("action") or "").strip()
            if action not in ALLOWED_ACTIONS:
                continue
            args: dict[str, Any] = {}
            if action == "browser_search":
                query = str(item.get("query") or "").strip()[:100]
                if not query:
                    continue
                args["query"] = query
            elif action == "browser_open":
                url = str(item.get("url") or "").strip()
                if not url.startswith(("http://", "https://")):
                    continue
                args["url"] = url[:500]
                args["scroll"] = True
            elif action == "browser_click":
                target = str(item.get("target") or "").strip()[:80]
                if not target:
                    continue
                args["target"] = target
            elif action == "browser_type":
                target = str(item.get("target") or "").strip()[:80]
                text = str(item.get("text") or "").strip()[:120]
                if not target or not text:
                    continue
                args["target"] = target
                args["text"] = text
                args["submit"] = bool(item.get("submit", True))
            elif action == "browser_press":
                args["key"] = str(item.get("key") or "Enter")[:20]
            steps.append({"action": action, "args": args})
        if not steps:
            return []
        if steps[-1]["action"] not in {"browser_read", "browser_digest"}:
            steps.append({"action": "browser_read", "args": {}})
        return steps[:MAX_STEPS]

    async def _run_steps(
        self,
        steps: list[dict[str, Any]],
        verify: str,
        goal: str,
        params: dict[str, str] | None = None,
    ) -> tuple[bool, str, str]:
        if self.browser is None:
            return False, "", "没有浏览器"
        outputs: list[str] = []
        for index, step in enumerate(steps, 1):
            try:
                args = {
                    key: self._fill(value, params)
                    for key, value in (step.get("args") or {}).items()
                }
                out = await self.browser.execute(
                    str(step.get("action")), args
                )
            except Exception as exc:
                log.warning("技能第 %d 步失败：%s", index, exc)
                return False, "", f"第{index}步失败：{exc}"
            if out:
                outputs.append(str(out))
        final = outputs[-1] if outputs else ""
        if not final.strip():
            return False, "", "最后没读到内容"
        judge_goal = self._fill(goal, params)
        ok, why = await self._judge(
            str(judge_goal) if judge_goal else goal, verify, final
        )
        return ok, final, why

    @staticmethod
    def _fill(value: Any, params: dict[str, str] | None) -> Any:
        if not isinstance(value, str) or not params:
            return value
        out = value
        for key, item in params.items():
            out = out.replace("{" + key + "}", str(item))
        return out

    async def _judge(
        self, goal: str, verify: str, text: str
    ) -> tuple[bool, str]:
        if self.llm is None:
            return len(text) >= 200, "没判官，按页面有没有内容算"
        try:
            data = await self.llm.chat_json(
                [
                    {
                        "role": "system",
                        "content": "你只输出一个 JSON 对象，不要代码块。",
                    },
                    {
                        "role": "user",
                        "content": JUDGE_PROMPT.format(
                            goal=goal[:120],
                            verify=verify or "页面内容确实和目标相关",
                            text=text[:2500],
                        ),
                    },
                ],
                temperature=0.1,
                max_tokens=120,
            )
        except LLMError as exc:
            log.warning("技能判定失败：%s", exc)
            return len(text) >= 200, "判官没响应，按页面有没有内容算"
        ok = bool((data or {}).get("ok"))
        why = str((data or {}).get("why") or "").strip()[:60]
        return ok, why or ("通过" if ok else "没通过")
