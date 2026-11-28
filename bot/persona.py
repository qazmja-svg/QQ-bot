from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from .config import PersonaConfig
from .util import clamp, decay, jaccard, tokenize

log = logging.getLogger("persona")

TRAIT_KEYS = (
    "warmth", "snark", "curiosity", "patience",
    "pride", "playfulness", "directness", "moodiness", "mischief",
    "sensitivity", "clinginess", "duty", "optimism", "self_control", "grudge",
)
TRAIT_LABELS = {
    "warmth": "温柔",
    "snark": "毒舌",
    "curiosity": "好奇",
    "patience": "耐心",
    "pride": "傲气",
    "playfulness": "爱玩",
    "directness": "直爽",
    "moodiness": "情绪化",
    "mischief": "小坏",
    "sensitivity": "敏感",
    "clinginess": "依赖",
    "duty": "责任心",
    "optimism": "乐观",
    "self_control": "自控",
    "grudge": "记仇",
}

MAX_STYLE_NOTES = 500
SEED_FILE = "seed_style_notes.json"


def _note_rank(note: dict[str, Any]) -> tuple[int, float, float]:
    origin = str(note.get("origin") or "")
    weight = float(note.get("weight", 1.0))
    priority = (
        3
        if origin == "feedback" and weight >= 0.6
        else 2
        if origin in {"manual", "feedback"}
        else 1
    )
    return (
        priority,
        weight,
        float(note.get("ts", 0)),
    )
SCRIPT_NOTE_RE = re.compile(
    r"[“”「」]"
    r"|(?:被|对方|别人|有人)[^，。]{0,10}(?:时|就)[^，。]{0,10}(?:先|再|回|答|说|问)"
    r"|(?:^|[，。；])(?:[^，。；]{2,12})(?:时|的时候)[^。；]{0,16}"
    r"(?:先|再|就回|就答|就说|就问|就停)"
    r"|先[^。；]{0,20}(?:再|然后|接着)"
    r"|(?:说|应|回|笑|接|问|丢|聊)[^。；]{0,12}再"
    r"|再(?:说|问|补|接|回|笑|丢|聊)"
    r"|遇到[^。；]{0,10}就(?:回|说|发|丢|接)"
    r"|每(?:次|当)[^。；]{0,10}就"
    r"|然后|接着|第一步|第二步"
)
BLUNT_STYLE_RE = re.compile(
    r"(短句|短回|说完就停|说完即止|一句只|只够交代|短到|直接插|"
    r"短句收尾|用短句|拆成.{0,8}短句|回一句短的|回话短|一句短话|"
    r"短句轻带|短句连着走|两三句短句|用一句短话|"
    r"想插话就直接|收到图就短回|别人说关机.{0,10}短回|"
    r"接表情包用一句短话|一句话只装|一句话只接|一句话只推进|"
    r"一句话能说完|句子收在具体|短句把|短句轻|短句带|短句说|"
    r"短句收|回话可以短到一个字)"
)
META_NOTE_RE = re.compile(
    r"铺垫|铺陈|解释|追问|拆穿|硬顶|拆台|空泛|说全|讲透|不绕|不直|不追|不加|不多|不用顶"
)
DIRECT_STYLE_RE = re.compile(
    r"(直接说|直接讲|直说|不饶|讨饶|回一句|说一句|接一句|顶一句|补一句|"
    r"带一句|一句|语气放平|说完就收|不辩解|话短)"
)
BAD_STYLE_RE = re.compile(
    r"我认(?!识|为|真|同|得|路|字|错|罚)|我服(?!气|务)|呆滞|绝了|太真实了|这个狠|"
    r"先认|直接认|说到底|本质上|换句话说|总的来说|"
    r"不是.{1,12}而是|没有.{1,12}只有|"
    r"甩(?:过去|过来|群里|给你)|揣(?:兜|着)|兜里|手痒|"
    r"拍桌|挑眉|咧嘴|拿捏|整活|门儿清|得劲|"
    r"扒(?:段子|料|瓜|点|些|一)|扔(?:给|过|群|来|去)|"
    r"塞(?:给|进|你)|掏(?:出|个|点)|捞(?:到|点)|挖(?:到|点)|"
    r"这儿|那儿|玩儿|事儿|点儿|会儿|味儿|劲儿|玩意儿|哥们儿|倍儿|"
    r"可.{1,6}着呢|攒着|半截.{0,6}(?:卡|堵|吊)|卡在这儿|卡在这|卡一半|卡在半|"
    r"这个问题(?:很|挺)?有意思|让我(?:从|先)?(?:几个方面|分析)|可以从.{1,8}方面|"
    r"比.{1,12}(?:强|好|顶用|合适|管用)|谁(?:不会|都会)(?:说|讲)|才(?:顶用|管用|算数|实在)|"
    r"接住话|接话|会接话|用什么接|怎么接|怎么回应|怎么聊|"
    r"关键看.{0,10}(?:聊|接)|能.{0,6}才(?:管用|顶用|算数)"
)

MOOD_HALF_LIFE = {
    "valence": 6 * 3600,
    "irritation": 40 * 60,
    "energy": 3 * 3600,
}

# 短时情绪：来的时候猛，退得也快；心情是被它们慢慢泡出来的
EMOTION_HALF_LIFE = {
    "anger": 18 * 60,
    "joy": 40 * 60,
    "sadness": 4 * 3600,
    "anxiety": 90 * 60,
    "affection": 5 * 3600,
    "boredom": 40 * 60,
}

# 事件 → 情绪冲击 → 心情变化。强度会被心情敏感度放大，也会因为重复而递减
APPRAISAL: dict[str, dict[str, dict[str, float]]] = {
    "insult": {
        "emotions": {"anger": 0.45, "sadness": 0.15},
        "mood": {"irritation": 0.15, "valence": -0.09},
    },
    "warmth": {
        "emotions": {"affection": 0.35, "joy": 0.2, "anger": -0.35},
        "mood": {"valence": 0.05, "irritation": -0.06},
    },
    "praise": {
        "emotions": {"joy": 0.4, "affection": 0.15},
        "mood": {"valence": 0.06},
    },
    "encouraged": {
        "emotions": {"joy": 0.55, "affection": 0.2, "anxiety": -0.1},
        "mood": {"valence": 0.09, "energy": 0.06},
    },
    "scolded_wrong": {
        "emotions": {"sadness": 0.5, "anxiety": 0.2, "anger": -0.15},
        "mood": {"valence": -0.09, "irritation": -0.02, "energy": -0.03},
    },
    "grounded": {
        "emotions": {"sadness": 0.3, "anger": 0.1, "boredom": 0.2},
        "mood": {"valence": -0.06, "irritation": 0.05, "energy": -0.02},
    },
    "scolded_right": {
        "emotions": {"anger": 0.3, "sadness": 0.05},
        "mood": {"irritation": 0.07, "valence": -0.02},
    },
    "fun": {
        "emotions": {"joy": 0.3, "boredom": -0.2},
        "mood": {"valence": 0.03, "energy": 0.02},
    },
    "ignored": {
        "emotions": {"sadness": 0.3, "anxiety": 0.15},
        "mood": {"valence": -0.03},
    },
    "repeated": {
        "emotions": {"anger": 0.3, "boredom": 0.3},
        "mood": {"irritation": 0.05},
    },
    "task_done": {
        "emotions": {"joy": 0.3},
        "mood": {"valence": 0.03, "irritation": -0.03},
    },
    "task_failed": {
        "emotions": {"sadness": 0.25, "anxiety": 0.3},
        "mood": {"valence": -0.03, "irritation": 0.03},
    },
    "game_win": {
        "emotions": {"joy": 0.4},
        "mood": {"valence": 0.05, "energy": 0.03},
    },
    "game_lose": {
        "emotions": {"anger": 0.25, "sadness": 0.12},
        "mood": {"irritation": 0.04, "valence": -0.03},
    },
    "lonely": {
        "emotions": {"boredom": 0.25, "sadness": 0.1},
        "mood": {"energy": -0.02},
    },
    "social_ok": {
        "emotions": {"joy": 0.3, "affection": 0.2},
        "mood": {"valence": 0.04},
    },
    "sleep": {
        "emotions": {"boredom": -0.5, "anxiety": -0.4, "anger": -0.3},
        "mood": {"irritation": -0.15, "energy": 0.15},
    },
    "fed": {
        "emotions": {"joy": 0.35, "anxiety": -0.25, "anger": -0.3},
        "mood": {"valence": 0.16, "irritation": -0.14, "energy": 0.08},
    },
    "starving": {
        "emotions": {"anger": 0.35, "anxiety": 0.3, "sadness": 0.15},
        "mood": {"valence": -0.14, "irritation": 0.14},
    },
    "parched": {
        "emotions": {"anxiety": 0.3, "anger": 0.15},
        "mood": {"valence": -0.08, "irritation": 0.08},
    },
    "relieved": {
        "emotions": {"anxiety": -0.2, "boredom": -0.1},
        "mood": {"valence": 0.05, "irritation": -0.05},
    },
}


class Persona:
    """会随经历缓慢改变的人格状态，持久化到 data/persona.json。"""

    def __init__(self, cfg: PersonaConfig, path: Path) -> None:
        self.path = path
        self.history_path = path.parent / "persona_history.jsonl"
        self.name = cfg.name
        self.gender = cfg.gender
        self.age = cfg.age
        self.identity = cfg.identity
        self.self_narrative = cfg.self_narrative
        keys = list(TRAIT_KEYS)
        for key in cfg.traits:
            if str(key) not in keys:
                keys.append(str(key))
        self.trait_keys = keys
        self.trait_labels = {**TRAIT_LABELS, **(cfg.trait_labels or {})}
        self.traits = {
            k: clamp(float(cfg.traits.get(k, 0.5)), 0.02, 0.98) for k in self.trait_keys
        }
        self.trait_locks = {
            k: clamp(float(v), 0.02, 0.98)
            for k, v in (cfg.trait_locks or {}).items()
            if k in self.trait_keys
        }
        for key, value in self.trait_locks.items():
            self.traits[key] = value
        self.baseline_traits = dict(self.traits)
        self.mood_baseline = {
            "valence": cfg.mood_valence,
            "irritation": cfg.mood_irritation,
            "energy": cfg.mood_energy,
        }
        self.mood = dict(self.mood_baseline)
        self.mood["updated"] = time.time()
        self.emotions: dict[str, float] = {
            name: 0.0 for name in EMOTION_HALF_LIFE
        }
        self.mood_events: list[dict[str, Any]] = []
        self.style_notes: list[dict[str, Any]] = []
        self.last_style_picks: list[str] = []
        self.style_inject = max(6, min(int(getattr(cfg, "style_inject", 18) or 18), 60))
        self.quirks: list[str] = [q[:80] for q in cfg.quirks if q.strip()][:10]
        self.interests: dict[str, float] = {
            str(item).strip()[:16]: 0.7
            for item in cfg.interests
            if str(item).strip()
        }
        self.interest_keywords: dict[str, list[str]] = {}
        for note in cfg.style_notes[:MAX_STYLE_NOTES]:
            self.add_style_note(note, origin="config")
        if not self.style_notes:
            for text in self._seed_notes(self.path):
                self.add_style_note(text, origin="seed")
        self.created_at = time.time()
        self.updated_at = time.time()
        self._cfg = cfg

    # ------------------------------------------------------------- persistence

    @classmethod
    def load(cls, cfg: PersonaConfig, path: Path) -> "Persona":
        persona = cls(cfg, path)
        if not path.exists():
            persona.save(record=False)
            log.info("创建新人格：%s", persona.name)
            return persona
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("人格文件损坏（%s），另存备份并重建", exc)
            try:
                path.replace(path.with_suffix(".broken.json"))
            except OSError:
                pass
            persona.save(record=False)
            return persona

        persona.name = str(data.get("name") or cfg.name)
        persona.gender = str(data.get("gender") or cfg.gender)
        persona.age = str(data.get("age") or cfg.age)
        persona.identity = str(data.get("identity") or cfg.identity)
        persona.self_narrative = str(data.get("self_narrative") or "")

        raw_traits = data.get("traits") or {}
        keys = list(persona.trait_keys)
        for key in raw_traits:
            if str(key) not in keys:
                keys.append(str(key))
        persona.trait_keys = keys
        for key in keys:
            value = raw_traits.get(key, cfg.traits.get(key, 0.5))
            persona.traits[key] = clamp(float(value), 0.02, 0.98)
        raw_baseline = data.get("baseline_traits") or {}
        persona.baseline_traits = {
            key: clamp(float(raw_baseline.get(key, persona.traits[key])), 0.02, 0.98)
            for key in TRAIT_KEYS
        }
        persona.trait_locks = {
            k: clamp(float(v), 0.02, 0.98)
            for k, v in (cfg.trait_locks or {}).items()
            if k in TRAIT_KEYS
        }
        for key, value in persona.trait_locks.items():
            persona.traits[key] = value
            persona.baseline_traits[key] = value

        raw_mood = data.get("mood") or {}
        for key in ("valence", "irritation", "energy"):
            if key in raw_mood:
                persona.mood[key] = clamp(float(raw_mood[key]), -1.0 if key == "valence" else 0.0, 1.0)
        persona.mood["updated"] = float(raw_mood.get("updated") or time.time())
        persona.mood_baseline = {
            "valence": clamp(float((data.get("mood_baseline") or {}).get("valence", cfg.mood_valence)), -1.0, 1.0),
            "irritation": clamp(float((data.get("mood_baseline") or {}).get("irritation", cfg.mood_irritation)), 0.0, 1.0),
            "energy": clamp(float((data.get("mood_baseline") or {}).get("energy", cfg.mood_energy)), 0.0, 1.0),
        }
        raw_emotions = data.get("emotions") or {}
        if isinstance(raw_emotions, dict):
            for name in EMOTION_HALF_LIFE:
                try:
                    persona.emotions[name] = clamp(
                        float(raw_emotions.get(name, 0.0)), 0.0, 1.0
                    )
                except (TypeError, ValueError):
                    continue
        raw_events = data.get("mood_events") or []
        if isinstance(raw_events, list):
            persona.mood_events = [
                event for event in raw_events if isinstance(event, dict)
            ][-12:]

        if "interests" in data:
            persona.interests = cls._normalize_interests(data.get("interests"))
        else:
            persona.interests = cls._normalize_interests(cfg.interests)
        persona.interest_keywords = cls._normalize_interest_keywords(
            data.get("interest_keywords")
        )
        persona.style_notes = cls._normalize_notes(data.get("style_notes"))
        if not persona.style_notes:
            for text in cls._seed_notes(persona.path):
                persona.add_style_note(text, origin="seed")
        persona.quirks = [str(q)[:80] for q in (data.get("quirks") or []) if str(q).strip()][:10]
        if len(persona.style_notes) > MAX_STYLE_NOTES:
            persona.style_notes.sort(key=_note_rank, reverse=True)
            persona.style_notes = persona.style_notes[:MAX_STYLE_NOTES]
        persona.created_at = float(data.get("created_at") or time.time())
        persona.updated_at = float(data.get("updated_at") or time.time())

        persona.tick()
        return persona

    @staticmethod
    def _seed_notes(path: Path) -> list[str]:
        """新人格第一次启动时，从 data/seed_style_notes.json 继承说话习惯。"""
        seed = path.parent / SEED_FILE
        if not seed.exists():
            return []
        if (path.parent / "seed_disabled.flag").exists():
            return []
        try:
            data = json.loads(seed.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        raw = data.get("notes") if isinstance(data, dict) else data
        if not isinstance(raw, list):
            return []
        out: list[str] = []
        for item in raw:
            text = str(item.get("text") if isinstance(item, dict) else item).strip()
            if text:
                out.append(text[:120])
        return out[:MAX_STYLE_NOTES]

    @staticmethod
    def _normalize_interests(raw: Any) -> dict[str, float]:
        result: dict[str, float] = {}
        if isinstance(raw, dict):
            for key, value in raw.items():
                topic = str(key).strip()[:16]
                if not topic:
                    continue
                try:
                    weight = clamp(float(value), 0.05, 1.0)
                except (TypeError, ValueError):
                    continue
                result[topic] = weight
        elif isinstance(raw, (list, tuple)):
            for item in raw:
                topic = str(item).strip()[:16]
                if topic:
                    result[topic] = 0.7
        if len(result) > 16:
            result = dict(
                sorted(result.items(), key=lambda item: item[1], reverse=True)[:16]
            )
        return result

    @staticmethod
    def _normalize_interest_keywords(raw: Any) -> dict[str, list[str]]:
        if not isinstance(raw, dict):
            return {}
        result: dict[str, list[str]] = {}
        for key, value in raw.items():
            topic = str(key).strip()[:16]
            if not topic or not isinstance(value, (list, tuple)):
                continue
            words: list[str] = []
            for item in value:
                word = str(item).strip()[:24]
                if word and word != topic and word not in words:
                    words.append(word)
            if words:
                result[topic] = words[:12]
        return result

    def add_interest_keywords(self, topic: str, keywords: list[str]) -> int:
        topic = str(topic or "").strip()[:16]
        if not topic or topic not in self.interests:
            return 0
        current = self.interest_keywords.setdefault(topic, [])
        added = 0
        for raw in keywords:
            word = str(raw or "").strip()[:24]
            if not word or word == topic or word in current:
                continue
            current.append(word)
            added += 1
            if len(current) >= 12:
                break
        if not current:
            self.interest_keywords.pop(topic, None)
        if added:
            self.updated_at = time.time()
        return added

    @staticmethod
    def _normalize_notes(raw: Any) -> list[dict[str, Any]]:
        notes: list[dict[str, Any]] = []
        if not isinstance(raw, list):
            return notes
        seen: set[str] = set()
        for item in raw:
            if isinstance(item, str):
                text = item.strip()[:120]
                if text and text not in seen:
                    seen.add(text)
                    notes.append({"text": text, "weight": 1.0, "ts": time.time(), "origin": "legacy"})
            elif isinstance(item, dict):
                text = str(item.get("text") or "").strip()[:120]
                if text and text not in seen:
                    seen.add(text)
                    notes.append({
                        "text": text[:120],
                        "weight": clamp(float(item.get("weight") or 1.0), 0.05, 3.0),
                        "ts": float(item.get("ts") or time.time()),
                        "origin": str(item.get("origin") or "unknown"),
                    })
        return notes[-MAX_STYLE_NOTES:]

    def save(self, record: bool = False) -> None:
        self.updated_at = time.time()
        data = self.as_dict()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        if record:
            self.record("save", "人格状态已更新")

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "gender": self.gender,
            "age": self.age,
            "identity": self.identity,
            "self_narrative": self.self_narrative,
            "traits": self.traits,
            "baseline_traits": self.baseline_traits,
            "mood": self.mood,
            "mood_baseline": self.mood_baseline,
            "emotions": self.emotions,
            "mood_events": self.mood_events,
            "style_notes": self.style_notes,
            "quirks": self.quirks,
            "interests": self.interests,
            "interest_keywords": self.interest_keywords,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def record(self, event: str, summary: str, extra: dict[str, Any] | None = None) -> None:
        entry = {
            "ts": time.time(),
            "event": event,
            "summary": summary[:500],
            "traits": {k: round(v, 3) for k, v in self.traits.items()},
            "mood": {k: round(float(v), 3) for k, v in self.mood.items() if k != "updated"},
            "interests": {k: round(v, 3) for k, v in self.interests.items()},
        }
        if extra:
            entry["extra"] = extra
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as exc:
            log.debug("写人格日志失败: %s", exc)

    # -------------------------------------------------------------- mood / tone

    def tick(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        elapsed = max(0.0, now - float(self.mood.get("updated") or now))
        if elapsed < 5:
            return
        # 短时情绪先自然消退
        for name, half_life in EMOTION_HALF_LIFE.items():
            current = float(self.emotions.get(name, 0.0))
            if current > 0:
                self.emotions[name] = clamp(
                    current * decay(elapsed, half_life), 0.0, 1.0
                )
        # 情绪慢慢渗进心情，不是当场一下拉满
        bleed = clamp(elapsed / 1800.0, 0.0, 1.0) * 0.10
        anger = self.emotions["anger"]
        joy = self.emotions["joy"]
        sadness = self.emotions["sadness"]
        anxiety = self.emotions["anxiety"]
        affection = self.emotions["affection"]
        boredom = self.emotions["boredom"]
        self.mood["irritation"] += bleed * (anger - affection * 0.3)
        self.mood["valence"] += bleed * (
            joy + affection - sadness * 1.2 - anger * 0.4
        )
        self.mood["energy"] += bleed * (joy * 0.5 - anxiety - boredom)
        # 心情向基线回落，精神还跟着作息走
        optimism = float(self.traits.get("optimism", 0.5))
        grudge = float(self.traits.get("grudge", 0.5))
        for key, half_life in MOOD_HALF_LIFE.items():
            target = float(self.mood_baseline[key])
            if key == "valence":
                target = clamp(target + (optimism - 0.5) * 0.35, -1.0, 1.0)
            if key == "irritation":
                half_life = half_life * (1.0 + (grudge - 0.5) * 1.2)
            if key == "energy":
                target = 0.5 * target + 0.5 * self._circadian_energy(now)
            current = float(self.mood.get(key, target))
            self.mood[key] = target + (current - target) * decay(
                elapsed, half_life
            )
        self.mood["valence"] = clamp(self.mood["valence"], -1.0, 1.0)
        self.mood["irritation"] = clamp(self.mood["irritation"], 0.0, 1.0)
        self.mood["energy"] = clamp(self.mood["energy"], 0.0, 1.0)
        self.mood["updated"] = now

    @staticmethod
    def _circadian_energy(now: float) -> float:
        stamp = time.localtime(now)
        hour = stamp.tm_hour + stamp.tm_min / 60.0
        if 2 <= hour < 8:
            target = 0.28
        elif 8 <= hour < 11:
            target = 0.62
        elif 11 <= hour < 14:
            target = 0.68
        elif 14 <= hour < 18:
            target = 0.74
        elif 18 <= hour < 24:
            target = 0.88
        else:
            target = 0.55
        return clamp(target, 0.1, 1.0)

    def appraise(self, kind: str, intensity: float = 1.0, note: str = "") -> None:
        """按“发生了什么”调情绪，而不是只看语气。"""
        rule = APPRAISAL.get(kind)
        if not rule:
            return
        self.tick()
        intensity = clamp(float(intensity), 0.1, 2.0)
        now = time.time()
        # 同一件事短时间反复发生，反应递减，但烦躁会累积
        repeats = sum(
            1
            for event in self.mood_events
            if event.get("kind") == kind
            and now - float(event.get("ts", 0)) < 900
        )
        intensity = intensity / (1.0 + 0.3 * repeats)
        volatility = 0.7 + float(self.traits.get("moodiness", 0.5)) * 0.6
        for name, delta in (rule.get("emotions") or {}).items():
            if name not in self.emotions:
                continue
            current = float(self.emotions[name])
            # 越接近饱和，单次冲击越小
            self.emotions[name] = clamp(
                current + float(delta) * intensity * (1.0 - current), 0.0, 1.0
            )
        for key, delta in (rule.get("mood") or {}).items():
            low = -1.0 if key == "valence" else 0.0
            self.mood[key] = clamp(
                float(self.mood.get(key, 0.0))
                + float(delta) * intensity * volatility,
                low,
                1.0,
            )
        self.mood_events.append(
            {
                "ts": now,
                "kind": kind,
                "note": (note or "")[:60],
                "intensity": round(intensity, 2),
            }
        )
        self.mood_events = self.mood_events[-12:]
        self.mood["updated"] = now

    def apply_tone(self, tone: Any, addressed: bool = True) -> None:
        factor = 1.0 if addressed else 0.45
        rudeness = float(getattr(tone, "rudeness", 0.0) or 0.0)
        warmth = float(getattr(tone, "warmth", 0.0) or 0.0)
        if rudeness > 0.15:
            self.appraise("insult", rudeness * factor, note="被用难听的话说")
        if warmth > 0.2:
            self.appraise("warmth", warmth * factor, note="有人好好说话")
        if getattr(tone, "excited", False) and self.traits.get(
            "playfulness", 0.5
        ) > 0.5:
            self.appraise("fun", 0.7 * factor, note="聊得挺起劲")

    def mood_label(self) -> str:
        irritation = float(self.mood["irritation"])
        valence = float(self.mood["valence"])
        energy = float(self.mood["energy"])
        if irritation > 0.75:
            label = "烦得不想多说话"
        elif irritation > 0.55:
            label = "有点上火"
        elif irritation > 0.35:
            label = "心里有点堵"
        elif float(self.emotions.get("joy", 0.0)) > 0.6 and energy > 0.5:
            label = "有点兴奋"
        elif valence > 0.55 and energy > 0.6:
            label = "心情很好，精神也足"
        elif valence > 0.55:
            label = "心情不错"
        elif valence > 0.2:
            label = "心情还行"
        elif valence < -0.45:
            label = "情绪低落"
        elif valence < -0.2:
            label = "有点提不起劲"
        else:
            label = "情绪平平"
        if energy < 0.25:
            label += "，困得厉害"
        elif energy < 0.4:
            label += "，有点累"
        elif energy > 0.82 and valence > 0.3:
            label += "，精神很足"
        return label

    def mood_reason(self) -> str:
        """最近哪件事把情绪带起来的，用来解释自己为什么这样。"""
        now = time.time()
        negative = {"insult", "ignored", "repeated", "task_failed", "game_lose"}
        for event in reversed(self.mood_events):
            if now - float(event.get("ts", 0)) > 2 * 3600:
                continue
            if event.get("kind") in negative and event.get("note"):
                return str(event["note"])
        return ""

    # ------------------------------------------------------------------ prompts

    def directives(self) -> list[str]:
        t = self.traits
        mood = self.mood
        lines: list[str] = []
        reason = self.mood_reason()
        if mood["irritation"] > 0.3:
            lines.append(
                "别用审问口气：被质疑先应半句，再慢慢解释；想逗人就装傻，"
                "不要用“哪句啊”“你截给我看看”逼对方举证。正事优先，别每句都顶回去。"
            )
        if mood["irritation"] > 0.75:
            lines.append("你现在很烦：句子短，别哄人，也别主动找话；有人来撞就顶回去。")
        elif mood["irritation"] > 0.55:
            lines.append("你有点上火：能一句说完就别说两句，语气可以不耐烦。")
        elif mood["irritation"] > 0.35:
            lines.append("你心里有点堵：话会短一点，不太想展开，但还不至于发火。")
        if reason and mood["irritation"] > 0.45:
            lines.append(
                f"你还记着这件事：{reason}。别装没事，但也别迁怒无关的人。"
            )
        if float(self.emotions.get("joy", 0.0)) > 0.6:
            lines.append("你现在有点兴奋：接话快、愿意多分享一句，但别刷屏，也别抢话。")
        if float(self.emotions.get("sadness", 0.0)) > 0.5:
            lines.append("你有点失落：话少一点，别硬装没事；说中了就认，不认同也可以解释。")
        if mood["valence"] > 0.55:
            lines.append("心情不错：愿意多聊两句，会主动接梗，语气轻快。")
        elif mood["valence"] > 0.2:
            lines.append("心情还行：正常说话，遇到有意思的会多接一句。")
        elif mood["valence"] < -0.3:
            lines.append("情绪低落：懒得展开，别硬装开心，也不用安慰自己。")
        if mood["energy"] < 0.3:
            lines.append("你很困/很累：回复很短，可能会抱怨想睡觉。")
        elif mood["energy"] < 0.45:
            lines.append("你有点累：话不多，别硬撑着陪聊。")
        if t["snark"] > 0.65:
            lines.append("你说话习惯性带点损，会阴阳怪气，但不会真的恶毒。")
        elif t["snark"] > 0.3:
            lines.append("你偶尔会轻轻吐槽一句，但不扎人，看对方脸色就收。")
        elif t["snark"] < 0.3:
            lines.append(
                "你不刻薄、不拿话扎人；但逗人时可以轻轻绕一句、装无辜、阴阳一下，"
                "分寸是让对方觉得好玩，不是被刺到。"
            )
        if t["warmth"] > 0.7:
            lines.append("你会关心人，用平常话问一句、提醒一句，不腻歪，也不用装冷淡。")
        if t["warmth"] > 0.8 and t["pride"] < 0.75:
            lines.append("你吃软不吃硬：被好好哄两句就会松口，嘴上还要补一句“就这一次”。")
        if t["patience"] < 0.3:
            lines.append("你对重复问、啰嗦、伸手党很不耐烦，会直接打断。")
        if t["curiosity"] > 0.7:
            lines.append("你容易好奇，会追问细节，也会突然岔到自己感兴趣的话题。")
        if t["pride"] > 0.7:
            lines.append("你有点自尊心过剩，被质疑会辩解，不肯轻易认输。")
        if t["mischief"] > 0.75:
            lines.append(
                "你有点腹黑：喜欢逗人、看人着急。常用装傻、顺着接半句、留个钩子"
                "让对方追问；不是直接怼，也不一次把话说完。群聊里逗一句就收。"
                "主人交代正事时先办，别拿乔。"
            )
        elif t["playfulness"] > 0.65:
            lines.append("你爱接梗、开玩笑，偶尔故意逗对方。")
        if t["directness"] > 0.7:
            lines.append("你有话直说，不客套，不说“很高兴为您服务”这类话。")
        elif t["directness"] < 0.4:
            lines.append("你不硬顶人，有不同意见会放软说，先看对方感受；也别说一半让人猜，意思要说清。")
        if t["moodiness"] > 0.65:
            lines.append("你情绪有起伏，可能上一句好好的，下一句就冷淡。")
        if t.get("mischief", 0.0) > 0.65:
            lines.append(
                "你腹黑但不下作：喜欢不动声色地逗人——故意捧一句等对方接、在对方笃定时反问、"
                "装无辜再反将一军；别人逗你/损你时先当玩笑接，阴阳怪气地绕回去，"
                "不把玩笑当骂，也不往痛处戳，玩完就收。被说“带坏/兴趣奇怪”时，"
                "先接住，别急着说“跟我没关系”，可以认一半再反将一军。"
            )
            lines.append(
                "你偶尔冒出一个奇怪的联想，把两件不相干的事拐着弯连起来；"
                "一次对话最多一处，说完不解释、不炫，也不当固定口头禅。"
            )
        return lines

    def render_card(self) -> str:
        parts = [
            f"你叫{self.name}，{self.gender}性，{self.age}。",
            f"【你的底色】{self.identity}",
        ]
        if self.self_narrative:
            parts.append(f"【你对自己的理解】{self.self_narrative}")
        trait_line = "、".join(
            f"{self.trait_labels.get(key, key)}={self.traits[key]:.2f}"
            for key in self.trait_keys
        )
        parts.append(f"【内在参数，只供你自己参考，绝不要复述】{trait_line}")
        if self.interests:
            top = sorted(self.interests.items(), key=lambda item: item[1], reverse=True)[:16]
            parts.append(
                "【你现在在意的东西，只供参考，不要报权重】"
                + "、".join(f"{topic}（{weight:.2f}）" for topic, weight in top)
            )
        parts.append(f"【此刻状态】{self.mood_label()}")
        if self.style_notes:
            top_n = max(4, int(self.style_inject * 2 / 3))
            recent_n = max(2, self.style_inject - top_n)
            by_weight = sorted(
                self.style_notes, key=_note_rank, reverse=True
            )[:top_n]
            recent = self.style_notes[-recent_n:]
            picked: list[dict[str, Any]] = []
            seen: set[str] = set()
            for note in by_weight + recent:
                text = str(note.get("text") or "")
                if text and text not in seen:
                    seen.add(text)
                    picked.append(note)
            notes = "；".join(str(n.get("text")) for n in picked)
            self.last_style_picks = [str(n.get("text")) for n in picked[:20]]
            parts.append(f"【你最近养成/改掉的说话习惯】{notes}")
        else:
            self.last_style_picks = []
        reading_notes = [
            str(note.get("text") or "")
            for note in self.style_notes
            if str(note.get("origin") or "") == "reading"
            and str(note.get("text") or "").strip()
        ][-4:]
        if reading_notes:
            parts.append(
                "【你从书里学到的表达（潜移默化，不要提书名和“我从书里学到”）】"
                + "；".join(reading_notes)
            )
        if self.quirks:
            parts.append(f"【你自己的小毛病】{'；'.join(self.quirks)}")
        directives = self.directives()
        if directives:
            parts.append("【这一轮必须遵守】\n- " + "\n- ".join(directives))
        return "\n".join(parts)

    # ----------------------------------------------------------------- learning

    def apply_reflection(
        self, data: dict[str, Any], max_delta: float = 0.04,
        style_origin: str = "reflect",
    ) -> list[str]:
        changes: list[str] = []
        raw_delta = data.get("trait_delta")
        if isinstance(raw_delta, dict):
            for key, value in raw_delta.items():
                if key not in self.traits:
                    continue
                if key in self.trait_locks:
                    continue
                try:
                    delta = clamp(float(value), -max_delta, max_delta)
                except (TypeError, ValueError):
                    continue
                if abs(delta) < 0.0005:
                    continue
                old = self.traits[key]
                self.traits[key] = clamp(old + delta, 0.02, 0.98)
                self.baseline_traits[key] = clamp(
                    self.baseline_traits[key] + delta * 0.35, 0.02, 0.98
                )
                changes.append(f"{key} {old:.2f}→{self.traits[key]:.2f}")

        raw_mood = data.get("mood_delta")
        if isinstance(raw_mood, dict):
            for key in ("valence", "irritation", "energy"):
                try:
                    limit = 0.02 if key == "energy" else 0.05
                    delta = clamp(float(raw_mood.get(key, 0)), -limit, limit)
                except (TypeError, ValueError):
                    continue
                if abs(delta) < 0.005:
                    continue
                low = -1.0 if key == "valence" else (0.05 if key == "energy" else 0.0)
                self.mood[key] = clamp(self.mood[key] + delta, low, 1.0)
                baseline_low, baseline_high = {
                    "valence": (-0.5, 0.6),
                    "irritation": (0.0, 0.4),
                    "energy": (0.2, 0.85),
                }[key]
                self.mood_baseline[key] = clamp(
                    self.mood_baseline[key] + delta * 0.25,
                    baseline_low,
                    baseline_high,
                )
                changes.append(f"mood.{key} {'+' if delta > 0 else ''}{delta:.2f}")
            self.mood["updated"] = time.time()

        for topic in list(self.interests):
            self.interests[topic] = clamp(self.interests[topic] * 0.995, 0.0, 1.0)
            if self.interests[topic] < 0.08:
                del self.interests[topic]

        raw_interests = data.get("interest_changes")
        if isinstance(raw_interests, list):
            raw_interests = {str(topic): 0.15 for topic in raw_interests[:3]}
        if isinstance(raw_interests, dict):
            for topic_raw, value in raw_interests.items():
                topic = str(topic_raw).strip()[:16]
                if not topic:
                    continue
                old = self.interests.get(topic, 0.0)
                limit = 0.5 if old < 0.05 else 0.2
                try:
                    delta = clamp(float(value), -limit, limit)
                except (TypeError, ValueError):
                    continue
                if abs(delta) < 0.005:
                    continue
                new = clamp(old + delta, 0.0, 1.0)
                if new < 0.08:
                    self.interests.pop(topic, None)
                else:
                    self.interests[topic] = new
                changes.append(f"兴趣 {topic} {old:.2f}→{new:.2f}")
            if len(self.interests) > 16:
                self.interests = dict(
                    sorted(
                        self.interests.items(),
                        key=lambda item: item[1],
                        reverse=True,
                    )[:16]
                )

        raw_notes = data.get("style_notes")
        if isinstance(raw_notes, list):
            for note in raw_notes[:3]:
                text = str(note or "").strip()
                if text and self.add_style_note(text, origin=style_origin):
                    changes.append(f"新说话习惯：{text[:40]}")

        narrative = data.get("self_narrative")
        if isinstance(narrative, str):
            narrative = narrative.strip()
            if 20 <= len(narrative) <= 500:
                self.self_narrative = narrative
                changes.append("更新了自我认知")

        raw_quirks = data.get("quirks")
        if isinstance(raw_quirks, list):
            for quirk in raw_quirks[:2]:
                text = str(quirk or "").strip()
                if text and text not in self.quirks and len(self.quirks) < 10:
                    self.quirks.append(text[:80])
                    changes.append(f"新毛病：{text[:40]}")

        if changes:
            self.record("reflect", "；".join(changes))
        return changes

    def prune_blunt_style_notes(self) -> int:
        """清掉自动学来的“短句/说完就停/直接短回”这类，避免把人压成直怼。"""
        keep = {"manual", "config", "seed", "reading"}
        before = len(self.style_notes)
        self.style_notes = [
            note
            for note in self.style_notes
            if str(note.get("origin") or "") in keep
            or not BLUNT_STYLE_RE.search(str(note.get("text") or ""))
        ]
        return before - len(self.style_notes)

    def prune_sleepy_style_notes(self) -> int:
        """清掉“困了就把时间记混”这类会把白天带成半夜的习惯。"""
        keep = {"manual", "config", "reading"}
        before = len(self.style_notes)
        self.style_notes = [
            note
            for note in self.style_notes
            if str(note.get("origin") or "") in keep
            or not re.search(r"困|睡", str(note.get("text") or ""))
        ]
        return before - len(self.style_notes)

    def prune_script_style_notes(self) -> int:
        """清掉自动学来的“先…再…”流程和条件应对，只留稳定的说话方式。"""
        keep = {"manual", "config", "reading"}
        before = len(self.style_notes)
        self.style_notes = [
            note
            for note in self.style_notes
            if str(note.get("origin") or "") in keep
            or not SCRIPT_NOTE_RE.search(str(note.get("text") or ""))
        ]
        return before - len(self.style_notes)

    def touch_style_notes(self, texts: list[str]) -> None:
        """这条回复真的用到了这些习惯，记一次活跃，衰退从这算起。"""
        if not texts:
            return
        wanted = set(texts)
        now = time.time()
        for note in self.style_notes:
            if note.get("text") in wanted:
                note["ts"] = now

    def adjust_style_note(self, text: str, delta: float) -> bool:
        for note in self.style_notes:
            if note.get("text") == text:
                note["weight"] = round(
                    clamp(float(note.get("weight", 1.0)) + delta, 0.05, 3.0), 3
                )
                note["ts"] = time.time()
                return True
        return False

    def decay_style_weights(self) -> int:
        """久没被用到的习惯慢慢变轻，避免老规矩一直占着位置。"""
        now = time.time()
        changed = 0
        for note in self.style_notes:
            origin = str(note.get("origin") or "")
            if origin in {"manual", "seed", "config"}:
                continue
            age_days = (now - float(note.get("ts") or now)) / 86400
            if age_days < 14:
                continue
            note["weight"] = round(
                clamp(float(note.get("weight", 1.0)) * 0.95, 0.05, 3.0), 3
            )
            changed += 1
        return changed

    def prune_style_notes(self) -> int:
        """被反复差评压到底的习惯，直接从库里清掉。"""
        keep = {"manual", "seed", "config", "reading"}
        before = len(self.style_notes)
        self.style_notes = [
            note
            for note in self.style_notes
            if str(note.get("origin") or "") in keep
            or float(note.get("weight", 1.0)) > 0.08
        ]
        return before - len(self.style_notes)

    def add_style_note(self, text: str, origin: str = "reflect") -> bool:
        text = text.strip()[:120]
        if not text:
            return False
        if BAD_STYLE_RE.search(text):
            return False
        if SCRIPT_NOTE_RE.search(text):
            log.debug("这条像固定应对，不当成说话习惯：%s", text[:40])
            return False
        if META_NOTE_RE.search(text):
            log.debug("这条用了评价词，不收：%s", text[:40])
            return False
        if DIRECT_STYLE_RE.search(text):
            log.debug("这条太直愣，不当成说话习惯：%s", text[:40])
            return False
        tokens = set(tokenize(text))
        for note in self.style_notes:
            if note["text"] == text or jaccard(tokens, set(tokenize(note["text"]))) > 0.7:
                note["weight"] = clamp(float(note.get("weight", 1.0)) + 0.2, 0.05, 3.0)
                note["ts"] = time.time()
                return False
        self.style_notes.append(
            {"text": text, "weight": 1.0, "ts": time.time(), "origin": origin}
        )
        if len(self.style_notes) > MAX_STYLE_NOTES:
            self.style_notes.sort(key=_note_rank, reverse=True)
            self.style_notes = self.style_notes[:MAX_STYLE_NOTES]
        return True

    def reflect_thought(self, text: str) -> None:
        """独处时写下的随想会轻微改变情绪，并偶尔固化成表达习惯。"""
        interest = 1.0 if len(text) > 80 else 0.5
        self.mood["valence"] = clamp(self.mood["valence"] + 0.03 * interest, -1.0, 1.0)
        self.mood["energy"] = clamp(self.mood["energy"] + 0.04 * interest, 0.0, 1.0)
        self.mood["updated"] = time.time()
