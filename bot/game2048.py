from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

from .config import Config
from .llm import DeepSeekClient, LLMError
from .memory import MemoryStore
from .persona import Persona
from .util import clean_reply

log = logging.getLogger("game2048")

DIRECTIONS = ("left", "right", "up", "down")
SIZE = 4


class Board2048:
    """本地 2048：不碰浏览器，棋盘就是一张 4×4 的表。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.board: list[list[int]] = []
        self.score = 0
        self.best = 0
        self.turns = 0
        self.over = False
        if not self.load():
            self.reset()

    def load(self) -> bool:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        board = data.get("board")
        if not isinstance(board, list) or len(board) != SIZE:
            return False
        self.board = [[int(v) for v in row] for row in board]
        self.score = int(data.get("score") or 0)
        self.best = int(data.get("best") or self.score)
        self.turns = int(data.get("turns") or 0)
        self.over = bool(data.get("over"))
        return True

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "board": self.board,
            "score": self.score,
            "best": max(self.best, self.score),
            "turns": self.turns,
            "over": self.over,
            "updated": time.time(),
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def reset(self) -> None:
        self.board = [[0] * SIZE for _ in range(SIZE)]
        self.score = 0
        self.turns = 0
        self.over = False
        self.spawn()
        self.spawn()
        self.save()

    def spawn(self) -> None:
        empty = [
            (r, c) for r in range(SIZE) for c in range(SIZE) if self.board[r][c] == 0
        ]
        if not empty:
            return
        r, c = random.choice(empty)
        self.board[r][c] = 4 if random.random() < 0.1 else 2

    @staticmethod
    def _slide(row: list[int]) -> tuple[list[int], int]:
        values = [v for v in row if v]
        merged: list[int] = []
        gained = 0
        i = 0
        while i < len(values):
            if i + 1 < len(values) and values[i] == values[i + 1]:
                new = values[i] * 2
                merged.append(new)
                gained += new
                i += 2
            else:
                merged.append(values[i])
                i += 1
        merged += [0] * (SIZE - len(merged))
        return merged, gained

    def _rows_for(self, direction: str) -> list[list[tuple[int, int]]]:
        rows: list[list[tuple[int, int]]] = []
        if direction == "left":
            for r in range(SIZE):
                rows.append([(r, c) for c in range(SIZE)])
        elif direction == "right":
            for r in range(SIZE):
                rows.append([(r, c) for c in range(SIZE - 1, -1, -1)])
        elif direction == "up":
            for c in range(SIZE):
                rows.append([(r, c) for r in range(SIZE)])
        else:
            for c in range(SIZE):
                rows.append([(r, c) for r in range(SIZE - 1, -1, -1)])
        return rows

    def can_move(self) -> bool:
        for r in range(SIZE):
            for c in range(SIZE):
                if self.board[r][c] == 0:
                    return True
                if c + 1 < SIZE and self.board[r][c] == self.board[r][c + 1]:
                    return True
                if r + 1 < SIZE and self.board[r][c] == self.board[r + 1][c]:
                    return True
        return False

    def move(self, direction: str) -> bool:
        if direction not in DIRECTIONS or self.over:
            return False
        changed = False
        gained_total = 0
        for coords in self._rows_for(direction):
            line = [self.board[r][c] for r, c in coords]
            new_line, gained = self._slide(line)
            gained_total += gained
            if new_line != line:
                changed = True
                for (r, c), value in zip(coords, new_line):
                    self.board[r][c] = value
        if not changed:
            return False
        self.score += gained_total
        self.best = max(self.best, self.score)
        self.turns += 1
        self.spawn()
        self.over = not self.can_move()
        self.save()
        return True

    def simulate(self, direction: str) -> dict[str, int] | None:
        """不落盘地试走一步，返回收益和局面特征。"""
        if direction not in DIRECTIONS or self.over:
            return None
        board = [row[:] for row in self.board]
        changed = False
        gained_total = 0
        for coords in self._rows_for(direction):
            line = [board[r][c] for r, c in coords]
            new_line, gained = self._slide(line)
            gained_total += gained
            if new_line != line:
                changed = True
                for (r, c), value in zip(coords, new_line):
                    board[r][c] = value
        if not changed:
            return None
        empties = sum(1 for row in board for value in row if value == 0)
        max_tile = max(max(row) for row in board)
        corner = max_tile in (board[0][0], board[0][-1], board[-1][0], board[-1][-1])
        mono = 0
        for row in board:
            for left, right in zip(row, row[1:]):
                if left and right and left >= right:
                    mono += 1
        for col in range(SIZE):
            for up in range(SIZE - 1):
                a, b = board[up][col], board[up + 1][col]
                if a and b and a >= b:
                    mono += 1
        return {"gain": gained_total, "empties": empties, "max_tile": max_tile,
                "corner": 1 if corner else 0, "mono": mono}

    def text(self) -> str:
        lines = []
        for row in self.board:
            lines.append(" ".join(f"{v:>4}" if v else "   ." for v in row))
        return (
            f"2048 棋盘（. 是空格），分数 {self.score}，最好 {self.best}，"
            f"第 {self.turns} 步：\n" + "\n".join(lines)
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "board": self.board,
            "score": self.score,
            "best": max(self.best, self.score),
            "turns": self.turns,
            "over": self.over,
            "updated": time.time(),
        }


class Local2048Session:
    """她在这个本地棋盘上自己走；一步一次小调用，不碰浏览器。"""

    def __init__(
        self,
        cfg: Config,
        store: MemoryStore,
        persona: Persona,
        llm: DeepSeekClient,
        engine: Any,
        owner_id: str,
    ) -> None:
        self.cfg = cfg
        self.game_cfg = cfg.game
        self.store = store
        self.persona = persona
        self.llm = llm
        self.engine = engine
        self.owner_id = owner_id
        self.scope = f"private:{owner_id}"
        self.board = Board2048(cfg.root / "data" / "games" / "2048.json")
        self.lessons_path = cfg.root / "data" / "games" / "2048_lessons.json"
        self.lessons: list[str] = []
        self._load_lessons()
        self._stop = False
        self._session_reward = 0

    def _load_lessons(self) -> None:
        try:
            data = json.loads(self.lessons_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        items = data.get("lessons") if isinstance(data, dict) else None
        if isinstance(items, list):
            self.lessons = [str(x)[:60] for x in items if str(x).strip()][:6]

    def _save_lessons(self) -> None:
        try:
            self.lessons_path.parent.mkdir(parents=True, exist_ok=True)
            self.lessons_path.write_text(
                json.dumps({"lessons": self.lessons}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            log.debug("写 2048 经验失败", exc_info=True)

    async def _learn_from_game(self, score: int, turns: int) -> None:
        """打完一局，让她自己总结一条经验，下一局用。"""
        board_text = self.board.text()
        lessons_block = "；".join(self.lessons) or "（还没有）"
        try:
            data = await self.llm.chat_json(
                [
                    {
                        "role": "system",
                        "content": f"你是{self.persona.name}，刚打完一局 2048。只输出 JSON。",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"这局 {score} 分、{turns} 步，最后棋盘：\n{board_text}\n\n"
                            f"你之前的经验：{lessons_block}\n\n"
                            "用一条具体、可执行的策略总结这局（30 字内），"
                            "比如大数该放哪、哪种方向少按、什么时候别硬合。"
                            "不要空话（“要更小心”这种不要）。"
                            '只输出 JSON：{"lesson": "..."}'
                        ),
                    },
                ],
                temperature=0.4,
                max_tokens=80,
            )
        except LLMError as exc:
            log.warning("2048 复盘失败：%s", exc)
            return
        lesson = str((data or {}).get("lesson") or "").strip()[:60]
        if len(lesson) < 6 or lesson in self.lessons:
            return
        self.lessons = (self.lessons + [lesson])[-6:]
        self._save_lessons()
        try:
            self.store.add_knowledge(
                "game",
                "2048",
                summary=f"曾经打到 {score} 分、{turns} 步",
                points=self.lessons[:3],
                takeaway=lesson,
            )
        except Exception:
            log.debug("写 2048 知识卡失败", exc_info=True)
        log.info("2048 新经验：%s", lesson)

    def stop(self) -> None:
        self._stop = True

    def status_text(self) -> str:
        return self.board.text()

    async def run(self) -> None:
        started = time.time()
        day0 = time.strftime("%Y-%m-%d")
        try:
            self._session_start = int(
                self.store.get_kv(f"life_tokens:{day0}", "0") or 0
            )
        except ValueError:
            self._session_start = 0
        session_moves = 0
        while True:
            if self._stop or self.store.get_kv("game_stop", "0") == "1":
                log.info("2048 暂停，棋盘保留")
                return
            if session_moves >= self.game_cfg.max_turns:
                await self._summarize_progress()
                log.info("2048 本次步数到上限，先歇")
                return
            if time.time() - started > self.game_cfg.max_minutes * 60:
                await self._summarize_progress()
                await self._say("时间到了，今天先不玩了。")
                return
            day = time.strftime("%Y-%m-%d")
            try:
                used = int(self.store.get_kv(f"game_tokens:{day}", "0") or 0)
                life_spent = int(
                    self.store.get_kv(f"life_tokens:{day}", "0") or 0
                )
            except ValueError:
                used = 0
                life_spent = 0
            session_used = max(0, life_spent - self._session_start)
            if used + session_used >= self.game_cfg.daily_token_budget:
                self._pause_until_tomorrow()
                log.info("2048 今天额度用完")
                return
            if life_spent >= self.cfg.life.daily_token_budget - 2000:
                self._pause_until_tomorrow()
                log.info("2048 今天自主额度快用完")
                return
            if self.board.over:
                await self._summarize_progress()
                await self._learn_from_game(self.board.score, self.board.turns)
                if self.store.get_kv("speech_after_game", "0") == "1":
                    self.store.set_kv("speech_after_game", "0")
                    flag = self.cfg.root / "data" / "speech_marathon.flag"
                    flag.parent.mkdir(parents=True, exist_ok=True)
                    flag.write_text("{}", encoding="utf-8")
                    log.info("2048 收工，转去学说话")
                    return
                score, turns = self.board.score, self.board.turns
                await self._maybe_report(score, turns, self.board.best)
                self.board.reset()
                self._session_reward = 0
                session_moves = 0
                await asyncio.sleep(2)
                continue
            direction = self._pick_direction()
            if direction is None:
                self.board.over = True
                continue
            before_score = self.board.score
            moved = self.board.move(direction)
            if moved:
                empties = sum(1 for row in self.board.board for value in row if value == 0)
                self._session_reward += max(0, self.board.score - before_score) + empties * 2

            session_moves += 1
            log.info(
                "2048：%s %s（%d 分，%d 步）",
                direction,
                "动了" if moved else "没动",
                self.board.score,
                self.board.turns,
            )
            if not moved:
                # 这个方向堵死了，换一个能动的
                for alt in DIRECTIONS:
                    if alt != direction and self.board.move(alt):
                        break
            if session_moves % 40 == 0:
                await self._summarize_progress()
            await asyncio.sleep(1.5)

    def _policy_weights(self) -> dict[str, float]:
        path = self.cfg.root / "data" / "games" / "2048_policy.json"
        weights = {
            "gain": 3.0,
            "empty": 8.0,
            "corner": 2.0,
            "mono": 1.0,
            "depth": 2.0,
            "spawn_sample": 8.0,
        }
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return weights
        if not isinstance(data, dict):
            return weights
        for key, value in weights.items():
            try:
                weights[key] = float(data.get(key, value))
            except (TypeError, ValueError):
                pass
        return weights

    def _apply_board(
        self, board: list[list[int]], direction: str
    ) -> tuple[list[list[int]], int] | None:
        """纯试走：不落盘、不生成新块，拿来往后推演。"""
        new = [row[:] for row in board]
        gained = 0
        changed = False
        for coords in self.board._rows_for(direction):
            line = [new[r][c] for r, c in coords]
            out, g = self.board._slide(line)
            gained += g
            if out != line:
                changed = True
                for (r, c), value in zip(coords, out):
                    new[r][c] = value
        if not changed:
            return None
        return new, gained

    @staticmethod
    def _board_value(
        board: list[list[int]], gained: float, weights: dict[str, float]
    ) -> float:
        empties = 0
        max_tile = 0
        for row in board:
            for value in row:
                if value == 0:
                    empties += 1
                elif value > max_tile:
                    max_tile = value
        corner = max_tile in (
            board[0][0], board[0][-1], board[-1][0], board[-1][-1]
        )
        mono = 0
        for row in board:
            for left, right in zip(row, row[1:]):
                if left and right and left >= right:
                    mono += 1
        for col in range(SIZE):
            for up in range(SIZE - 1):
                a, b = board[up][col], board[up + 1][col]
                if a and b and a >= b:
                    mono += 1
        return (
            weights["gain"] * gained
            + weights["empty"] * empties
            + weights["corner"] * (1 if corner else 0) * (1 + max_tile / 512.0)
            + weights["mono"] * mono * 0.5
        )

    def _best_value(
        self,
        board: list[list[int]],
        gained: float,
        moves_left: int,
        weights: dict[str, float],
    ) -> float:
        if moves_left <= 0:
            return self._board_value(board, gained, weights)
        best: float | None = None
        for direction in DIRECTIONS:
            applied = self._apply_board(board, direction)
            if applied is None:
                continue
            new_board, g = applied
            if moves_left <= 1:
                value = self._board_value(new_board, gained + g, weights)
            else:
                value = self._chance_value(
                    new_board, gained + g, moves_left - 1, weights
                )
            best = value if best is None else max(best, value)
        if best is None:
            return self._board_value(board, gained, weights) - 50.0
        return best

    def _chance_value(
        self,
        board: list[list[int]],
        gained: float,
        moves_left: int,
        weights: dict[str, float],
    ) -> float:
        """新块会随机冒出来：按 90% 出 2、10% 出 4 取期望。"""
        empties = [
            (r, c) for r in range(SIZE) for c in range(SIZE) if board[r][c] == 0
        ]
        if not empties:
            return self._best_value(board, gained, moves_left, weights)
        cap = max(1, int(weights.get("spawn_sample", 8)))
        cells = empties if len(empties) <= cap else random.sample(empties, cap)
        total = 0.0
        for r, c in cells:
            board[r][c] = 2
            total += 0.9 * self._best_value(board, gained, moves_left, weights)
            board[r][c] = 4
            total += 0.1 * self._best_value(board, gained, moves_left, weights)
            board[r][c] = 0
        return total / len(cells)

    def _direction_value(
        self,
        board: list[list[int]],
        direction: str,
        depth: int,
        weights: dict[str, float],
    ) -> float | None:
        applied = self._apply_board(board, direction)
        if applied is None:
            return None
        new_board, gained = applied
        if depth <= 1:
            return self._board_value(new_board, gained, weights)
        return self._chance_value(new_board, gained, depth - 1, weights)

    def _pick_direction(self) -> str | None:
        """往后推演一两步，按新块出现的期望选方向。"""
        weights = self._policy_weights()
        depth = max(1, min(int(weights.get("depth", 2)), 3))
        scored: list[tuple[float, str]] = []
        for direction in DIRECTIONS:
            value = self._direction_value(
                self.board.board, direction, depth, weights
            )
            if value is not None:
                scored.append((value, direction))
        if not scored:
            return None
        scored.sort(reverse=True)
        explore = 0.15 if depth <= 1 else 0.05
        if len(scored) > 1 and random.random() < explore:
            return scored[1][1]
        return scored[0][1]

    async def _summarize_progress(self) -> None:
        """走了一会儿就停下来看一眼，攒一条能直接用的经验。"""
        score, turns = self.board.score, self.board.turns
        if turns < 20:
            return
        board_text = self.board.text()
        lessons_block = "；".join(self.lessons) or "（还没有）"
        try:
            data = await self.llm.chat_json(
                [
                    {
                        "role": "system",
                        "content": (
                            f"你是{self.persona.name}，正在玩 2048，"
                            "中途停下看一眼棋盘。只输出 JSON。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"现在 {score} 分、{turns} 步，这局累计局面分 "
                            f"{self._session_reward}。棋盘：\n{board_text}\n\n"
                            f"你之前攒的经验：{lessons_block}\n\n"
                            "看这局走到现在，总结 1~2 条具体的手上动作，"
                            "能直接拿去走下一步的那种：大数压在哪一角、哪一列别乱动、"
                            "什么时候宁可往空多的一边走。"
                            "别写“要冷静”“多想想”这种空话。"
                            '只输出 JSON：{"lessons": ["...", "..."]}'
                        ),
                    },
                ],
                temperature=0.4,
                max_tokens=180,
            )
        except LLMError as exc:
            log.warning("2048 中途总结失败：%s", exc)
            return
        items = (data or {}).get("lessons")
        if isinstance(items, list):
            added = 0
            for raw in items:
                lesson = str(raw or "").strip()[:60]
                if len(lesson) < 6 or lesson in self.lessons:
                    continue
                self.lessons = (self.lessons + [lesson])[-6:]
                added += 1
                log.info("2048 新经验：%s", lesson)
            if added:
                self._save_lessons()
        try:
            best_mood = int(self.store.get_kv("game_best_mood", "0") or 0)
        except ValueError:
            best_mood = 0
        if score > best_mood and score >= 256:
            self.store.set_kv("game_best_mood", score)
            self.persona.appraise("game_win", 0.8, note=f"2048 打到 {score} 分")

    async def _maybe_report(
        self, score: int, turns: int, best: int = 0
    ) -> None:
        """静默模式下，只有真的破了最好成绩、且隔了足够久，才说一句。"""
        if self.store.get_kv("game_stop", "0") == "1":
            return
        try:
            if time.time() < float(
                self.store.get_kv("game_pause_until", "0") or 0
            ):
                return
        except ValueError:
            pass
        if not getattr(self.game_cfg, "quiet_reports", True):
            await self._say(f"这局 {score} 分，{turns} 步，我开新局。")
            return
        if score < int(getattr(self.game_cfg, "report_min_score", 512)):
            return
        if best and score < best:
            return
        try:
            last_score = int(self.store.get_kv("game_report_score", "0") or 0)
            last_at = float(self.store.get_kv("game_report_at", "0") or 0)
        except ValueError:
            last_score, last_at = 0, 0.0
        if score <= last_score:
            return
        gap = int(getattr(self.game_cfg, "report_gap_hours", 6)) * 3600
        if time.time() - last_at < gap:
            return
        line = ""
        try:
            line = await self.llm.chat(
                [
                    {"role": "system", "content": self.persona.render_card()},
                    {
                        "role": "user",
                        "content": (
                            f"你刚打完一局 2048，{score} 分、{turns} 步，"
                            f"确实是你自己的最好成绩（之前报过 {last_score} 分）。"
                            "分数照实说，别夸大成“破纪录”之外的说法。"
                            "用一句短话跟主人提一下，像随口说的，不要报告口气。"
                        ),
                    },
                ],
                temperature=0.9,
                max_tokens=80,
            )
        except LLMError:
            return
        line = clean_reply(line or "", self.persona.name).strip()
        if not line:
            return
        await self._say(line)
        self.store.set_kv("game_report_score", score)
        self.store.set_kv("game_report_at", time.time())

    def _pause_until_tomorrow(self) -> None:
        try:
            today = time.strftime("%Y-%m-%d")
            midnight = time.mktime(
                time.strptime(today + " 00:05", "%Y-%m-%d %H:%M")
            ) + 86400
            self.store.set_kv("game_pause_until", midnight)
        except Exception:
            pass

    async def _say(self, text: str) -> None:
        try:
            last = self.store.get_kv("game_notice", "")
        except Exception:
            last = ""
        now = time.time()
        if last:
            try:
                old_text, old_ts = last.rsplit("|", 1)
                if old_text == text and now - float(old_ts) < 6 * 3600:
                    return
            except ValueError:
                pass
        self.store.set_kv("game_notice", f"{text}|{now}")
        try:
            await self.engine.deliver(
                self.scope, text, allow_followup=False, user_id=self.owner_id
            )
        except Exception:
            log.debug("2048 汇报失败", exc_info=True)
