from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from bot.audio import AudioReader
from bot.browser import BrowserAgent
from bot import tokens
from bot.chat import ChatEngine, IncomingMessage
from bot.config import Config, load_config
from bot.draw import ImageGen
from bot.learning import Learner
from bot.pydraw import PyDrawer
from bot.life import DailyLife
from bot.llm import DeepSeekClient, LLMError
from bot.memory import MemoryStore
from bot.napcat_watch import watch as napcat_watch
from bot.onebot import OneBotClient
from bot.persona import Persona
from bot.proactive import Proactive
from bot.share import GroupShare
from bot.social import Social
from bot.stickers import StickerBook
from bot.styleaudit import StyleAuditor
from bot.tieba import TiebaAgent
from bot.commitments import Commitments
from bot.curriculum import curriculum_scheduler
from bot.groupbook import GroupBook
from bot.ptuner import ptuner_scheduler
from bot.tuner import tuner_scheduler
from bot.vision import VisionReader
from bot.visual import VisualFeed

log = logging.getLogger("main")


def setup_logging(level: str, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    log_dir = root / "data"
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)-9s %(message)s", "%H:%M:%S"
    )
    file_handler = RotatingFileHandler(
        log_dir / "bot.log", maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    handlers: list[logging.Handler] = [file_handler]
    if sys.stdout is not None:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        handlers.insert(0, console)
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        handlers=handlers,
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("websockets").setLevel(logging.WARNING)


class ConsoleInput:
    """在后台线程里读 stdin，避免 Windows 上 input() 卡住事件循环。"""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.loop = asyncio.get_running_loop()

    def start(self) -> None:
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        while True:
            try:
                line = sys.stdin.readline()
            except Exception:
                line = ""
            if not line:
                self.loop.call_soon_threadsafe(self.queue.put_nowait, None)
                return
            self.loop.call_soon_threadsafe(self.queue.put_nowait, line)

    async def get(self) -> str | None:
        return await self.queue.get()


def print_banner(cfg: Config, persona: Persona) -> None:
    print("=" * 58)
    print(f"  {persona.name} · DeepSeek 人格聊天机器人（本地试聊模式）")
    print("=" * 58)
    print(f"  性格：{persona.mood_label()}")
    print("  命令：/status 看状态 · /memory 看记忆 · /reflect 立刻反思")
    print("        /think 让它独处想点事 · /exit 退出")
    print("=" * 58)
    print()


def print_status(engine: ChatEngine, learner: Learner) -> None:
    data = engine.status()
    data["learning"] = learner.status()
    print(json.dumps(data, ensure_ascii=False, indent=2))


def print_memories(store: MemoryStore, limit: int = 12) -> None:
    rows = store.recent_memories(limit=limit)
    if not rows:
        print("（还没有记忆）")
        return
    for row in rows:
        print(f"- [{row['kind']}] {row['text']}  (重要度 {row['importance']:.2f})")


async def simulate_loop(cfg: Config, engine: ChatEngine, learner: Learner) -> None:
    scope = "private:10001"

    async def simulate_sender(_scope: str, text: str) -> None:
        print(f"{engine.persona.name}> {text}", flush=True)

    engine.sender = simulate_sender
    reader = ConsoleInput()
    reader.start()
    print_banner(cfg, engine.persona)

    while True:
        sys.stdout.write("你> ")
        sys.stdout.flush()
        try:
            line = await reader.get()
        except asyncio.CancelledError:
            raise
        if line is None:
            break
        line = line.strip()
        if not line:
            continue
        if line in {"/exit", "/quit", "exit", "quit"}:
            break
        if line == "/status":
            print_status(engine, learner)
            continue
        if line == "/memory":
            print_memories(engine.store)
            continue
        if line == "/reflect":
            print("（正在整理记忆…）")
            try:
                await learner.reflect(scope)
            except LLMError as exc:
                print(f"（整理失败：{exc}）")
            continue
        if line == "/think":
            print("（让它一个人待会儿…）")
            try:
                await learner.autonomous_thought()
            except LLMError as exc:
                print(f"（想不出来：{exc}）")
            continue

        await engine.on_message(
            IncomingMessage(kind="private", user_id="10001", nickname="你", text=line)
        )
        await engine.wait_idle(scope)
        print()


async def qq_mode(
    cfg: Config,
    engine: ChatEngine,
    learner: Learner,
    life: DailyLife | None,
    visual_feed: VisualFeed | None = None,
) -> None:
    client = OneBotClient(cfg.qq, engine.on_message)
    engine.sender = client.send_text
    log.info("QQ 接入模式：%s", cfg.qq.mode)
    proactive = Proactive(cfg, engine.store, engine.persona, engine.llm, engine)
    proactive.friend_check = client.is_friend
    engine.on_reply = proactive.note_promise
    engine.message_fetcher = client.get_message
    social = Social(
        cfg, engine.store, engine.persona, client, browser=engine.browser
    )
    learner.social = social
    engine.sticker_book = StickerBook(
        cfg.root, fetch_image=social.fetch_image_b64, llm=engine.llm
    )
    engine.segment_sender = client.send_segments
    engine.image_gen = ImageGen(cfg, llm=engine.llm)
    engine.py_drawer = PyDrawer(cfg)
    engine.audio_reader = AudioReader(
        cfg, record_fetcher=client.get_record, name=engine.persona.name
    )
    if life is not None:
        life.social = social
    sharer = GroupShare(
        cfg,
        engine.store,
        engine.persona,
        engine.llm,
        client,
        engine.browser,
        social,
        engine,
    )
    proactive.share = sharer
    engine.approver = proactive
    style_auditor = StyleAuditor(
        cfg, engine.store, engine.persona, engine.llm
    )
    async def group_sync() -> None:
        """定期从 NapCat 同步群号→群名，供“去摸鱼群说...”这类指令使用。"""
        book = GroupBook(cfg.root)
        while True:
            ok = False
            try:
                groups = await client.get_groups()
                if groups:
                    book.update_many(groups)
                    ok = True
            except Exception:
                log.debug("同步群名失败", exc_info=True)
            await asyncio.sleep(1800 if ok else 60)

    async def outbox_loop() -> None:
        """命令行/看板排进来的消息，由 Bot 用当前连接发出去。"""
        path = cfg.root / "data" / "outbox.jsonl"
        while True:
            if path.exists():
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                except OSError:
                    lines = []
                path.unlink(missing_ok=True)
                for line in lines:
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    scope = str(item.get("scope") or "")
                    text = str(item.get("text") or "").strip()
                    if not scope or not text:
                        continue
                    try:
                        mid = await client.send_text(scope, text)
                        if not mid:
                            log.warning(
                                "发件箱没发出去（风控或断线），不记成已发：%s", scope
                            )
                            continue
                        engine.store.add_message(scope, "bot", engine.persona.name, "bot", text)
                        log.info("发件箱已发 %s：%s", scope, text[:60])
                    except Exception:
                        log.warning("发件箱发送失败 %s", scope, exc_info=True)
            await asyncio.sleep(3)

    async def embed_backfill(store: Any) -> None:
        """启动后慢慢给旧记忆补向量，别卡住聊天。"""
        while True:
            try:
                done = store.backfill_embeddings(batch=24, limit=72)
                done += store.backfill_profile_embeddings(batch=12, limit=24)
            except Exception:
                log.exception("补记忆向量失败")
                return
            if not done:
                return
            await asyncio.sleep(0.3)

    async def ask_for_work(body: Any) -> None:
        """饿到发慌又没钱，就自己去找主人要活干。"""
        from bot.money import balance
        from bot.util import clean_reply

        if not cfg.qq.admins:
            return
        if body.asleep or body.data.get("order"):
            return
        if float(body.data.get("hunger") or 0) < 0.82:
            return
        if balance(engine.store) >= 6:
            return
        now = time.time()
        day = time.strftime("%Y-%m-%d")
        last = float(engine.store.get_kv("ask_work_at", "0") or 0)
        count = int(engine.store.get_kv(f"ask_work_count:{day}", "0") or 0)
        if now - last < 90 * 60 or count >= 3:
            return
        # 先把冷却记上，生成失败也别每分钟重试烧钱
        engine.store.set_kv("ask_work_at", str(now))
        engine.store.set_kv(f"ask_work_count:{day}", str(count + 1))
        try:
            text = await engine.llm.chat(
                [
                    {
                        "role": "system",
                        "content": engine.persona.render_card(),
                    },
                    {
                        "role": "user",
                        "content": (
                            "你现在饿得慌，零花钱又不够买吃的。跟主人开口要活干："
                            "说清你能做什么、多少钱一件（三五块也行），一两句，"
                            "像平时说话，别用固定句式，别写列表。"
                        ),
                    },
                ],
                temperature=0.9,
                max_tokens=140,
            )
        except Exception:
            log.debug("要活干的话没生成出来", exc_info=True)
            return
        text = clean_reply(text, engine.persona.name).strip()
        if not text:
            return
        scope = f"private:{cfg.qq.admins[0]}"
        path = cfg.root / "data" / "outbox.jsonl"
        try:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps({"scope": scope, "text": text}, ensure_ascii=False)
                    + "\n"
                )
        except OSError:
            return
        log.info("她饿得去要活干了：%s", text[:60])

    async def self_care(body: Any) -> None:
        """饿了渴了不用等谁问，自己下单。"""
        from bot.money import balance, price_of

        if body.asleep or (body.data.get("order") or {}).get("item"):
            return
        hunger = float(body.data.get("hunger") or 0)
        thirst = float(body.data.get("thirst") or 0)
        impulse = float(engine.persona.traits.get("self_control", 0.5)) < 0.4
        floor = 1 if impulse else 2
        if body.level("hunger") < floor and body.level("thirst") < floor:
            return
        now = time.time()
        last = float(engine.store.get_kv("self_order_at", "0") or 0)
        if now - last < 20 * 60:
            return
        wallet = balance(engine.store)
        if wallet < 2:
            return
        fav = body.data.get("favorites") or {}
        pool: list[str] = []
        if body.level("hunger") >= 2:
            pool.extend(fav.get("food") or [])
        if body.level("thirst") >= 2:
            pool.extend(fav.get("drink") or [])
        priced = [
            (name, price_of(name) or 0)
            for name in pool
            if (price_of(name) or 0) <= wallet
        ]
        if not priced:
            return
        name, price = sorted(priced, key=lambda item: item[1], reverse=True)[0]
        if not body.place_order(name, price, now):
            return
        body.save()
        engine.store.set_kv("self_order_at", str(now))
        log.info("她自己点了%s（%g 元）", name, price)

    async def maybe_nap(body: Any) -> None:
        """累到撑不住就自己眯一会儿，不用等人说。"""
        if body.asleep or float(body.data.get("nap_until") or 0):
            return
        if body.level("energy") < 3:
            return
        now = time.time()
        last = float(engine.store.get_kv("nap_at", "0") or 0)
        if now - last < 90 * 60:
            return
        if not body.nap(35):
            return
        body.save()
        engine.store.set_kv("nap_at", str(now))
        log.info("她累了，自己眯一会儿（精力 %.2f）", float(body.data["energy"]))

    async def keeper_loop() -> None:
        """每小时推进一次示例城：同学在干嘛、外面出了什么事。"""
        from bot import keeper

        while True:
            if not cfg.world.enabled:
                await asyncio.sleep(600)
                continue
            try:
                llm = getattr(engine, "cheap_llm", None) or engine.llm
                await keeper.tick(cfg, engine.store, llm)
            except Exception:
                log.exception("世界推进出错")
            await asyncio.sleep(600)

    async def event_loop() -> None:
        """白天随机出点事，让她真去处理。"""
        from bot import events as event_mod
        from bot.body import Body

        while True:
            if not cfg.body.enabled:
                await asyncio.sleep(300)
                continue
            try:
                body = Body(engine.store, cfg)
                body.tick()
                now = time.time()
                local = time.localtime(now)
                day_ok = 9 <= local.tm_hour < 22 and not body.asleep
                plan = event_mod.load_plan(engine.store)
                if plan is None:
                    if day_ok:
                        plan = {
                            "date": time.strftime("%Y-%m-%d", local),
                            "items": event_mod.plan_day(now),
                        }
                        event_mod.save_plan(engine.store, plan)
                elif day_ok:
                    due = [
                        item
                        for item in plan.get("items") or []
                        if not item.get("fired") and float(item.get("ts") or 0) <= now
                    ]
                    last_at = float(
                        engine.store.get_kv(event_mod.LAST_KEY, "0") or 0
                    )
                    if due and now - last_at >= event_mod.MIN_GAP_SECONDS:
                        item = due[0]
                        event = event_mod.pick_event(engine.store)
                        text = event_mod.apply(engine.store, body, engine.persona, event)
                        body.save()
                        item["fired"] = True
                        event_mod.save_plan(engine.store, plan)
                        event_mod.mark_fired(engine.store, str(event["id"]))
                        engine.store.set_kv(event_mod.LAST_KEY, str(now))
                        log.info("随机事件：%s", text)
            except Exception:
                log.exception("随机事件出错")
            await asyncio.sleep(300)

    async def body_loop() -> None:
        """每分钟推进她的身体：饿、渴、困，以及到点睡觉/醒来。"""
        from bot.body import Body

        last_asleep: bool | None = None
        while True:
            if not cfg.body.enabled:
                await asyncio.sleep(300)
                continue
            try:
                body = Body(engine.store, cfg)
                body.tick()
                arrived = str(body.data.pop("arrived", "") or "")
                if arrived:
                    relief = int(body.data.pop("arrived_relief", 0) or 0)
                    engine.persona.appraise(
                        "fed",
                        1.0 + 0.25 * min(4, relief),
                        note=f"外卖到了：{arrived}",
                    )
                    engine.persona.save()
                body.save()
                from bot.money import maybe_allowance

                granted = maybe_allowance(engine.store)
                if granted:
                    log.info("发了今天的零花钱：%.0f 元", granted)
                await ask_for_work(body)
                await self_care(body)
                await maybe_nap(body)
                if last_asleep is not None and last_asleep != body.asleep:
                    if body.asleep:
                        log.info("身体：她睡着了")
                    else:
                        log.info("身体：她醒了")
                        notes = [
                            str(item.get("text") or "")
                            for item in (body.data.get("notes") or [])
                        ]
                        slept = next(
                            (n for n in reversed(notes) if n.startswith("睡了")),
                            "",
                        )
                        if slept:
                            engine.store.add_memory(
                                f"今天{slept}，醒来的时候有点分不清是真的还是刚才想起的。",
                                kind="episode",
                                subject="self",
                                scope=None,
                                importance=0.5,
                                source="body",
                            )
                last_asleep = body.asleep
            except Exception:
                log.exception("推进身体状态失败")
            await asyncio.sleep(60)

    tasks = [
        asyncio.create_task(client.run(), name="onebot"),
        asyncio.create_task(group_sync(), name="group-sync"),
        asyncio.create_task(outbox_loop(), name="outbox"),
        asyncio.create_task(learner.run_scheduler(), name="learner"),
        asyncio.create_task(body_loop(), name="body"),
        asyncio.create_task(event_loop(), name="events"),
        asyncio.create_task(keeper_loop(), name="keeper"),
        asyncio.create_task(proactive.run_scheduler(), name="proactive"),
        asyncio.create_task(proactive.promise_loop(), name="promises"),
        asyncio.create_task(social.run_scheduler(), name="social"),
        asyncio.create_task(sharer.run_scheduler(), name="share"),
        asyncio.create_task(style_auditor.run_scheduler(), name="style-audit"),
        asyncio.create_task(tuner_scheduler(cfg.root), name="tuner"),
        asyncio.create_task(ptuner_scheduler(cfg.root), name="ptuner"),
        asyncio.create_task(
            curriculum_scheduler(
                cfg, engine.store, engine.persona, engine.llm, engine.browser
            ),
            name="curriculum",
        ),
        asyncio.create_task(
            napcat_watch(cfg.root, lambda: client.connected),
            name="napcat-watch",
        ),
    ]
    # 补向量是收尾就结束的活儿，不能放进“谁先结束就退出”的主任务列表
    embed_task = asyncio.create_task(
        embed_backfill(engine.store), name="embed-backfill"
    )
    if engine.browser is not None and visual_feed is not None:
        tasks.append(
            asyncio.create_task(
                engine.browser.run_visual_loop(), name="visual"
            )
        )
    if engine.browser is not None:
        tasks.append(
            asyncio.create_task(
                engine.auto_resume_game(), name="game-resume"
            )
        )
    if engine.commitments is not None:
        tasks.append(
            asyncio.create_task(engine.commitments.run_loop(), name="commitments")
        )
    if life is not None:
        tasks.append(asyncio.create_task(life.run_scheduler(), name="life"))
    stop_flag = cfg.root / "data" / "stop.flag"
    stop_flag.unlink(missing_ok=True)

    async def watch_stop() -> None:
        while True:
            if stop_flag.exists():
                stop_flag.unlink(missing_ok=True)
                log.info("收到停止信号，正在优雅退出")
                return
            await asyncio.sleep(1)

    watcher = asyncio.create_task(watch_stop(), name="stop-watcher")
    all_tasks = tasks + [watcher]
    try:
        done, _ = await asyncio.wait(all_tasks, return_when=asyncio.FIRST_COMPLETED)
        if watcher in done:
            for task in tasks:
                task.cancel()
    finally:
        stop_flag.unlink(missing_ok=True)
        for task in all_tasks:
            task.cancel()
        await asyncio.gather(*all_tasks, return_exceptions=True)
        await social.close()
        await client.stop()
        if not embed_task.done():
            embed_task.cancel()


async def run(cfg: Config, simulate: bool, check: bool) -> int:
    store = MemoryStore(cfg.db_path, cfg.memory.half_life_hours)

    def _record_life_usage(
        bucket: str, prompt_tokens: int, completion_tokens: int, model: str
    ) -> None:
        total = prompt_tokens + completion_tokens
        if total <= 0:
            return
        day = time.strftime("%Y-%m-%d")
        if cfg.cheap.enabled and cfg.cheap.model and model == cfg.cheap.model:
            store.bump_kv(f"cheap_tokens:{day}", total)
            store.bump_kv(f"cheap_calls:{day}", 1)
        if bucket != "life":
            return
        store.bump_kv(f"life_tokens:{day}", total)

    tokens.set_usage_callback(_record_life_usage)

    persona = Persona.load(cfg.persona, cfg.persona_path)
    llm = DeepSeekClient(cfg.deepseek)
    cheap = (
        DeepSeekClient(cfg.cheap)
        if cfg.cheap.enabled and cfg.cheap.api_key
        else None
    )
    if cheap is not None:
        log.info("便宜模型已启用：%s（%s）", cfg.cheap.model, cfg.cheap.base_url)
    learner = Learner(cfg, store, persona, llm)
    visual_feed = VisualFeed(cfg.root)
    vision = (
        VisionReader(cfg, feed=visual_feed) if cfg.vision.enabled else None
    )
    browser = (
        BrowserAgent(cfg, llm, vision=vision, feed=visual_feed)
        if cfg.browser.enabled
        else None
    )
    engine = ChatEngine(
        cfg, store, persona, llm, learner, vision=vision, browser=browser
    )
    engine.visual_feed = visual_feed
    engine.cheap_llm = cheap
    engine.commitments = Commitments(
        cfg, engine.store, engine.persona, engine.llm, engine, engine.browser
    )
    tieba = (
        TiebaAgent(cfg, store, persona, llm, browser)
        if cfg.tieba.enabled and browser is not None
        else None
    )
    life = (
        DailyLife(cfg, store, persona, llm, browser, tieba=tieba)
        if cfg.life.enabled
        else None
    )

    try:
        if check:
            print(f"正在测试 DeepSeek（{cfg.deepseek.model}）…")
            try:
                reply = await llm.chat(
                    [{"role": "user", "content": "只回复两个字：正常"}],
                    max_tokens=16,
                )
            except LLMError as exc:
                print(f"连接失败：{exc}")
                return 1
            print(f"DeepSeek 正常，返回：{reply}")
            stats = store.stats()
            print(f"本地数据库：{cfg.db_path}（消息 {stats['messages']} 条，记忆 {stats['memories']} 条）")
            print(f"当前人格：{persona.name}，{persona.mood_label()}")
            return 0

        if simulate:
            scheduler = asyncio.create_task(learner.run_scheduler(), name="learner")
            try:
                await simulate_loop(cfg, engine, learner)
            finally:
                scheduler.cancel()
                await asyncio.gather(scheduler, return_exceptions=True)
            return 0

        await qq_mode(cfg, engine, learner, life, visual_feed)
        return 0
    finally:
        await engine.close()
        await learner.close()
        if life is not None:
            await life.close()
        if vision is not None:
            await vision.close()
        if browser is not None:
            await browser.close()
        await llm.close()
        if cheap is not None:
            await cheap.close()
        store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepSeek 人格 QQ 聊天机器人")
    parser.add_argument("--config", default="config.toml", help="配置文件路径")
    parser.add_argument("--simulate", action="store_true", help="不开 QQ，在终端里直接聊")
    parser.add_argument("--check", action="store_true", help="检查配置与 DeepSeek 连通性")
    parser.add_argument(
        "--reset-persona",
        action="store_true",
        help="备份并删除当前人格，下次启动按 config.toml 重建（记忆保留）",
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    args = parser.parse_args(argv)

    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = sys.stdout

    cfg = load_config(args.config)
    setup_logging(args.log_level, cfg.root)

    if cfg.source is None:
        log.warning("没有找到 %s，正在使用内置默认配置", args.config)

    if args.reset_persona:
        path = cfg.persona_path
        if path.exists():
            backup = path.with_name(
                f"persona.backup-{time.strftime('%Y%m%d-%H%M%S')}.json"
            )
            path.replace(backup)
            print(f"已备份当前人格到：{backup}")
            print("下次启动会按 config.toml 重新生成人格，聊天记忆和好感度都保留。")
        else:
            print("还没有生成过人格文件，直接启动就会按 config.toml 创建。")
        return 0

    if not cfg.deepseek.api_key:
        print("还没配置 DeepSeek API Key。")
        print("  1. 打开 https://platform.deepseek.com/ 创建 API Key")
        print(f"  2. 填进 {cfg.root / 'config.toml'} 的 [deepseek] api_key")
        print("     或者设置环境变量 DEEPSEEK_API_KEY")
        return 2

    try:
        return asyncio.run(run(cfg, args.simulate, args.check))
    except KeyboardInterrupt:
        print("\n再会。")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
