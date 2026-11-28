# AI BOT · 说人话的 QQ 陪伴机器人

一个跑在自己电脑上的 QQ 聊天机器人：有人格、有记忆、有一点自己的日子。
不是为了"像 AI 一样回答问题"，而是为了**说话像个人**。

- 人格、情绪、说话习惯都会随经历缓慢改变
- 长期记忆、人物画像、群画像
- 可选的"身体"：饿、渴、累、疼、睡觉、零花钱、外卖
- 可选的"世界"：学校、课程表、同学邻居，外加一个每小时推进一次的世界 KP
- 可选的日程：她自己给自己排事做
- 五个开关，不想要哪块就关掉

## 快速开始

需要 Python **3.10+**。

```bash
pip install -r requirements.txt
cp config.example.toml config.toml     # Windows: copy config.example.toml config.toml
```

1. 打开 `config.toml`，填 `[deepseek] api_key`（DeepSeek 官方可注册，充一点够用很久）
2. 装 [NapCat](https://github.com/NapNeko/NapCatQQ/releases) 到 `NapCat/` 目录，启动并用**小号**扫码
3. NapCat 的 OneBot WebSocket 监听 `127.0.0.1:3001`
4. 启动：

```bash
python run.py
```

5. 打开看板：`http://127.0.0.1:8848/`，在「设置」里填人设、API、QQ

不想装 Python 的话，可以用 Release 里的**便携版**，解压双击即可。

## 她会什么

| 模块 | 内容 |
|---|---|
| 人格 | 15 个维度：温柔、毒舌、好奇、耐心、傲气、爱玩、直爽、情绪化、小坏、敏感、依赖、责任心、乐观、自控、记仇 |
| 记忆 | 情景记忆、事实、偏好、关系、随想；会衰减、会整理、会检索 |
| 说话习惯 | 从对话里学"怎么说人话"，也会忘掉不用的；可以在看板里标"像人 / 像AI"训练 |
| 身体（可选） | 饿、渴、累、疼、想上厕所、睡觉、零花钱、便利店点单 |
| 世界（可选） | 学校、课程表、同学邻居、随机事件、世界 KP |
| 日程（可选） | 每天给自己排几件事，做完写日记 |
| 视频（可选） | 自己找视频看，优先抓 B 站 CC 字幕 |
| 2048（可选） | 自己玩，还会调参 |

开关在 `config.toml` 的 `[body] [world] [life] [video] [game]`，也是看板「设置 → 4 运行」里的五个勾选框。

## 说人话

这个项目的核心不是模型，是**怎么让模型不像 AI**。

- 方法：`docs/说人话.md`
- 训练数据：`data/seed_style_notes.json`（一批人工筛过的说话习惯，可直接继承）
- 训练方式：对话后在看板里点「像人 / 像AI」，权重会写回习惯库

## 世界观

`data/world.example.json` 是模板，复制成 `data/world.json` 再改：

```bash
cp data/world.example.json data/world.json
```

里面有城市、学校、班级、课程表、人物、地点。改完之后：

- 上课时间她会停掉自己的日程
- 世界 KP 每小时按这套设定推进一次（同学在干嘛、外面出了什么事）
- 随机事件从这套人里面出

不配也能跑，只是没有"上学"和"外面的动静"。

## 目录

```
bot/            核心：人格、记忆、身体、世界、调度
dashboard.py    本地看板（127.0.0.1:8848）
run.py          启动入口
botctl.py       命令行：start / stop / status / logs / body / money / bots
data/           模板与运行时数据（运行时数据已 gitignore）
docs/说人话.md   去 AI 腔的完整方法
```

## 风险与边界

- **QQ 是非官方协议**（NapCat）。用小号，可能被风控、被踢下线、被封号，风险自担
- 不提供任何绕过风控的功能
- 模型 Key 只存在本地 `config.toml`，不会上传
- 不要把 `data/` 和 `config.toml` 发给别人

## License

MIT
