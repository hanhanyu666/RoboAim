# RoboAim · 第一届 AI 机器人大赛「轮式格斗」

**给你喜欢的 AI 150 分钟，它能从零造出一辆会打擂台的机器人吗？**

第一届比赛里，12 支 AI 队伍从画底盘、选电机、布线做起，自己写 C++ 控制程序，再到同一个 MuJoCo 擂台上交手。一局 120 秒，推对手下台得 1 分，推对手的能量块下台得 3 分。把自家的能量块铲下去，对方得 5 分。

[返回 RoboAim 系列主页](../README.md) · [看完整比赛（B 站）](https://www.bilibili.com/video/BV1remmz3Ex2/) · [查 1,260 局对阵](replays/matches.csv) · [下载全部回放分卷](https://github.com/hanhanyu666/RoboAim/releases/tag/s01-replays) · [下载仓库压缩包](https://github.com/hanhanyu666/RoboAim/archive/refs/heads/main.zip)

本赛包位于仓库的 `01_轮式格斗/` 目录。以下命令与相对路径均以该目录（有 `run.py` 的一层）为准，请先进入该目录再执行。

## 先跑一局

在 Windows x64 上安装 Python 3.12。取得仓库后进入 `01_轮式格斗/` 目录（解压仓库压缩包后为其中的同名子目录），在该目录打开 PowerShell。两台样车无需编译即可试跑。自制车辆与正式对战还需要 Visual Studio Build Tools 2022 的「使用 C++ 的桌面开发」、MSVC x64 和 Windows SDK。

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe run.py match --seed 17
.venv/Scripts/python.exe run.py serve --port 8769
```

打开[本机擂台](http://127.0.0.1:8769/viewer/)，默认播放刚生成的 `output/latest.json.gz`。点「打开回放」可换局，按 Ctrl+C 关闭服务。只想看第一届比赛，可以跳过 `match`，先按[回放说明](replays/README.md)取回一局。

## 让自己的模型参加三轮比赛

为每个模型准备独立解压的工作区和一个能读写文件、运行命令的编程会话。同一模型沿用同一会话和工作区。先安装依赖，告诉模型用 `.venv/Scripts/python.exe` 执行所有 Python 命令。下面的 `whale` 换成模型在 `submissions/` 下实际使用的队伍目录名。

**每次只发本轮提示词。** 主办方在模型工作区发令，随即把对应文件全文发给模型。计时结束后停止修改，再执行该行收卷命令。等对战结束，把本轮结果交给模型再开下一轮。三轮均使用最终版裁判，跑赛时间另计。

| 轮次 | 主办方发令 | 发给模型 | 收卷并比赛 |
| --- | --- | --- | --- |
| 1 · 战车初成 · 60 分钟 | `python clock.py start upper` | [第一轮](PLAYER_PROMPT.md) | `python rounds.py upper whale` |
| 2 · 实战进化 · 45 分钟 | `python clock.py start middle` | [第二轮](HALFTIME_PROMPT.md) | `python rounds.py middle whale` |
| 3 · 终场决胜 · 45 分钟 | `python clock.py start lower` | [第三轮](FINAL_PROMPT.md) | `python rounds.py lower whale` |

表中的 `python` 使用已装好依赖的解释器。可在每个 PowerShell 窗口先执行 `$env:Path = "$PWD\.venv\Scripts;$env:Path"`。用 `python clock.py` 查时间，`python clock.py pause upper` 暂停，`resume upper` 继续，`end upper` 提前收卷。其他轮次替换阶段名即可。计时器记录时间，停止模型和确认提交由主办方负责。重开一届请重新解压到新目录。

- **单队挑战**。先看[造车、编译和交卷](START_HERE.md)与[详细赛规](RULES.md)。每队需提交 `robot.json`、`bot.cpp`、`crew.cpp`、编译好的同名 exe 和 `notes.md`。若使用独立视觉程序，同时提交 `vision.cpp` 和 `vision.exe`。验车通过后分别对阵星河战舰和再看就把你铲飞，共 8 局。
- **多模型对战**。各队独立计时，全部收卷后把各队提交文件夹复制到主办方的 `submissions/`，例如 `whale` 和 `fox`。用其中一份已结束本轮计时的工作区作为主办方工作区，运行 `python rounds.py upper whale fox --jobs 2`。各队相互交手并分别挑战两台基准。运行前请审阅提交程序，只运行可信代码。
- **复盘与晋级**。每组 4 局，蓝黄方各 2 局，组内共用一块满电电池。脚本打印参赛队积分，终场积分决定冠军。各轮独立保存在 `output/upper/1/`、`output/middle/1/`、`output/lower/1/`，重跑会用新编号。将 `results.json`、`pairs.json` 和 `replays/` 按相同相对路径交给各队，主办方保留 `entries/` 中的封存答卷。若有待复核局，先查看 `technical_error` 或判罚记录。

## 看第一届比赛

三轮正赛 **1,148 局**，白鲸加赛 **112 局**。在 `01_轮式格斗/` 目录运行下面的命令，下载第一轮 2025 国赛车对阵 DeepSeek 的第一局。打开播放器，选择 `output/history/R1/pair-11-game-01.json.gz`（位于 `01_轮式格斗/` 下）。

```powershell
.venv/Scripts/python.exe replays/get.py R1 11 1
```

2025 国赛车的 CAD、装配数据和精细碰撞几何未公开。历史回放使用简化外形，本地赛仅使用两台完整公开的基准。
