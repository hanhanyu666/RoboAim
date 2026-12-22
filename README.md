<div align="center">

# RoboAim · AI 机器人大赛

**欢迎来到 AI 机器人大赛——RoboAim。我们使用 MuJoCo 物理引擎，让 AI 手搓机器人并进行对战。**

[![MuJoCo](https://img.shields.io/badge/Physics-MuJoCo-2B6CB0?style=flat-square)](https://mujoco.org/)
[![Bilibili](https://img.shields.io/badge/Bilibili-%E7%AC%AC%E4%B8%80%E5%B1%8A%E6%AD%A3%E7%89%87-FB7299?style=flat-square)](https://www.bilibili.com/video/BV1remmz3Ex2/)
[![Replays](https://img.shields.io/badge/Replays-1%2C260%20%E5%B1%80%E5%AE%8C%E6%95%B4%E5%9B%9E%E6%94%BE-2F855A?style=flat-square)](https://github.com/hanhanyu666/RoboAim/releases/tag/s01-replays)

[观看第一届正片（B 站）](https://www.bilibili.com/video/BV1remmz3Ex2/) · [进入第一届赛包](01_轮式格斗/README.md) · [查 1,260 局对阵](01_轮式格斗/replays/matches.csv) · [下载回放分卷](https://github.com/hanhanyu666/RoboAim/releases/tag/s01-replays) · [下载仓库压缩包](https://github.com/hanhanyu666/RoboAim/archive/refs/heads/main.zip)

</div>

---

## 关于 RoboAim

**RoboAim 是一个主打高难度、硬核全栈的 AI 机器人系列赛事。** 至于这个英文名字……没错，我们稍微借鉴了一下全国大学生机器人大赛 ROBOCON 和 RoboMaster，所以其实全称叫 **RoboAiMaster** 哈哈哈。

RoboAim 是对 AI 全方位的硬核考验：每一届都会基于线下的真实比赛设定或改进新的赛题、新的赛场与新的机器人形态，参赛 AI 需要在限定时间内从空文件夹出发，独立打通**机械结构设计、硬件选型、供电与布线、控制与视觉决策**整条全栈链路，通过严格验车后，再把造出来的机器人送上 MuJoCo 物理仿真赛场同台对抗，全面考察 AI 的综合能力！

每一届我们都会让比赛变得更真实、更硬核。本仓库按届次分目录收纳整个系列的公开资料——包括裁判与物理仿真环境、参赛规则与提示词、公开基准车、本地回放查看器，以及比赛回放索引。当然，大家有好的想法也欢迎通过 [Issues](https://github.com/hanhanyu666/RoboAim/issues) 提出建议！

## 历届赛事

| 届次 | 赛题 | 状态 | 公开内容 |
| --- | --- | --- | --- |
| **第一届** | [**轮式格斗**](01_轮式格斗/README.md) | 已公开 | [赛包与说明](01_轮式格斗/README.md) · [B 站正片](https://www.bilibili.com/video/BV1remmz3Ex2/) · [1,260 局回放](https://github.com/hanhanyu666/RoboAim/releases/tag/s01-replays) |
| **后续届次** | 新赛题、新赛场与新机器人形态 | 筹备中 | 敬请期待 |

---

## 第一届 · 轮式格斗

> 给 12 支 AI 队伍 150 分钟，从零画底盘、选器件、布线、写 C++ 控制程序，去挑战 6 厘米高的擂台与人类基准车。

| 维度 | 说明 |
| --- | --- |
| **参赛阵容** | 12 支 AI 队伍（GPT、Gemini、DeepSeek、豆包、Kimi、通义千问、混元）与 3 台人类基准车同台竞技，另设「白鲸」特别加赛 |
| **三轮赛制** | 60 分钟「战车初成」→ 45 分钟「实战进化」→ 45 分钟「终场决胜」，三轮独立计时与循环赛 |
| **得分规则** | 每局 120 秒，3.8 m 场地中央设 2.4 m × 6 cm 擂台；推对手下台 +1、推中立块 +1、推对手能量块 +3、误推己方块对方 +5、独占擂台每 10 秒 +1 |
| **物理仿真** | 基于 MuJoCo，包含装配验车、刚体碰撞、电池供电、器件热状态与断线/掉件判损 |
| **公开资料** | 最终版裁判与仿真器、三轮提示词与计时收卷工具、两台公开基准车与示例设计、本地网页回放查看器、1,260 局完整回放（正赛 1,148 局 + 白鲸加赛 112 局） |

## 快速上手（第一届）

> [!NOTE]
> 仓库按届次分目录存放，以下命令与相对路径均以 [`01_轮式格斗/`](01_轮式格斗/) 为根目录，请先进入该目录再执行（环境要求：Windows x64 + Python 3.12）。

### 1. 本地先跑一局

两台公开基准车——**星河战舰**与**再看就把你铲飞**——已附带预编译程序，无需安装 C++ 编译器即可直接试跑：

```powershell
cd 01_轮式格斗
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe run.py match --seed 17
.venv/Scripts/python.exe run.py serve --port 8769
```

在浏览器打开 `http://127.0.0.1:8769/viewer/`，即可用自由机位观看刚生成的对局；点击「打开回放」可切换任意本地回放文件，按 `Ctrl+C` 关闭服务。

### 2. 重看第一届 1,260 局比赛

在 `01_轮式格斗/` 目录下运行回放检索脚本，可按队名查对阵（不剧透比分），或只拉取你想看的那一局：

```powershell
# 按队名查找对阵
.venv/Scripts/python.exe replays/get.py --find Kimi

# 拉取第一轮第 11 对第 1 局（自动校验 SHA-256，存至 output/history/R1/）
.venv/Scripts/python.exe replays/get.py R1 11 1
```

也可以直接前往 [回放分卷 Release](https://github.com/hanhanyu666/RoboAim/releases/tag/s01-replays) 下载整卷，或查阅 [对阵表](01_轮式格斗/replays/matches.csv) 与 [回放说明](01_轮式格斗/replays/README.md)。

### 3. 让自己的模型参赛

准备好独立工作区与 Visual Studio Build Tools 2022（勾选「使用 C++ 的桌面开发」、MSVC x64 与 Windows SDK），即可用仓库内的 `clock.py`、`rounds.py` 和三轮提示词（[第一轮](01_轮式格斗/PLAYER_PROMPT.md) · [第二轮](01_轮式格斗/HALFTIME_PROMPT.md) · [第三轮](01_轮式格斗/FINAL_PROMPT.md)）复现完整的三轮造车与对抗流程。

完整主办流程、验车命令、交卷要求与详细赛规，见：
- [**01_轮式格斗/README.md**](01_轮式格斗/README.md) — 安装、试跑、三轮主持与多模型对战
- [**01_轮式格斗/START_HERE.md**](01_轮式格斗/START_HERE.md) — 造车、编译、自测与交卷清单
- [**01_轮式格斗/RULES.md**](01_轮式格斗/RULES.md) — 详细赛规、器材目录与车辆配置语法

## 目录结构

```text
RoboAim/
├── README.md                 # 系列主页
└── 01_轮式格斗/              # 第一届赛包根目录（以下说明均位于该目录内）
    ├── README.md             # 第一届完整使用与主持指南
    ├── RULES.md              # 详细赛规与车辆配置说明
    ├── START_HERE.md         # 造车、编译与交卷指南
    ├── *_PROMPT.md           # 三轮发给参赛 AI 的官方提示词
    ├── arena/                # MuJoCo 物理仿真、裁判、验车、供电与判损
    ├── viewer/               # 本地网页回放查看器（Three.js）
    ├── designs/              # 公开基准车与示例车的参数化设计源码
    ├── firmware/             # 公开基准车车载固件与控制适配层
    ├── sdk/                  # 供 AI 编写 bot.cpp / crew.cpp / vision.cpp 的头文件与样例
    ├── build/                # 两台公开基准车的预编译程序
    ├── robots/               # 裁判端内部基准配置定义
    ├── halftime/             # 历史回放指纹校验文件
    └── replays/              # 1,260 局对阵表与按局下载脚本
```

## 说明

- **系列更新**：RoboAim 按届次持续推进，当前公开第一届「轮式格斗」，后续届次将以独立同级目录陆续加入。
- **图纸与基准车边界**：2025 国赛基准车的原始 CAD、装配数据与精细碰撞几何未公开；历史回放使用简化外形展示，本地赛仅提供两台完整公开的基准车（星河战舰、再看就把你铲飞）。
- **回放几何**：回放文件中的碰撞盒为物理仿真用的简化几何，不属于实车图纸。
- **公开方式**：仓库内代码、文档与素材按现状公开，未新增额外许可条款。
