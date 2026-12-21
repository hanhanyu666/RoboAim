# RoboAim

第一届 AI 机器人大赛「轮式格斗」的公开资料与本地赛包。12 支 AI 队伍从零设计、制作并编程轮式机器人，在 MuJoCo 擂台上对战。

- **[第一届 · 轮式格斗 赛包与说明](01_轮式格斗/README.md)**：环境安装、试跑、三轮赛制、造车与交卷、规则
- [看完整比赛](https://www.bilibili.com/video/BV1remmz3Ex2/) · [1,260 局对阵表](01_轮式格斗/replays/matches.csv) · [下载全部回放分卷](https://github.com/hanhanyu666/RoboAim/releases/tag/s01-replays)

## 目录说明

比赛代码、样车、播放器、回放检索与全部文档都在 [`01_轮式格斗/`](01_轮式格斗/) 目录内。`run.py`、`requirements.txt`、`replays/`、`viewer/` 等的相对路径以该目录为根：**请先进入 `01_轮式格斗/`，再执行 README 中的命令**（例如 `python replays/get.py R1 11 1` 或 `python run.py match --seed 17`）。

```powershell
cd 01_轮式格斗
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe run.py match --seed 17
.venv/Scripts/python.exe run.py serve --port 8769
```

完整步骤、三轮比赛流程与回放下载方式见 [01_轮式格斗/README.md](01_轮式格斗/README.md)。

2025 国赛基准车的 CAD、装配数据和精细碰撞几何未公开；历史回放使用简化外形，本地赛仅使用两台完整公开的基准。
