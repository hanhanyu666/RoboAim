# 在本地看比赛

[按对阵查找](matches.csv)　·　[正式回放分卷](https://github.com/hanhanyu666/RoboAim/releases/tag/s01-replays)

每个 ZIP 都可以单独下载。脚本将单局保存到 `output/history/轮次/`。播放器可以直接打开单局 `.json.gz` 文件。

## 按局号下载

在 `01_轮式格斗/` 目录（赛包根目录，有 `run.py` 的一层）用 Python 3.12 运行。以下三条命令分别查询队名，取回终场第 1 对的第 2 局，以及从已下载的 ZIP 中提取指定对局。

```powershell
python replays/get.py --find Kimi
python replays/get.py R3 1 2
python replays/get.py R1 11 1 --local RoboAim-R1-02.zip
```

`R1`、`R2`、`R3` 是三轮正赛，`guest-1` 和 `guest-2` 是两组白鲸加赛。对阵表中的 `pair-11-game-01.json.gz` 对应第 11 对的第 1 局。不同轮次可能有同名文件，按轮次区分。想保留悬念时，用 `--find` 只列出对阵，不显示比分。

脚本下载该局所在的一个分卷，检查分卷和单局的 SHA-256，只提取选中的局。若本地有同名文件，校验一致时跳过，内容不同时停止。用 `--root` 另选目录。

## 取回整卷

```powershell
python replays/get.py --pack RoboAim-R1-01.zip
```

[replays.json](replays.json) 对应全部 1,260 局比赛。不同赛段可能共用字节完全相同的回放，比赛索引按原始赛程保留每一局。
