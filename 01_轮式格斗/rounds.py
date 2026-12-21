"""Collect one local round and run the existing referee's four-game fixtures."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import time

import clock

ROOT = Path(__file__).resolve().parent
BASELINES = ("starship", "chanfei")


def run(*args, cwd=ROOT):
    subprocess.run([sys.executable, ROOT / "run.py", *args], cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description="收卷并运行本轮比赛。每队交一个 submissions 下的目录。")
    parser.add_argument("phase", choices=clock.PHASES)
    parser.add_argument("teams", nargs="+", help="例：whale 或 whale fox")
    parser.add_argument("--jobs", type=int, default=1, help="并行对阵数")
    parser.add_argument("--seconds", type=float, default=120, help="每局秒数，短局仅用于测试")
    args = parser.parse_args()
    if not .02 <= args.seconds <= 120 or args.jobs < 1:
        parser.error("每局需 0.02 到 120 秒，并行数至少为 1。")
    if not clock.finished(clock.read_state(), args.phase, time()):
        parser.error(f"请等本轮计时结束，或先运行 python clock.py end {args.phase}")
    teams = {}
    for name in args.teams:
        if (not name or name in (".", "..") or any(c in name for c in "/\\:")
                or name.casefold() in {n.casefold() for n in [*teams, *BASELINES]}):
            parser.error(f"请用不重复的提交目录名，保留 starship、chanfei 给基准车。收到 {name}")
        src = ROOT / "submissions" / name
        files = ["robot.json", "bot.cpp", "bot.exe", "crew.cpp", "crew.exe"]
        if any((src / item).exists() for item in ("vision.cpp", "vision.exe")):
            files.extend(["vision.cpp", "vision.exe"])
        for item in files:
            path = src / item
            if not path.is_file() or not path.resolve().is_relative_to(src.resolve()) or not src.resolve().is_relative_to(ROOT / "submissions"):
                parser.error(f"请检查提交文件 {path}")
        run("validate", src / "robot.json")
        teams[name] = files

    # Keep every run, including interrupted runs. Never overwrite a previous submission.
    folder = Path("output") / args.phase
    serial = 1
    while (ROOT / folder / str(serial)).exists():
        serial += 1
    folder /= str(serial)
    destination = ROOT / folder
    destination.mkdir(parents=True)
    entries = {}
    for name, files in teams.items():
        src = ROOT / "submissions" / name
        dest = destination / "entries" / name
        dest.mkdir(parents=True)
        for item in [*files, "notes.md", *(f.name for f in src.glob("*.h*") if f.suffix in (".h", ".hpp"))]:
            if (src / item).is_file() and (src / item).resolve().is_relative_to(src.resolve()):
                shutil.copyfile(src / item, dest / item)
        # Keep the fixture identity stable across rounds, regardless of the archive path.
        entries[name] = {"": f"entries/{name}/robot.json"}
        for kind in ("bot", "crew", "vision"):
            if f"{kind}.exe" in files:
                entries[name]["_" + kind] = f"entries/{name}/{kind}.exe"
    entries.update({name: {"": name} for name in BASELINES})
    pairs = [(x, y) for x, y in combinations(entries, 2) if x in teams or y in teams]
    fixtures = [{color + key: value for color, team in zip(("blue", "yellow"), pair)
                 for key, value in entries[team].items()} for pair in pairs]
    def write(filename, data):
        (destination / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    write("pairs.json", fixtures)
    run("tournament", "--require-hardware", "--seeds", "17", "23", "--seconds", str(args.seconds),
        "--jobs", str(args.jobs), "--pairs-json", "pairs.json", "--out", "results.json",
        "--replays-dir", "replays", cwd=destination)
    results = json.loads((destination / "results.json").read_text(encoding="utf8"))
    scores = dict.fromkeys(teams, 0)
    pending = 0
    for pair, result in zip(pairs, results.get("pairs", [results]), strict=True):
        pending += result["pending_matches"]
        for team, side in zip(pair, ("first", "second")):
            if team in scores:
                scores[team] += result["points"][side]
    print(f"本轮结果 {folder}，有 {pending} 局待复核。")
    print("暂计积分" if pending or args.seconds != 120 else "本轮积分", scores)
    if pending:
        sys.exit("请检查 results.json 的 technical_error 或待裁定项，本轮暂不排名。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
