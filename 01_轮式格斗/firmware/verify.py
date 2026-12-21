"""Check original firmware steering through the public desktop bot protocol."""

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arena.protocol import encode_step


def run(executable, team, sector, *, prepared_start=False):
    lidar = [2300] * 500
    for i in range(sector - 15, sector + 16):
        lidar[i % 500] = 550
    rows = {
        "lidar/body": lidar,
        "imu/body": [0] * 6,
        "tag/body": [],
        "laser/fore_aft": [2300, 2300],
        "laser/sides": [2300, 2300],
        "edge/body": [1, 1],
        "edge_yellow/shovel": [1, 1],
    }
    ticks = range(0, 6500, 20)
    init = f"INIT {team} rear fixed 0"
    if team == "yellow":
        init += f" short torque high .70 .65 {len(rows)} " + " ".join(rows)
    messages = [init]
    for tick in ticks:
        messages.append(f"STEP {tick} {len(rows)}")
        for name, values in rows.items():
            stamp = tick // 100 * 100 if name.startswith("lidar") else tick
            messages.append(f"{name} {stamp} {len(values)} " + " ".join(map(str, values)))
    proc = subprocess.run(
        [str(executable)], input="\n".join(messages) + "\n", encoding="ascii",
        capture_output=True, timeout=20, check=True,
    )
    ready, *actions = proc.stdout.splitlines()
    assert ready == "READY" and len(actions) == len(ticks), "incomplete bot exchange"
    drives = [tuple(map(float, action.split()[1:3])) for action in actions]
    first_ms, first_drive = next((tick, drive) for tick, drive in zip(ticks, drives) if any(drive))
    on_time = first_ms == 0 if prepared_start else 1400 < first_ms < 2100
    assert on_time and first_drive[0] == first_drive[1] < 0, (
        f"{team} firmware did not start in reverse: {first_ms} {first_drive}"
    )
    (left, right), _ = Counter(drives[200:]).most_common(1)[0]
    return first_ms, left, right


def trace_replay(executable, path, team, output):
    content = path.read_bytes()
    if content.startswith(b"\x1f\x8b"):
        content = gzip.decompress(content)
    record = json.loads(content)
    robot = record["robots"][team]
    chunks = []
    chunk_starts = []
    recorded_actions = []
    resets = {event["ms"] for event in record["events"]
              if event["kind"] == "reset" and event["actor"] == team}
    for frame in record["frames"]:
        if "observations" not in frame:
            continue
        tick = frame["ms"]
        boot_ms = frame.get("driver_boot_ms", {}).get(team)
        if not chunks or tick - 20 in resets:
            sensors = [part["id"] for part in robot["sensors"]]
            init_ms = tick if boot_ms is None else 0
            fields = (team, robot["assist"], robot["shovel"], init_ms, robot["chassis"],
                      robot["motor"], robot["battery"], *robot["block"], len(sensors), *sensors)
            chunks.append(["INIT " + " ".join(map(str, fields))])
            chunk_starts.append(tick)
        chunks[-1].append(encode_step(tick - (boot_ms or 0), frame["observations"][team]).rstrip("\n"))
        action = frame.get("firmware_actions", {}).get(team, frame["actions"][team])
        recorded_actions.append((action["left"], action["right"], action["lift"]))
    if not chunks:
        raise ValueError("replay has no recorded observations")
    env = {**os.environ, "ARENA_FIRMWARE_TRACE": "1"}
    trace = []
    replayed_actions = []
    stage_calls, danger_calls = 0, 0
    for messages, first_tick in zip(chunks, chunk_starts, strict=True):
        proc = subprocess.run([str(executable)], input="\n".join(messages) + "\n", encoding="ascii",
                              capture_output=True, timeout=30, check=True, env=env)
        entries = [json.loads(line) for line in proc.stderr.splitlines()]
        ready, *actions = proc.stdout.splitlines()
        if ready != "READY" or len(actions) != len(entries):
            raise RuntimeError("incomplete trace from firmware")
        for line in actions:
            _, left, right, lift, *_ = line.split()
            replayed_actions.append((float(left), float(right), float(lift)))
        if entries:
            stage_calls += entries[-1].get("stage_evaluations", 0)
            danger_calls += entries[-1].get("danger_evaluations", 0)
            match_offset = first_tick - entries[0]["ms"]
            for row in entries:
                row["match_ms"] = match_offset + row["ms"]
        trace.extend(entries)
    if output:
        output.write_text("".join(json.dumps(row) + "\n" for row in trace), encoding="utf-8")
    evaluated = [row for row in trace if row["stage_features_valid"]]
    print(f"{team}: {len(trace)} decisions, {len(evaluated)} frames with StageModel features evaluated")
    print(f"original model calls: StageModel={stage_calls}, DangerModel={danger_calls}")
    print("actions differing from recording:",
          sum(before != after for before, after in zip(recorded_actions, replayed_actions, strict=True)))
    print("firmware states:", dict(sorted(Counter(row["state"] for row in trace).items())))
    print("stage labels:", dict(sorted(Counter(row["stage_model_label"] for row in evaluated).items())))
    print("danger labels:", dict(sorted(Counter(row["danger_model_label"] for row in trace).items())))
    print("first StageModel frame:", evaluated[0] if evaluated else "none")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[1] / "build/firmware.exe")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--team", choices=("blue", "yellow"), default="blue")
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.replay:
        trace_replay(args.exe.resolve(), args.replay, args.team, args.trace)
        return
    manifest = args.exe.with_suffix(".source.json")
    prepared_start = manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")).get("prepared_start", False)
    for team in ("blue", "yellow"):
        for target, sector in (("centre", 0), ("left", 27), ("right", 473),
                               ("wide left", 40), ("wide right", 460)):
            ms, left, right = run(args.exe.resolve(), team, sector, prepared_start=prepared_start)
            if target == "centre":
                assert left == right and left > .4, (team, target, left, right)
            elif sector < 250:
                assert right > left > 0, (team, target, left, right)
            else:
                assert left > right > 0, (team, target, left, right)
            print(f"{team:6} {target:10} reverse_at={ms}ms tracking_pwm=({left:.3f}, {right:.3f})")


if __name__ == "__main__":
    main()
