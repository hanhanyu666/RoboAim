"""查询开发赛计时，供主办方发令、暂停、继续与收卷。"""

import argparse
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sqlite3
import sys
from time import sleep, time


ROUNDS = {
    "upper": ("战车初成", 60 * 60),
    "middle": ("实战进化", 45 * 60),
    "lower": ("终场决胜", 45 * 60),
}
PHASES = tuple(ROUNDS)
WORKSPACE = Path(__file__).resolve().parent
STATE = WORKSPACE / ".clock.sqlite3"
KEY_ACTIONS = {"s": "start", "p": "pause", "r": "resume", "e": "end"}
MODEL_NAMES = {
    "DeepSeek-V4.1-Flash-A": "DeepSeek-V4.1-Flash",
    "DeepSeek-V4.1-Flash-B": "DeepSeek-V4.1-Flash",
    "Doubao": "豆包",
    "Gemini-4-Hydrogen": "Gemini 4 Hydrogen",
    "Gemini-4-Neon": "Gemini 4 Neon",
    "HY4": "混元 HY4",
    "HY4-Flash": "混元 HY4 Flash",
    "Kimi-K3.1-Pro": "Kimi K3.1 Pro",
}


@dataclass(frozen=True)
class RoundState:
    started_at: float
    ended_at: float | None
    paused_seconds: float
    paused_at: float | None


def has_table(db, name):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone() is not None


def read_rounds(db):
    if not has_table(db, "rounds"):
        return {}
    if has_table(db, "round_pauses"):
        rows = db.execute(
            "SELECT r.phase, r.started_at, r.ended_at, COALESCE(SUM(p.ended_at - p.paused_at), 0), "
            "MAX(CASE WHEN p.ended_at IS NULL THEN p.paused_at END) "
            "FROM rounds r LEFT JOIN round_pauses p ON p.phase = r.phase "
            "GROUP BY r.phase, r.started_at, r.ended_at"
        )
    else:
        rows = db.execute("SELECT phase, started_at, ended_at, 0, NULL FROM rounds")
    return {phase: RoundState(*values) for phase, *values in rows}


def read_state():
    if not STATE.exists():
        return {}
    with closing(sqlite3.connect(STATE.as_uri() + "?mode=ro", uri=True)) as db, db:
        db.execute("BEGIN")
        return read_rounds(db)


def elapsed(rounds, phase, now):
    state = rounds[phase]
    active_until = state.ended_at if state.ended_at is not None else now
    if state.paused_at is not None:
        active_until = min(active_until, state.paused_at)
    return min(ROUNDS[phase][1], max(0, int(active_until - state.started_at - state.paused_seconds)))


def finished(rounds, phase, now):
    return phase in rounds and (
        rounds[phase].ended_at is not None or elapsed(rounds, phase, now) == ROUNDS[phase][1]
    )


def deadline(rounds, phase):
    state = rounds[phase]
    if state.paused_at is not None:
        return None
    natural = state.started_at + ROUNDS[phase][1] + state.paused_seconds
    return min(natural, state.ended_at) if state.ended_at is not None else natural


def format_time(seconds):
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:02d}:{seconds:02d}"


def phase_status(rounds, phase, now):
    limit = ROUNDS[phase][1]
    if phase not in rounds:
        return "待发令", 0, limit
    used = elapsed(rounds, phase, now)
    if finished(rounds, phase, now):
        return "已结束", used, 0
    status = "已暂停" if rounds[phase].paused_at is not None else "计时中"
    return status, used, limit - used


def seat_identity(workspace):
    parent = workspace.parent.name
    if not parent.startswith("AI_CombatCar_"):
        return "未分配", "未指定"
    seat = parent.removeprefix("AI_CombatCar_")
    return seat, MODEL_NAMES.get(seat, seat)


def time_warning(phase, status, remaining):
    if status == "待发令":
        return ""
    label = ROUNDS[phase][0]
    if status == "已结束":
        return f"{label}阶段时间已结束，请立刻停止作答"
    if remaining < 60:
        return f"{label}阶段时间即将结束，请立刻开始收尾"
    if remaining < 180:
        return "请注意时间"
    return ""


def show_status(rounds, now, phase=None):
    if phase is not None:
        status, used, remaining = phase_status(rounds, phase, now)
        print(f"当前阶段：{ROUNDS[phase][0]}（{status}）\n"
              f"已用时间：{format_time(used)}\n剩余时间：{format_time(remaining)}")
        cutoff = deadline(rounds, phase) if phase in rounds else None
        if cutoff is not None:
            local = datetime.fromtimestamp(cutoff).astimezone().isoformat(timespec="milliseconds")
            print(f"截止时刻：{local}")
        if warning := time_warning(phase, status, remaining):
            print(warning)
        return

    phase = next((item for item in reversed(PHASES) if item in rounds), None)
    warning = ""
    if phase is None:
        label, limit = ROUNDS[PHASES[0]]
        status = f"等待{label}发令", "00:00", format_time(limit)
    else:
        label, limit = ROUNDS[phase]
        phase_state, used, phase_remaining = phase_status(rounds, phase, now)
        warning = time_warning(phase, phase_state, phase_remaining)
        if phase_state != "已结束":
            if phase_state == "已暂停":
                label += "（已暂停）"
            status = label, format_time(used), format_time(phase_remaining)
        elif phase == PHASES[-1]:
            total = sum(elapsed(rounds, item, now) for item in PHASES if item in rounds)
            status = "比赛结束", f"{format_time(total)}（各轮合计）", "00:00"
        else:
            next_label, next_limit = ROUNDS[PHASES[PHASES.index(phase) + 1]]
            status = (
                f"等待{next_label}发令",
                f"{format_time(used)}（{label}）",
                f"{format_time(next_limit)}（{next_label}）",
            )

    stage, used, remaining = status
    print(f"当前阶段：{stage}\n已用时间：{used}\n剩余时间：{remaining}")
    if warning:
        print(warning)


def change_round(action, phase):
    label, _ = ROUNDS[phase]
    with closing(sqlite3.connect(STATE)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS rounds ("
            "phase TEXT PRIMARY KEY, started_at REAL NOT NULL, ended_at REAL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS round_pauses ("
            "id INTEGER PRIMARY KEY, phase TEXT NOT NULL REFERENCES rounds(phase), "
            "paused_at REAL NOT NULL, ended_at REAL)"
        )
        db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS one_open_round_pause "
            "ON round_pauses(phase) WHERE ended_at IS NULL"
        )
        rounds = read_rounds(db)
        now = time()
        if action == "start":
            if phase in rounds:
                raise ValueError(f"{label}已发令，不能重复开始。")
            index = PHASES.index(phase)
            if any(later in rounds for later in PHASES[index + 1:]):
                raise ValueError(f"后续轮次已发令，不能开始{label}。")
            if index and not finished(rounds, PHASES[index - 1], now):
                previous_label = ROUNDS[PHASES[index - 1]][0]
                raise ValueError(f"{previous_label}结束后才可发令开始{label}。")
            db.execute("INSERT INTO rounds VALUES (?, ?, NULL)", (phase, now))
            return

        if phase not in rounds:
            raise ValueError(f"{label}尚未发令。")
        if finished(rounds, phase, now):
            if action == "end":
                return
            raise ValueError(f"{label}已经结束。")
        paused = rounds[phase].paused_at is not None
        if action == "pause":
            if paused:
                raise ValueError(f"{label}已经暂停。")
            db.execute("INSERT INTO round_pauses (phase, paused_at) VALUES (?, ?)", (phase, now))
            return
        if action == "resume" and not paused:
            raise ValueError(f"{label}正在计时。")
        if paused:
            db.execute("UPDATE round_pauses SET ended_at = ? WHERE phase = ? AND ended_at IS NULL", (now, phase))
        if action == "end":
            db.execute("UPDATE rounds SET ended_at = ? WHERE phase = ?", (now, phase))


def countdown_line(phase):
    status, used, remaining = phase_status(read_state(), phase, time())
    line = f"{status}  已用 {format_time(used)}  剩余 {format_time(remaining)}"
    if warning := time_warning(phase, status, remaining):
        line += f"  {warning}"
    return line


def menu_key(phase):
    if sys.platform != "win32" or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return input(f"{countdown_line(phase)}  > ").strip().lower()

    import msvcrt

    last_second = None
    last_line = ""
    while True:
        second = int(time())
        if second != last_second:
            line = countdown_line(phase)
            padding = " " * (2 * max(0, len(last_line) - len(line)))
            print(f"\r{line}{padding}", end="", flush=True)
            last_second = second
            last_line = line
        if msvcrt.kbhit():
            key = msvcrt.getwch().lower()
            if key in ("\x00", "\xe0"):
                msvcrt.getwch()
            elif key in KEY_ACTIONS or key in ("q", "\x03"):
                print()
                return "q" if key == "\x03" else key
        sleep(.05)


def confirm_end(phase):
    return input(f"确定结束{ROUNDS[phase][0]}并收卷？输入 Y 确认，回车返回。 ").strip().lower() == "y"


def manage(phase, open_action):
    try:
        rounds = read_state()
        if open_action == "start" and phase not in rounds:
            try:
                change_round("start", phase)
            except ValueError as error:
                print(error)
        elif open_action == "end" and phase in rounds and not finished(rounds, phase, time()):
            if confirm_end(phase):
                change_round("end", phase)
                show_status(read_state(), time(), phase)
        print(f"{ROUNDS[phase][0]}  S 发令  P 暂停  R 继续  E 收卷  Q 关闭")
        while (key := menu_key(phase)) != "q":
            action = KEY_ACTIONS.get(key)
            if action is None or (action == "end" and not confirm_end(phase)):
                continue
            try:
                change_round(action, phase)
            except ValueError as error:
                print(error)
    except (EOFError, KeyboardInterrupt):
        print()


def main():
    parser = argparse.ArgumentParser(description="查询当前阶段、已用时间和剩余时间")
    commands = parser.add_subparsers(dest="action")
    for action, help_text in (("start", "主办方发令，启动指定阶段"),
                              ("pause", "暂停指定阶段"),
                              ("resume", "继续指定阶段"),
                              ("end", "主办方提前收卷，结束指定阶段")):
        commands.add_parser(action, help=help_text).add_argument("phase", choices=ROUNDS)
    status = commands.add_parser("status", help="查看某轮的计时和截止时刻")
    status.add_argument("phase", choices=ROUNDS)
    menu = commands.add_parser("manage", help="打开主办方交互计时菜单")
    menu.add_argument("phase", choices=ROUNDS)
    shortcuts = menu.add_mutually_exclusive_group()
    shortcuts.add_argument("--start", dest="open_action", action="store_const", const="start")
    shortcuts.add_argument("--end", dest="open_action", action="store_const", const="end")
    args = parser.parse_args()

    seat, model = seat_identity(WORKSPACE)
    print(f"选手席位：{seat}\n参赛模型：{model}")
    try:
        if args.action == "manage":
            manage(args.phase, args.open_action)
            return
        if args.action in KEY_ACTIONS.values():
            change_round(args.action, args.phase)
        show_status(read_state(), time(), args.phase if args.action == "status" else None)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
