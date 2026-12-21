import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import random
from subprocess import CalledProcessError
import sys


ROOT = Path(__file__).resolve().parent
if (ROOT / ".deps").is_dir():
    sys.path.insert(0, str(ROOT / ".deps"))

# The referee already parallelizes matches by process. Avoid a BLAS worker
# pool and its private memory reservation in every match process.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from arena.replay import ReplayFrames, save
from arena.ruleset import REPLAY_FORMAT, ruleset_id


def play_args(args):
    from arena.bots import ProcessBot, Starter
    from arena.camera import camera_ids
    from arena.catalog import read_robot, validate_block
    from arena.crew import ProcessCrew, ReferenceCrew, StarterCrew
    from arena.firmware_guard import FirmwareGuard
    from arena import reference_2026

    starship_profiles = ("firmware-tuned", "firmware-no-extra-protection", "firmware-starship-reentry")
    crew_profiles = (*starship_profiles, "firmware-2025", "firmware-2025-tuned")
    reference_names = ("firmware", *crew_profiles)
    baseline_names = {"national-2025": "firmware-2025-tuned"}
    entrant_baselines = {
        "starship": ("designs/starship/robot.json", "build/starship.exe", "designs/starship/crew.exe"),
        "chanfei": ("designs/low-profile/robot.json", "build/low-profile-entry.exe", "build/low-profile-crew.exe"),
    }
    mapping = {"short": ROOT / "robots/short.json", "long": ROOT / "robots/long.json",
               "firmware": ROOT / "robots/firmware.json", "firmware-tuned": ROOT / "robots/firmware.json",
               "firmware-no-extra-protection": ROOT / "robots/firmware.json",
               "firmware-starship-reentry": ROOT / "robots/firmware.json",
               "firmware-2025": ROOT / "robots/firmware-2025.json",
               "firmware-2025-tuned": ROOT / "robots/firmware-2025.json"}
    robots, bots, crews = [], [], []
    entries = [(getattr(args, team), getattr(args, f"{team}_bot"), getattr(args, f"{team}_block"),
                getattr(args, f"{team}_crew"), getattr(args, f"{team}_vision", None))
               for team in ("blue", "yellow")]
    if getattr(args, "swap", False):
        entries.reverse()
    for config, executable, placement, crew_executable, vision_executable in entries:
        if config in ("再看就把你铲飞", "low-profile"):
            config = "chanfei"
        entrant = entrant_baselines.get(config)
        if entrant is not None:
            design, bot_file, crew_file = entrant
            config = str(ROOT / design)
            executable = executable or ROOT / bot_file
            crew_executable = crew_executable or ROOT / crew_file
        bundled_name = config if config in baseline_names else None
        config = baseline_names.get(config, config)
        robot = read_robot(mapping[config] if config in mapping else Path(config),
                           reference=config in reference_names,
                           require_hardware=entrant is not None or (
                               getattr(args, "require_hardware", False) and config not in mapping),
                           camera_catalog=getattr(args, "camera_catalog", "full"))
        if config == "firmware-starship-reentry":
            robot = replace(robot, name="星河战舰 · 登台试验版")
        elif config in starship_profiles:
            robot = replace(robot, name="星河战舰 · 算法基准")
        elif config == "firmware-2025-tuned":
            robot = replace(robot, name="2025 国赛 · 综合基准")
        if placement is not None:
            robot = replace(robot, block=validate_block(placement))
        reference = config in reference_names and executable is None
        native = config == "firmware" and reference
        if reference:
            executable = ROOT / "build" / f"{bundled_name or config}.exe"
            if bundled_name and (ROOT / "firmware").is_dir() and not executable.is_file():
                executable = ROOT / "build" / f"{config}.exe"
            if config in ("firmware-no-extra-protection", "firmware-starship-reentry"):
                robot = replace(robot, drive_pwm_limit=reference_2026.FULL_ATTACK_PWM / 1000)
        if executable is not None and not Path(executable).is_file():
            raise ValueError(f"bot executable does not exist: {executable}; run build first")
        vision = None
        if vision_executable is not None:
            from arena.vision import ProcessVision

            devices = camera_ids(robot)
            if not devices or executable is None:
                raise ValueError("a vision program requires a mounted camera and a controller executable")
            if not vision_executable.is_file():
                raise ValueError(f"vision executable does not exist: {vision_executable}; run build first")
            vision = ProcessVision(vision_executable, devices)
        robots.append(robot)
        bot = (ProcessBot(Path(executable), robot, vision=vision) if executable is not None else
               Starter(robot, "adc" if any(s["kind"] == "adc" for s in robot.sensors) else "lidar"))
        bots.append(FirmwareGuard(bot) if native and getattr(args, "firmware_assist", False) else bot)
        if crew_executable is not None:
            if not crew_executable.is_file():
                raise ValueError(f"crew executable does not exist: {crew_executable}; run build first")
            crews.append(ProcessCrew(crew_executable))
        elif reference and config in crew_profiles:
            starship = config in starship_profiles
            default_block = reference_2026.BLOCK_PLACEMENT if starship else None
            crews.append(ReferenceCrew(block=robot.block if placement is not None else default_block,
                                       stuck_after_ms=2700 if starship else 2200))
        else:
            crews.append(StarterCrew() if reference or executable is None else None)
    return tuple(robots), tuple(bots), tuple(crews)


def match_summary(result):
    fields = ("ruleset_id", "seed", "duration_ms", "scores", "winner", "league_points", "forfeits", "errors", "crew_errors")
    summary = {field: result[field] for field in fields}
    for field in ("vision_errors", "adjudication_attempts", "physics_retries", "battery", "game_number"):
        if field in result:
            summary[field] = result[field]
    if "events" in result:
        summary["bms_trips"] = dict.fromkeys(("blue", "yellow"), 0)
        for event in result["events"]:
            if event["kind"] == "bms_trip":
                summary["bms_trips"][event["team"]] += 1
    return summary


def report_match_progress(attempt, now, total, scores, faults):
    current_score = f"{scores['blue']}:{scores['yellow']}"
    stopped = ", ".join(f"{role} {'/'.join(teams)}" for role, teams in faults.items() if teams)
    status = f" | faults: {stopped}" if stopped else ""
    print(f"Match {attempt} | {now / 1000:g}/{total / 1000:g} s | blue {current_score} yellow{status}",
          file=sys.stderr, flush=True)


def run_match(args):
    from arena.match import play
    from arena import scenarios
    robots, bots, crews = play_args(args)
    setup = None
    if args.scenario:
        if ((args.blue, args.yellow) != ("short", "long") or args.swap
                or args.blue_bot or args.yellow_bot or args.blue_block or args.yellow_block
                or args.blue_crew or args.yellow_crew or args.blue_vision or args.yellow_vision):
            raise ValueError("public scripted scenarios use the default short/long line-up")
        setup = getattr(scenarios, args.scenario)
        bots = getattr(scenarios, args.scenario + "_bots")()
        crews = (None, None)
    rulings = read_rulings(args.rulings, args.seconds)
    layout = args.layout or ("A" if args.require_hardware else None)
    with ReplayFrames() as replay_frames:
        result = play(robots, bots, args.seed, crews=crews, duration=args.seconds, record=True, setup=setup,
                      rulings=rulings, golden=args.golden, layout=layout,
                      progress=report_match_progress if args.progress else None,
                      camera_catalog=getattr(args, "camera_catalog", "full"),
                      initial_used_ah=(args.blue_used_ah, args.yellow_used_ah), replay_frames=replay_frames)
        result["swapped"] = args.swap
        if getattr(args, "game_number", None) is not None:
            result["game_number"] = args.game_number
        save(args.out, result)
    summary = match_summary(result)
    print(json.dumps({**summary, "events": len(result["events"]), "replay": str(args.out.resolve())}, ensure_ascii=False))


def read_rulings(path, seconds):
    from arena.referee import RULINGS, TEAMS

    if path is None:
        return ()
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("referee rulings must be a JSON array")
    rulings = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"ms", "kind", "team"}:
            raise ValueError("each referee ruling needs ms, kind and team")
        stamp, kind, team = row["ms"], row["kind"], row["team"]
        if (type(stamp) is not int or not 0 <= stamp < round(seconds*1000)
                or not isinstance(kind, str) or kind not in RULINGS or team not in TEAMS):
            raise ValueError(f"invalid referee ruling: {row!r}")
        if kind in ("no_show", "false_start") and stamp != 0:
            raise ValueError(f"{kind} is a pre-match ruling and requires ms=0")
        rulings.append((stamp, kind, team))
    return tuple(rulings)


def play_tournament_match(task):
    from arena.match import play
    from arena.physics import mj
    from arena.power_supply import battery_snapshot

    args, seed, swapped, layout, used_ah, replay_path, game_number = task
    match_args = argparse.Namespace(**(vars(args) | {"swap": swapped}))
    robots, bots, crews = play_args(match_args)
    try:
        with (ReplayFrames() if replay_path is not None else nullcontext()) as replay_frames:
            result = play(robots, bots, seed, crews=crews, duration=args.seconds, record=replay_path is not None,
                          layout=layout, camera_catalog=getattr(args, "camera_catalog", "full"), initial_used_ah=used_ah,
                          replay_frames=replay_frames)
            result["swapped"] = swapped
            result["game_number"] = game_number
            row = match_summary(result) | {"swapped": swapped, "start_layout": layout, "start_poses": result["start_poses"]}
            if replay_path is not None:
                save(replay_path, result)
                row["replay"] = str(replay_path.resolve())
    except (ValueError, RuntimeError, OSError, mj.FatalError) as error:
        error.battery_start = {
            team: battery_snapshot(charge, robot.battery_pack)
            for team, charge, robot in zip(("blue", "yellow"), used_ah, robots)
        }
        raise
    return row


def tournament_schedule(blue, yellow, seeds):
    entries = sorted((blue, yellow))
    material = json.dumps([entries, seeds], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pair_seed = sha256(material).hexdigest()
    rng = random.Random(int(pair_seed, 16))
    # Build fixtures in canonical team order so reversing the entry list preserves the actual colors.
    reversed_entries = blue != entries[0]
    games = [(seed, swapped != reversed_entries, ("A", "B")[i % 2])
             for i, seed in enumerate(seeds) for swapped in (False, True)]
    for start in range(0, len(games), 4):
        batch = games[start:start + 4]
        rng.shuffle(batch)
        games[start:start + 4] = batch
    return games, pair_seed


def play_tournament_pair(task):
    from arena.physics import mj

    args, index, referee_version = task
    games, pair_seed = tournament_schedule(args.blue, args.yellow, args.seeds)
    per_pack = getattr(args, "battery_pack_matches", 4)
    replay_dir = getattr(args, "replays_dir", None)
    rows = []
    totals = {"first": 0, "second": 0}
    pending = 0
    used = (0., 0.)
    previous_end = None
    failed_game = None
    for game_number, (seed, swapped, layout) in enumerate(games, start=1):
        if (game_number - 1) % per_pack == 0:
            used = (0., 0.)
            previous_end = None
            failed_game = None
        replay_path = replay_dir / f"pair-{index:02d}-game-{game_number:02d}.json.gz" if replay_dir is not None else None
        start_charge = used[::-1] if swapped else used
        failure = None
        if failed_game is None:
            try:
                match = play_tournament_match((args, seed, swapped, layout, start_charge, replay_path, game_number))
            except (ValueError, RuntimeError, OSError, mj.FatalError) as error:
                failure = error
                failed_game = game_number

        if failed_game is not None:
            # When no valid match was returned, the next game on this battery has no trustworthy charge.
            from arena.match import PhysicsStateLost
            from arena.power_supply import battery_snapshot

            start = None if failure is None else getattr(failure, "battery_start", None)
            if failure is not None and start is None:
                if previous_end is None:
                    start = {team: battery_snapshot(charge) for team, charge in zip(("blue", "yellow"), start_charge)}
                else:
                    charge_in_color_order = previous_end[::-1] if swapped else previous_end
                    start = dict(zip(("blue", "yellow"), charge_in_color_order))
            match = {
                "ruleset_id": referee_version, "seed": seed, "game_number": game_number,
                "swapped": swapped, "start_layout": layout, "start_poses": None,
                "winner": "review_required", "league_points": None, "scores": None, "duration_ms": None,
                "forfeits": {}, "errors": {}, "crew_errors": {}, "battery": {"start": start, "end": None},
            }
            if failure is None:
                match.update(status="blocked_by_battery", blocked_by_game_number=failed_game)
            else:
                match["status"] = "technical_failure"
                details = {"type": type(failure).__name__, "message": str(failure)}
                if isinstance(failure, PhysicsStateLost):
                    details["at_ms"] = failure.at_ms
                match["technical_error"] = details

        if match["ruleset_id"] != referee_version:
            raise RuntimeError("The referee changed during the tournament")
        first_color, second_color = ("yellow", "blue") if swapped else ("blue", "yellow")
        points = match["league_points"]
        if points is None:
            pending += 1
            if failed_game is None:
                failed_game = game_number  # The review may replace the battery trace.
        else:
            end = match["battery"]["end"]
            if end is not None:
                previous_end = (end[first_color], end[second_color])
                used = tuple(charge["used_ah"] for charge in previous_end)
            totals["first"] += points[first_color]
            totals["second"] += points[second_color]
        rows.append(match)
        print(f"Pair {index} game {game_number} layout {layout} seed {seed} {'swapped' if swapped else 'original'}",
              match["scores"], match.get("status", match["winner"]), flush=True)
    return {"entries": [args.blue, args.yellow], "pair_seed": pair_seed,
            "points": totals, "pending_matches": pending, "matches": rows}


def tournament_pairs(args):
    if not getattr(args, "pairs_json", None):
        return [args]
    pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("--pairs-json requires a nonempty JSON array")
    files = {f"{team}_{kind}" for team in ("blue", "yellow") for kind in ("bot", "crew", "vision")}
    blocks = {"blue_block", "yellow_block"}
    options = files | blocks | {"blue", "yellow"}
    result = []
    for row in pairs:
        if (not isinstance(row, dict) or row.keys() - options
                or not all(isinstance(row.get(team), str) and row[team] for team in ("blue", "yellow"))
                or any(row.get(key) is not None and not isinstance(row[key], str) for key in files)
                or any(row.get(key) is not None and not isinstance(row[key], list) for key in blocks)):
            raise ValueError("each tournament pair needs blue and yellow entries and optional bot/crew/vision/block fields")
        configured = {key: (Path(value) if key in files and value is not None else value) for key, value in row.items()}
        result.append(argparse.Namespace(**(vars(args) | configured)))
    return result


def tournament(args):
    referee_version = ruleset_id(getattr(args, "camera_catalog", "full"))
    pairs = tournament_pairs(args)
    tasks = [(pair, i, referee_version) for i, pair in enumerate(pairs, start=1)]
    workers = min(args.jobs, len(tasks))
    if sys.platform == "win32":
        workers = min(workers, 61)
    with (ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()) as pool:
        results = list(pool.map(play_tournament_pair, tasks) if pool else map(play_tournament_pair, tasks))
    summary = results[0] if len(results) == 1 else {"pairs": results}
    save(args.out, {"ruleset_id": referee_version, "seeds": args.seeds,
                    "battery_pack_matches": getattr(args, "battery_pack_matches", 4),
                    **summary})


def serve(port, camera_catalog="full"):
    manifest = json.dumps({"format": REPLAY_FORMAT, "ruleset_id": ruleset_id(camera_catalog)}).encode("utf-8")

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=ROOT, **kwargs)

        def send_head(self):
            if self.path == "/viewer/ruleset.json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(manifest)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return BytesIO(manifest)
            return super().send_head()

        def do_GET(self):
            if self.path == "/":
                self.send_response(302)
                self.send_header("Location", "/viewer/")
                self.end_headers()
                return
            return super().do_GET()

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as httpd:
        print(f"http://127.0.0.1:{httpd.server_port}/viewer/", flush=True)
        httpd.serve_forever()


def choices(command, default_out):
    robot_help = "robot.json path or built-in robot name, such as starship, national-2025 or chanfei"
    command.add_argument("--blue", default="short", help=robot_help)
    command.add_argument("--yellow", default="long", help=robot_help)
    command.add_argument("--blue-bot", type=Path)
    command.add_argument("--yellow-bot", type=Path)
    command.add_argument("--blue-crew", type=Path, help="blue team's separate reset decision program")
    command.add_argument("--yellow-crew", type=Path, help="yellow team's separate reset decision program")
    command.add_argument("--blue-vision", type=Path, help="blue team's camera program")
    command.add_argument("--yellow-vision", type=Path, help="yellow team's camera program")
    command.add_argument("--blue-block", type=float, nargs=2, metavar=("INWARD", "LATERAL"))
    command.add_argument("--yellow-block", type=float, nargs=2, metavar=("INWARD", "LATERAL"))
    command.add_argument("--seconds", type=float, default=120)
    command.add_argument("--reference-mounts", action="store_true",
                         help=argparse.SUPPRESS)
    command.add_argument("--require-hardware", action="store_true",
                         help="enforce hardware inspection for submitted vehicle files")
    if (ROOT / "firmware").is_dir():
        firmware = command.add_mutually_exclusive_group()
        firmware.add_argument("--firmware-assist", action="store_true",
                              help="enable optional simulator driving assistance for the firmware reference bot")
        firmware.add_argument("--raw-firmware", dest="firmware_assist", action="store_false",
                              help="use the firmware's own wheel commands (default)")
    command.set_defaults(firmware_assist=False)
    command.add_argument("--out", type=Path, default=default_out)


def inspect_vehicle(configuration, *, camera_catalog="full"):
    from arena.catalog import read_robot
    from arena.inspection import report
    from arena.physics import World

    issues = {}
    try:
        robot = read_robot(configuration, require_hardware=True, issues=issues, camera_catalog=camera_catalog)
        if robot is not None:
            world = World((robot, read_robot(ROOT / "robots/short.json")), inspection_issues=issues)
            for layout in ("A", "B"):
                world.apply_start_layout("blue", layout, issues=issues)
    except (ValueError, RuntimeError, OSError) as error:
        report(issues, str(error))
    if issues:
        items = "\n".join(f"  {i}. {message}" for i, message in enumerate(issues.values(), start=1))
        count = len(issues)
        label = "issue" if count == 1 else "issues"
        raise ValueError(f"Inspection failed ({count} {label}):\n{items}")
    rail = robot.hardware.drive_feed.rail()
    low, high = world.inspected_bounds["blue"]
    return {"name": robot.name, "mass_kg": robot.mass,
            "footprint_mm": [round(float(m) * 1000, 1) for m in (high - low)[:2]],
            "wheel_mass_g": round(robot.design.wheel_mass_and_inertia()[0] * 1000, 3),
            "tread_thickness_mm": round(robot.design.tread_thickness * 1000, 6),
            "wheel_friction": robot.wheel_friction,
            "drive_v": round(rail.voltage, 3),
            "drive_limit_a": round(rail.current_limit, 2),
            "drive_power_limit_w": round(rail.max_power, 2),
            "cables": len(robot.hardware.cables)}


def main():
    parser = argparse.ArgumentParser(description="Wheel robot arena")
    commands = parser.add_subparsers(dest="command", required=True)
    match = commands.add_parser("match", help="run a match and record its replay")
    choices(match, ROOT / "output/latest.json.gz")
    match.add_argument("--seed", type=int, default=17)
    match.add_argument("--blue-used-ah", type=float, default=0., help="initial Ah used by the robot on the blue side")
    match.add_argument("--yellow-used-ah", type=float, default=0., help="initial Ah used by the robot on the yellow side")
    match.add_argument("--game-number", type=int, help="keep the original tournament game number in a regenerated replay")
    match.add_argument("--swap", action="store_true")
    match.add_argument("--layout", choices=("A", "B"), help="run the declared A or B starting positions")
    match.add_argument("--scenario", choices=("showcase", "stall"))
    match.add_argument("--rulings", type=Path, help="apply host referee rulings from a JSON file")
    match.add_argument("--golden", action="store_true", help="play a tie-break which ends at the first score")
    match.add_argument("--progress", action="store_true", help="report the simulation clock and program faults on stderr")
    batch = commands.add_parser("tournament", help="run seeded matches with swapped sides")
    choices(batch, ROOT / "output/tournament.json")
    batch.add_argument("--seeds", nargs="+", type=int, default=[17, 23])
    batch.add_argument("--jobs", type=int, default=1, help="maximum number of simultaneous opponent pairings")
    batch.add_argument("--battery-pack-matches", type=int, default=4, help="games per freshly charged battery")
    batch.add_argument("--pairs-json", type=Path, help="JSON array of opponent pairings for parallel scheduling")
    batch.add_argument("--replays-dir", type=Path, help="optional directory for individual replay files")
    has_firmware_source = (ROOT / "firmware").is_dir()
    compile_bot = commands.add_parser("build", help="compile a C++ submission")
    compile_bot.add_argument("source", type=Path, nargs="?" if has_firmware_source else None)
    compile_bot.add_argument("--out", type=Path)
    compile_bot.set_defaults(firmware_profile="native", with_yellow_edge=False)
    if has_firmware_source:
        from arena.build import FIRMWARE_PROFILES

        compile_bot.add_argument("--firmware-profile", choices=(*FIRMWARE_PROFILES, "2025", "2025-tuned"),
                                 help="select a real-car reference profile")
        compile_bot.add_argument("--with-yellow-edge", action="store_true",
                                 help="restore the front yellow edge sensors in the tuned profile")
    inspection = commands.add_parser("validate", help="check a contestant's mounted hardware and wiring")
    inspection.add_argument("configuration", type=Path)
    browser = commands.add_parser("serve", help="open the local replay viewer")
    browser.add_argument("--port", type=int, default=8769)
    for command in (match, batch, inspection, browser):
        command.add_argument("--camera-catalog", choices=("full", "simple"), default="full",
                             help="select the full or simplified camera catalog for this round")
    args = parser.parse_args()
    if hasattr(args, "seconds") and not .02 <= args.seconds <= 120:
        parser.error("--seconds must be between 0.02 and 120")
    if args.command == "match" and args.game_number is not None and args.game_number < 1:
        parser.error("--game-number must be a positive integer")
    if args.command == "tournament" and args.jobs < 1:
        parser.error("--jobs must be a positive integer")
    if args.command == "tournament" and args.battery_pack_matches < 1:
        parser.error("--battery-pack-matches must be a positive integer")
    try:
        if args.command == "match":
            run_match(args)
        elif args.command == "tournament":
            tournament(args)
        elif args.command == "build":
            if args.firmware_profile in ("2025", "2025-tuned"):
                from arena.legacy_build import build_2025
                if args.source is not None or args.with_yellow_edge:
                    raise ValueError("the 2025 profiles do not take a source or --with-yellow-edge")
                print(build_2025(args.out, tuned=args.firmware_profile == "2025-tuned"))
            else:
                from arena.build import build
                print(build(args.source, args.out, profile=args.firmware_profile,
                            with_yellow_edge=args.with_yellow_edge))
        elif args.command == "validate":
            print(json.dumps(inspect_vehicle(args.configuration, camera_catalog=args.camera_catalog), ensure_ascii=False))
        else:
            serve(args.port, args.camera_catalog)
    except CalledProcessError as error:
        parser.exit(1, f"compiler exited with code {error.returncode}\n")
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
