from contextlib import ExitStack
from dataclasses import asdict, replace
import math
import os
import random

os.environ.setdefault("MUJOCO_GL", "disable")
import mujoco as mj
import numpy as np

from .catalog import validate_block
from .crew import CREW_INTERVAL_MS
from .impact_audio import ImpactAudio
from .physics import Action, DT, PhysicsStateLost, START_DEPTH, START_WIDTH, START_ZONES, TEAMS, World
from .power_supply import battery_snapshot
from .protocol import CrewAction, CrewAttitude, CrewDriveCommand, CrewPosition, MatchStatus, Occupant, VehicleState
from .referee import OCCUPATION_PERIOD_MS, RESET_COST, TICK_MS, Referee
from .ruleset import REPLAY_FORMAT, ruleset_id
from .sensors import Sensors, rotation_angles
from .vision import VisionLink


CONTROL_INTERVAL_MS = 10
REPLAY_INTERVAL_MS = 20
PROGRESS_INTERVAL_MS = 10_000


def rounded(values):
    return [round(float(x), 6) for x in values]


def crew_pose(world, team):
    if team in world.off_field:
        return None, None
    body = world.body[team]
    position = CrewPosition(*rounded(world.data.xpos[body]))
    rotation = world.data.xmat[body].reshape(3, 3)
    attitude = CrewAttitude(*(round(math.degrees(angle), 2) for angle in rotation_angles(rotation)))
    return position, attitude


def match_status(world, referee, team, opponent, remaining_ms, commands=None):
    owner = Occupant.NONE
    if referee.occupant == team:
        owner = Occupant.OWN
    elif referee.occupant == opponent:
        owner = Occupant.OPPONENT
    own_position, own_attitude = crew_pose(world, team)
    opponent_position, opponent_attitude = crew_pose(world, opponent)
    commands = commands or {}

    def last_command(side):
        if side in world.off_field or not world.controller_online(side):
            return None
        return commands.get(side)

    return MatchStatus(
        remaining_ms=remaining_ms,
        own_score=referee.scores[team],
        opponent_score=referee.scores[opponent],
        own_on_stage=world.on_stage[team],
        opponent_on_stage=world.on_stage[opponent],
        occupant=owner,
        occupation_ms=referee.occupation_ms(),
        occupation_period_ms=OCCUPATION_PERIOD_MS,
        reset_cost=RESET_COST,
        own_reset_pending=team in referee.pending_resets,
        neutral_block_remaining="neutral" in world.alive,
        own_block_remaining=team in world.alive,
        opponent_block_remaining=opponent in world.alive,
        own_vehicle_state=referee.vehicle_state(team),
        reset_remaining_ms=referee.reset_remaining_ms(team),
        own_attitude=own_attitude,
        own_position=own_position,
        opponent_position=opponent_position,
        opponent_attitude=opponent_attitude,
        own_command=last_command(team),
        opponent_command=last_command(opponent),
    )


def ground_contacts(world):
    surfaces = {world.floor_geom: "floor", world.stage_geom: "stage"}
    loads = {}
    wrench = np.empty(6)
    for index, contact in enumerate(world.data.contact):
        a, b = map(int, contact.geom)
        if a not in surfaces:
            a, b = b, a
        if a not in surfaces or contact.efc_address < 0 or b in world.damage.by_debris:
            continue
        team = world.geom_entity[b]
        if team not in TEAMS or team in world.off_field:
            continue
        mj.mj_contactForce(world.model, world.data, index, wrench)
        normal = float(wrench[0])
        if normal > .015:
            name = world.model.geom(b).name
            parts = loads.setdefault(team, {}).setdefault(surfaces[a], {})
            parts[name] = parts.get(name, 0.) + normal
    return {team: {surface: [(part, round(normal, 2)) for part, normal in parts.items()]
                   for surface, parts in locations.items()}
            for team, locations in loads.items()}


def frame(world, referee):
    state = {}
    for team in TEAMS:
        body = world.body[team]
        p = world.powers[team]
        state[team] = {
            "pos": rounded(world.data.xpos[body]), "quat": rounded(world.data.xquat[body]),
            "lift": round(world.lift_angle(team), 5), "stage": world.on_stage[team],
            "wheels": world.support[team], "rpm": rounded(np.array(world.rpm(team)) * (60 / (2*np.pi))),
            "wheel_angles": rounded(math.remainder(world.data.joint(n).qpos[0], math.tau)
                                    for n in world.wheels[team]),
            "power": rounded((p.voltage, p.current, p.heat, p.factor)),
            "vehicle_state": int(referee.vehicle_state(team)),
            "reset_remaining_ms": referee.reset_remaining_ms(team),
        }
        if p.bms_until_tick and (remaining := p.bms_until_tick - world.tick + 1) > 0:
            state[team]["bms_remaining_ms"] = remaining * TICK_MS
        if pieces := world.damage.dropped[team]:
            state[team]["debris"] = {name: {"pos": rounded(world.data.xpos[part.body]),
                                            "quat": rounded(world.data.xquat[part.body])}
                                     for name, part in pieces.items()}
        if wires := world.damage.broken[team]:
            state[team]["broken_wires"] = wires.copy()
        if routes := world.wire_tethers.routes[team]:
            state[team]["released_wire_paths"] = {i: [rounded(point) for point in route.points]
                                                  for i, route in routes.items()}
        if fractured := world.damage.fractured[team]:
            state[team]["failed_components"] = sorted(fractured)
    blocks = {n: [rounded(world.data.xpos[b]), rounded(world.data.xquat[b])]
              for n, b in world.block_body.items() if n in world.alive}
    snapshot = {"cars": state, "blocks": blocks, "scores": [referee.scores[t] for t in TEAMS],
                "occupation": [referee.occupant, referee.occupation_ms() / 1000],
                "both_down_restart_ms": referee.both_down_remaining_ms()}
    if contacts := ground_contacts(world):
        snapshot["ground_contacts"] = contacts
    if world.impact_audio is not None and (contacts := world.impact_audio.take_vehicle_contacts()):
        snapshot["vehicle_contacts"] = contacts
    return snapshot


def attempt_summary(result):
    summary = {key: result[key] for key in ("scores", "duration_ms", "errors", "forfeits")}
    summary["program_events"] = [event for event in result["events"] if event["kind"] in
                                 ("bot_error", "bot_recovered", "crew_error", "vision_error")]
    return summary


def play(robots, bots, seed, *, crews=(None, None), duration=120, record=True, setup=None,
         rulings=(), golden=False, layout=None, progress=None, camera_catalog="full", initial_used_ah=(0., 0.),
         replay_frames=None):
    if camera_catalog == "simple" and any(sensor.get("model") == "maixcam-lite"
                                          for robot in robots for sensor in robot.sensors):
        raise ValueError("the simple camera catalog does not include maixcam-lite")
    if layout is None and any(robot.start_layouts for robot in robots):
        layout = "A"
    if layout not in (None, "A", "B"):
        raise ValueError("layout must be A or B")
    rulings = tuple(rulings)
    physics_retries = []

    def attempt(number, fixed_blocks=None, fixed_poses=None):
        def report(now, total, scores, faults):
            progress(number, now, total, scores, faults)

        def simulate():
            return play_once(robots, bots, seed, crews, duration, record, setup, rulings, golden,
                             layout, fixed_blocks, fixed_poses, report if progress is not None else None,
                             camera_catalog=camera_catalog, initial_used_ah=initial_used_ah,
                             replay_frames=replay_frames, stabilize_physics=bool(physics_retries))

        try:
            result = simulate()
        except PhysicsStateLost as error:
            if physics_retries:
                raise
            # The implicitfast integrator can amplify the spin of asymmetric debris.
            # Repeat with the full velocity derivatives and a fresh match state.
            physics_retries.append({"attempt": number, "at_ms": error.at_ms, "integrator": "implicit"})
            fixed_blocks = getattr(error, "blocks", fixed_blocks)
            fixed_poses = getattr(error, "poses", fixed_poses)
            if replay_frames is not None:
                replay_frames.clear()
            result = simulate()
        if physics_retries:
            result["physics_retries"] = physics_retries.copy()
        return result

    first = attempt(1)
    if not first["errors"]:
        return first

    # Repeat the whole match with fresh processes and simulation, not a free on-field reboot.
    fixed_blocks = {team: first["robots"][team]["block"] for team in TEAMS}
    fixed_poses = first["start_poses"]
    history = [attempt_summary(first)]
    del first  # The two full-resolution timelines can be large.
    if replay_frames is not None:
        replay_frames.clear()
    replay = attempt(2, fixed_blocks, fixed_poses)
    history.append(attempt_summary(replay))
    replay["adjudication_attempts"] = history
    new_faults = set(replay["errors"]) - set(history[0]["errors"])
    if new_faults:
        # A different team failed only in the verification run. Its fault is unconfirmed.
        forfeits = {team: [reason for reason in reasons
                           if team not in new_faults or reason != "unrecovered_bot_error"]
                    for team, reasons in replay["forfeits"].items()}
        replay["forfeits"] = {team: reasons for team, reasons in forfeits.items() if reasons}
        if new_faults - replay["forfeits"].keys():
            replay["winner"] = "review_required"
            replay["league_points"] = None
    return replay


def play_once(robots, bots, seed, crews, duration, record, setup, rulings, golden, layout,
              fixed_blocks, fixed_poses, progress, *, camera_catalog="full", initial_used_ah=(0., 0.),
              replay_frames=None, stabilize_physics=False):
    with ExitStack() as processes:
        for program in (*bots, *crews):
            if program is not None:
                processes.callback(program.close)
        placed = list(robots)
        for i, (team, crew) in enumerate(zip(TEAMS, crews)):
            if crew is None:
                continue
            crew.start_match(team)
            block = robots[i].block
            if getattr(crew, "protocol_version", 1) >= 2 and hasattr(crew, "placement"):
                block = validate_block(crew.placement(block))
            if fixed_blocks is not None:
                block = fixed_blocks[team]
            placed[i] = replace(robots[i], block=block)
            if hasattr(bots[i], "set_block"):
                bots[i].set_block(block)
        return run_play(tuple(placed), bots, seed, crews, duration, record, setup, rulings, golden,
                        layout=layout, fixed_poses=fixed_poses, progress=progress, camera_catalog=camera_catalog,
                        initial_used_ah=initial_used_ah, replay_frames=replay_frames,
                        stabilize_physics=stabilize_physics)


def run_play(robots, bots, seed, crews, duration, record, setup, rulings, golden, *, layout,
             fixed_poses=None, progress=None, camera_catalog="full", initial_used_ah=(0., 0.), replay_frames=None,
             stabilize_physics=False):
    referee_version = ruleset_id(camera_catalog)
    world = World(robots, jitter=random.Random(seed).uniform(-.048, .048), initial_used_ah=initial_used_ah)
    if stabilize_physics:
        world.model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICIT
    referee = Referee(world)
    for team, crew in zip(TEAMS, crews):
        if layout is not None:
            world.apply_start_layout(team, layout)
        elif getattr(crew, "protocol_version", 1) >= 3:
            suggested = world.start_poses[team]
            choice = crew.place_start(suggested)
            if fixed_poses is None and choice is not None and not world.select_start_pose(team, choice):
                referee.event("invalid_start_pose", team)
        if fixed_poses is not None and world.start_poses[team] != fixed_poses[team]:
            if not world.select_start_pose(team, fixed_poses[team]):
                raise RuntimeError(f"could not restore {team} start pose for match verification")
    if setup is not None:
        setup(world)
    manual_teams = {team for team, crew in zip(TEAMS, crews) if getattr(crew, "protocol_version", 1) >= 2}
    referee.waiting_start.update(manual_teams)
    if record:
        world.impact_audio = ImpactAudio(world)
    sensors = {team: Sensors(world, team, trace_adc=record, trace_down=record) for team in TEAMS}
    vision = {team: VisionLink(bot.vision, CONTROL_INTERVAL_MS) for team, bot in zip(TEAMS, bots)
              if getattr(bot, "vision", None) is not None}
    last_commands = {}
    running_drivers = set()
    driver_boot_ms = dict.fromkeys(TEAMS, 0)
    timeline = replay_frames if record and replay_frames is not None else []
    pending_frame = None
    failed = {}
    vision_errors = {}
    crew_errors = {}

    def crew_failed(team, error, *, before_start=False):
        crew_errors[team] = error
        referee.event("crew_error", team, reason=error)
        manual_teams.discard(team)
        referee.clear_reset_request(team)
        if before_start or team in referee.waiting_start:
            referee.waiting_start.discard(team)
            referee.event("launch", team, reason="crew_unavailable")
            return True
        return False

    for team, crew in zip(TEAMS, crews):
        if error := getattr(crew, "error", None):
            crew_failed(team, error, before_start=True)
    count = round(duration / DT)
    duration_ms = count * TICK_MS
    planned_duration_ms = duration_ms
    at_ms = {}
    for stamp, ruling, team in rulings:
        at_ms.setdefault(stamp, []).append((ruling, team))

    def record_frame(sample):
        nonlocal pending_frame
        # Terminal state can supersede a damage frame at the same millisecond.
        if pending_frame is not None and pending_frame["ms"] != sample["ms"]:
            timeline.append(pending_frame)
        pending_frame = sample

    def observe_driver(team, error, *, responded=False):
        if error:
            if team not in failed:
                referee.event("bot_error", team, reason=error)
            failed[team] = error
        elif responded and team in failed:
            referee.event("bot_recovered", team, previous_error=failed.pop(team))

    def check_process_exits():
        for team, bot in zip(TEAMS, bots):
            if (not world.controller_online(team) or
                    referee.vehicle_state(team) in (VehicleState.WAITING_START, VehicleState.RESETTING)):
                continue
            if hasattr(bot, "poll_error"):
                observe_driver(team, bot.poll_error())

    def report_progress(now):
        progress(now, planned_duration_ms, dict(referee.scores),
                 dict(driver=tuple(failed), crew=tuple(crew_errors), vision=tuple(vision_errors)))

    def launch(teams, now):
        for team, bot in zip(TEAMS, bots):
            if team in teams:
                driver_boot_ms[team] = now
                last_commands.pop(team, None)
                sensors[team].clear()
                if team in vision:
                    vision[team].clear()
                if world.controller_online(team):
                    bot.reset(team, 0)
                    running_drivers.add(team)
                    observe_driver(team, getattr(bot, "error", None))

    launch(set(TEAMS) - manual_teams, 0)

    for tick in range(count + 1):
        now = tick * TICK_MS
        for ruling, team in at_ms.get(now, ()):
            referee.apply_ruling(ruling, team, duration_ms)
        # At a whistle on a control boundary, observe the same due response from both teams.
        # No physics or field time runs beyond the whistle.
        ending = tick == count or (golden and referee.scores["blue"] != referee.scores["yellow"])
        if (ending and not referee.disqualified) or (referee.disqualified and now % CONTROL_INTERVAL_MS):
            check_process_exits()
            referee.settle_drop()
            duration_ms = now
            if record:
                record_frame({"ms": now, **frame(world, referee)})
            if progress is not None:
                report_progress(now)
            break
        if progress is not None and now % PROGRESS_INTERVAL_MS == 0:
            report_progress(now)
        if not referee.disqualified:
            launch(referee.return_reset_vehicles(manual_teams), now)
        crew_observations = {}
        if now % CREW_INTERVAL_MS == 0:
            decisions = {}
            fallback_starts = set()
            for team, opponent, crew in zip(TEAMS, reversed(TEAMS), crews):
                if crew is None or team in crew_errors:
                    continue
                status = match_status(world, referee, team, opponent, duration_ms-now, last_commands)
                decision = CrewAction(crew.step(now, status))
                crew_observations[team] = {"status": asdict(status), "action": decision.name.lower(),
                                           "request_reset": decision == CrewAction.REQUEST_RESET}
                if error := getattr(crew, "error", None):
                    if crew_failed(team, error):
                        fallback_starts.add(team)
                else:
                    decisions[team] = decision
            present = world.off_field.copy()
            started = referee.process_crew(decisions, manual_teams, launch_only=bool(referee.disqualified))
            for team, bot in zip(TEAMS, bots):
                if team in world.off_field and team not in present:
                    bot.close()
                    running_drivers.discard(team)
            launch(started | fallback_starts, now)
        for team, device in sensors.items():
            if (world.controller_online(team) and
                    referee.vehicle_state(team) not in (VehicleState.WAITING_START, VehicleState.RESETTING)):
                local_ms = now - driver_boot_ms[team]
                device.update(local_ms)
                if team in vision:
                    vision[team].capture(device.history, local_ms, world.damage.offline[team])
        if now % CONTROL_INTERVAL_MS == 0:
            paused = {team for team in TEAMS if not world.controller_online(team) or
                      referee.vehicle_state(team) in (VehicleState.WAITING_START, VehicleState.RESETTING)}
            observations = {team: {} if team in paused else sensors[team].observation() for team in TEAMS}
            actions = {}
            last_commands.clear()
            for team, bot in zip(TEAMS, bots):
                if team in paused:
                    actions[team] = Action()
                    continue
                local_ms = now - driver_boot_ms[team]
                packet = observations[team]
                link = vision.get(team)
                if link is not None and not getattr(bot, "error", None):
                    packet = packet | link.step(local_ms)
                    error = link.processor.error
                    if error and team not in vision_errors:
                        vision_errors[team] = error
                        referee.event("vision_error", team, reason=error)
                actions[team] = bot.step(local_ms, packet)
                if link is not None and not getattr(bot, "error", None):
                    link.send(bot.uart_writes)
                if actions[team].lift:
                    actions[team] = replace(actions[team], lift=0.)
                error = getattr(bot, "error", None)
                if error:
                    actions[team] = Action()
                else:
                    last_commands[team] = CrewDriveCommand(actions[team].left, actions[team].right)
                observe_driver(team, error, responded=True)

            if referee.disqualified:
                check_process_exits()
                referee.settle_drop()
                duration_ms = now
            if record and (now % REPLAY_INTERVAL_MS == 0 or crew_observations or referee.disqualified):
                sample = {"ms": now, **frame(world, referee), "observations": observations,
                          "driver_boot_ms": dict(driver_boot_ms),
                          "actions": {t: asdict(a) for t, a in actions.items()}}
                adc_hits = {team: device.adc_hits.copy() for team, device in sensors.items()
                            if team not in paused and device.adc_hits}
                if adc_hits:
                    sample["adc_hits"] = adc_hits
                down_hits = {team: device.down_hits.copy() for team, device in sensors.items()
                             if team not in paused and device.down_hits}
                if down_hits:
                    sample["down_hits"] = down_hits
                if crew_observations:
                    sample["crew"] = crew_observations
                native = {t: asdict(raw) for t, bot in zip(TEAMS, bots)
                          if t not in paused and (raw := getattr(bot, "raw_action", None)) is not None}
                if native:
                    sample["firmware_actions"] = native
                    sample["control_mode"] = {t: bot.mode if actions[t] != bot.raw_action else "native"
                                              for t, bot in zip(TEAMS, bots) if t in native}
                record_frame(sample)
        if referee.disqualified:
            break
        try:
            contacts = world.advance(actions)
        except PhysicsStateLost as error:
            error.blocks = {team: robot.block for team, robot in zip(TEAMS, robots)}
            error.poses = world.start_poses.copy()
            raise
        present = world.off_field.copy()
        referee.update(contacts, actions)
        for team, bot in zip(TEAMS, bots):
            lost_power = team in running_drivers and not world.controller_online(team)
            if lost_power or (team in world.off_field and team not in present):
                bot.close()
                running_drivers.discard(team)
                if lost_power:
                    sensors[team].clear()
                    if team in vision:
                        vision[team].clear()
        for team, device, collider in world.damage.case_warnings:
            referee.event("component_damage_warning", team, device=device, collider=collider,
                          **world.damage.diagnostics[team, device])
        for team, device, collider in world.damage_events:
            details = world.damage.diagnostics[team, device]
            if "mount_mode" in details and device in world.damage.tethered_parts[team]:
                operating = world.powers[team].has_charge and device not in world.damage.offline[team]
                details = {**details, "still_wired": True, "still_operating": operating}
            referee.event("component_damage", team, device=device, collider=collider, **details)
        for (team, device, collider), details in zip(world.wire_damage_events, world.damage.wire_diagnostics, strict=True):
            referee.event("wire_damage", team, device=device, collider=collider, **details)
        for kind, team, details in world.power_events:
            referee.event(kind, team, **details)
        impact_ms = world.tick * TICK_MS
        if (record and (world.damage.case_warnings or world.damage_events or world.wire_damage_events or world.power_events)
                and world.tick < count and impact_ms % REPLAY_INTERVAL_MS):
            record_frame({"ms": impact_ms, **frame(world, referee)})
    if pending_frame is not None:
        timeline.append(pending_frame)
    forfeits = {}
    for event in referee.events:
        if event["kind"] in ("no_show", "forfeit"):
            team, reason = event["actor"], event["kind"]
        elif event["kind"] == "disqualification":
            team, reason = event["team"], event.get("reason", "disqualification")
        else:
            continue
        reasons = forfeits.setdefault(team, [])
        if reason not in reasons:
            reasons.append(reason)
    for team in failed:
        forfeits.setdefault(team, []).append("unrecovered_bot_error")
    if len(forfeits) == len(TEAMS):
        winner = "double_loss"
    elif forfeits:
        winner = next(t for t in TEAMS if t not in forfeits)
    else:
        blue, yellow = (referee.scores[t] for t in TEAMS)
        winner = "draw" if blue == yellow else "blue" if blue > yellow else "yellow"
    league_points = {t: 1 if winner == "draw" else 3 if winner == t else 0 for t in TEAMS}
    impacts = world.impact_audio.events if record else None
    world.impact_audio = None  # Release the World/ImpactAudio cycle before a verification match.
    public_robots = {team: robot.public() for team, robot in zip(TEAMS, robots)}
    for team, ties in world.tie_paths.items():
        if ties:
            public_robots[team]["cable_ties"] = ties
    return {
        "format": REPLAY_FORMAT, "ruleset_id": referee_version, "camera_catalog": camera_catalog,
        "stage_edge": "vertical", "seed": seed,
        "duration_ms": duration_ms, "robots": public_robots,
        "start_zones": {t: (*center, START_DEPTH, START_WIDTH) for t, center in START_ZONES.items()},
        "start_poses": world.start_poses, "start_layout": layout,
        "battery": {
            "start": {t: battery_snapshot(used, world.powers[t].battery) for t, used in zip(TEAMS, initial_used_ah)},
            "end": {t: battery_snapshot(power.used_ampere_hours, power.battery) for t, power in world.powers.items()},
        },
        "crews": {t: getattr(c, "replay_label", "场边队员") for t, c in zip(TEAMS, crews) if c is not None},
        "scores": referee.scores, "winner": winner, "league_points": league_points,
        "forfeits": forfeits, "errors": failed, "crew_errors": crew_errors,
        **({"vision_errors": vision_errors} if vision else {}),
        "events": referee.events, "frames": timeline,
        **({"impacts": impacts, "rigid_contacts": world.contact_guard.diagnostics()} if record else {}),
    }
