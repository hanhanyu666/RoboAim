from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from . import reference_2026


ROOT = Path(__file__).resolve().parents[1]
FIRMWARE = ROOT.parent / "2026/CombatCar_2026/code/CombatCar_Code/User"
MODULES = ("Task_Main", "Task_Stage", "Task_Danger", "Track_Enemy",
           "PID", "StageModel", "DangerModel", "Motor")
FIRMWARE_PROFILES = ("native", "no-danger", "tuned", "no-extra-protection", "starship-halftime", "starship-reentry")
NO_EXTRA_PROTECTION_OFFSTAGE_STUCK_MS = 1200
NO_EXTRA_PROTECTION_PATROL_TURN_MS = 250
FIRMWARE_HEADERS = ("CombatCar_TuneConfig", "JY901S", "LaserRange", "LiDAR",
                    "Task_TrainLog", "Vision")


def msvc_env():
    def has_files(variable, required):
        directories = [Path(p) for p in os.environ.get(variable, "").split(os.pathsep) if p]
        return all(any((directory / name).is_file() for directory in directories) for name in required)

    if (shutil.which("cl") and has_files("INCLUDE", ("array", "corecrt.h"))
            and has_files("LIB", ("libcmt.lib", "kernel32.lib"))):
        return os.environ.copy()
    program_files = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)"))
    locator = program_files / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not locator.is_file():
        raise RuntimeError("Install Visual Studio Build Tools with Desktop development with C++")
    install = subprocess.check_output([str(locator), "-latest", "-products", "*", "-requires",
                                       "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                       "-property", "installationPath"], text=True).strip()
    if not install:
        raise RuntimeError("Visual Studio C++ Build Tools were not found")
    script = Path(install) / "VC/Auxiliary/Build/vcvars64.bat"
    output = subprocess.check_output(f'cmd.exe /d /s /c ""{script}" >nul && set"',
                                     encoding="oem")
    return {key: val for line in output.splitlines() if "=" in line
            for key, val in (line.split("=", 1),) if key}


def build(source=None, output=None, *, log=None, profile="native", with_yellow_edge=False,
          opening_reverse_pwm=0, reentry_retry=False, sparse_lidar=False):
    if profile not in FIRMWARE_PROFILES or (source is not None and profile != "native"):
        raise ValueError("firmware profiles apply only when building the reference firmware")
    if with_yellow_edge and profile != "tuned":
        raise ValueError("--with-yellow-edge applies only to the tuned profile")
    if opening_reverse_pwm and (profile not in ("no-extra-protection", "starship-reentry")
                                or not 1 <= opening_reverse_pwm <= reference_2026.FULL_ATTACK_PWM):
        raise ValueError("opening_reverse_pwm requires a reentry profile and valid motor PWM")
    if reentry_retry and profile not in ("no-extra-protection", "starship-reentry"):
        raise ValueError("reentry_retry requires a reentry profile")
    if sparse_lidar and profile not in ("no-extra-protection", "starship-reentry", "starship-halftime"):
        raise ValueError("sparse_lidar requires a Starship tracking profile")
    env = msvc_env()
    path = next(value for key, value in env.items() if key.upper() == "PATH")
    compiler = shutil.which("cl.exe", path=path)
    if not compiler:
        raise RuntimeError("Visual Studio C++ compiler was not found in the build environment")
    directory = ROOT / "build"
    directory.mkdir(exist_ok=True)
    default_name = f"firmware-{profile}.exe" if profile != "native" else "firmware.exe"
    if source is not None:
        default_name = f"{Path(source).stem}.exe"
    destination = Path(output).resolve() if output else directory / default_name
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="compile-", dir=directory) as temp:
        work = Path(temp)
        candidate = work / "bot.exe"
        if source is not None:
            source_path = Path(source).resolve()
            subprocess.run(
                [compiler, "/nologo", "/O2", "/utf-8", "/EHsc", "/std:c++17", "/MT",
                 "/I" + os.path.relpath(ROOT / "sdk", work),
                 os.path.relpath(source_path, work), "/Fe:bot.exe"],
                cwd=work, env=env, check=True, stdout=log,
            )
        else:
            yellow_edge_enabled = profile in ("native", "no-danger") or with_yellow_edge
            compile_firmware(compiler, env, work, candidate, profile, yellow_edge_enabled,
                             opening_reverse_pwm=opening_reverse_pwm, reentry_retry=reentry_retry,
                             sparse_lidar=sparse_lidar)
        os.replace(candidate, destination)
        if source is None:
            os.replace(work / "firmware-source.json",
                       destination.with_suffix(".source.json"))
    return destination


def source_hashes(modules):
    firmware_files = [FIRMWARE / f"{name}.c" for name in modules]
    firmware_files.extend(FIRMWARE / f"{name}.h" for name in (*MODULES, *FIRMWARE_HEADERS))
    headers = sorted(p for p in (ROOT / "firmware").iterdir() if p.suffix in (".h", ".hpp"))
    adapter_files = [*headers, ROOT / "firmware/adapter.cpp", ROOT / "arena/reference_2026.py",
                     ROOT / "sdk/bot.hpp", ROOT / "sdk/uart.hpp", Path(__file__).resolve()]
    return {p.relative_to(ROOT.parent).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in (*firmware_files, *adapter_files)}


def interrupt_reentry(source, *, reentry_tuned=False, opening_reverse_pwm=0, reentry_reverse_pwm=430):
    # Recheck support throughout the desktop climb.
    source = source.replace(b"\r\n", b"\n")
    start = re.search(rb"(?m)^void To_Stage\(void\)[ \t]*\r?\n\{", source)
    if start is None:
        raise RuntimeError("Expected To_Stage in Task_Main.c")
    end = source.index(b"\n}", start.end())
    climb, steps = re.subn(
        rb"(?m)^( +)osDelay\((100|330|650)\);",
        rb"\1if (Arena_ReentryDelay(\2U) != 0U) { return; }",
        source[start.start():end],
    )
    approach, waits = re.subn(
        rb"(?m)^    Run_Forward\(190\);\r?\n    osDelay\(800\);\r?\n    To_Stage\(\);(?=\r?\n    TaskStage_NotifyReenterComplete)",
        b"    if (Arena_ReentryNeedsReverse() != 0U) { To_Stage(); }\n"
        b"    if (Arena_ReenteredStage() != 0U)\n"
        b"    {\n"
        b"        Motor_StopAll();\n"
        b"        TaskDanger_SuppressEdgeProtection(0U);\n"
        b"        Arena_StageConfirmReentry();\n"
        b"        Arena_StartReentryFinish();\n"
        b"    }",
        source[end:],
    )
    if steps != 7 or waits != 1:
        raise RuntimeError("Expected the original reverse-climb sequence in Task_Main.c")
    if reentry_tuned:
        climb = replace_firmware_text(
            climb, b"Run_Back(-500);",
            f"Run_Back(state_manager.current_state == STATE_REENTER_STAGE ? -{reentry_reverse_pwm} : -500);".encode("ascii"),
        )
        climb = replace_firmware_text(
            climb, b"    Run_Back(-200);",
            b"    if (state_manager.current_state == STATE_REENTER_STAGE)\n"
            b"    {\n"
            b"        Arena_FinishReverseClimb();\n"
            b"        return;\n"
            b"    }\n\n"
            b"    Run_Back(-200);",
        )
        climb = replace_firmware_text(
            climb, b"        osDelay(290);",
            b"        osDelay(290);\n        Arena_StartOpeningTurn();",
        )
        approach = replace_firmware_text(
            approach, b"    }\n    TaskStage_NotifyReenterComplete();",
            b"    }\n"
            b"    else\n"
            b"    {\n"
            b"        TaskMain_SwitchState(STATE_OFF_STAGE_SEARCH);\n"
            b"        return;\n"
            b"    }\n"
            b"    TaskStage_NotifyReenterComplete();",
        )
    if opening_reverse_pwm:
        opening = f"        Run_Back(-{opening_reverse_pwm});\n".encode("ascii")
        climb = replace_firmware_text(
            climb, b"    Run_Back(-80);",
            b"    if (state_manager.current_state == STATE_INIT)\n"
            b"    {\n" + opening +
            b"        uint8_t on_deck = Arena_WaitForOpeningDeck(1400U);\n"
            b"        Motor_StopAll();\n"
            b"        if (on_deck != 0U) { Arena_StartOpeningTurn(); }\n"
            b"        return;\n"
            b"    }\n"
            b"    Run_Back(-80);",
        )
    return source[:start.start()] + b'#include "reentry.h"\n' + climb + approach


def extend_patrol_edge_turn(source):
    escape = re.search(rb"(?ms)^static void TaskMain_RunEscape\(void\)\r?\n\{.*?^}", source)
    if escape is None:
        raise RuntimeError("Expected TaskMain_RunEscape in Task_Main.c")
    duration = str(NO_EXTRA_PROTECTION_PATROL_TURN_MS).encode("ascii")
    body, turns = re.subn(
        rb"(?m)^(        Turn_Left\([^\r\n]*\);\r?\n        osDelay\()150(?=\);)",
        rb"\g<1>state_manager.previous_state == STATE_PATROL ? " + duration + b"U : 150U",
        escape.group(),
    )
    if turns != 4:
        raise RuntimeError("Expected four original edge turns in Task_Main.c")
    return source[:escape.start()] + body + source[escape.end():]


def ignore_masked_lidar_zeros(source):
    # Judge scan quality only in the sectors the tracker uses. A surface
    # inside the lidar's near blind range can still produce a missing point.
    count = re.search(rb"(?ms)^static uint16_t TrackEnemy_CountZeroDistances\([^\r\n]*\)\r?\n\{.*?^}", source)
    if count is None:
        raise RuntimeError("Expected TrackEnemy_CountZeroDistances in Track_Enemy.c")
    before = b"if (scan_distances[index] == 0U)"
    after = b"if (scan_distances[index] == 0U && TrackEnemy_IsMaskedIndex(index) == 0U)"
    body = count.group()
    if after in body:
        return source
    if body.count(before) != 1:
        raise RuntimeError("Expected one raw zero check in TrackEnemy_CountZeroDistances")
    return source[:count.start()] + body.replace(before, after) + source[count.end():]


def replace_firmware_text(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one {old.decode('ascii')!r} in the desktop firmware source")
    return source.replace(old, new)


def configure_starship_main(source):
    source = source.replace(b"\r\n", b"\n")
    edge_reverse = b"Run_Back(near_edge_seen != 0 ? -350 : -200);"
    if source.count(edge_reverse) != 4:
        raise RuntimeError("Starship edge counterdrive changed upstream")
    source = source.replace(edge_reverse, b"Run_Back(near_edge_seen != 0 ? -455 : -200);")
    # The desktop adapter supervises friendly-block maneuvers from camera pose.
    avoid_on_sight = (b"    if (TaskMain_IsFriendlyBlockDetected() != 0U)\n"
                      b"    {\n        TaskMain_SwitchState(STATE_AVOID_FRIENDLY_BLOCK);\n"
                      b"        return;\n    }\n\n")
    if source.count(avoid_on_sight) != 3:
        raise RuntimeError("Expected three native friendly-block checks in Task_Main.c")
    source = source.replace("    //如果发现己方方块\n".encode() + avoid_on_sight,
                            avoid_on_sight).replace(avoid_on_sight, b"")
    # The arena sends its first STEP after the crew starts the vehicle.
    source = replace_firmware_text(source, b"    osDelay(1500);\n\n    for (;;)", b"    for (;;)")
    source = replace_firmware_text(
        source, b"    if (TaskMain_UpdateInitRollBaseline() == 0U)\n    {\n        return;\n    }",
        b"    if (JY901S_IsOnline(TASKMAIN_INIT_IMU_TIMEOUT_MS) == 0U)\n"
        b"    {\n        return;\n    }\n"
        b"    if (s_edge_roll_baseline_valid == 0U)\n"
        b"    {\n        TaskMain_LockInitRollBaseline(JY901S_GetRollDeg());\n    }",
    )
    before = b"    abs_angle_deg = TaskMain_GetAbsAngleDeg(g_enemy_tracker.enemy_info.angle_deg);"
    if source.count(before) != 3:
        raise RuntimeError("Expected three native target-angle checks in Task_Main.c")
    # Keep the raw angle for the target cache lifetime. Compensate the angle for driving.
    first = source.index(before) + len(before)
    source = source[:first] + source[first:].replace(
        before, b"    abs_angle_deg = TaskMain_GetAbsAngleDeg(Arena_TrackAngle());")
    source = replace_firmware_text(
        source, b"        abs_angle_deg <= TASKMAIN_TRACK_ENTER_ATTACK_ANGLE_DEG)",
        b"        abs_angle_deg <= TASKMAIN_TRACK_ENTER_ATTACK_ANGLE_DEG &&\n"
        b"        Arena_TrackHeadingSettled() != 0U)",
    )
    return b'#include "starship_tracking.h"\n' + source


def configure_starship_stage(source):
    source = source.replace(b"\r\n", b"\n")
    source = replace_firmware_text(
        source, b'#include "Track_Enemy.h"\n',
        b'#include "Track_Enemy.h"\n\nuint8_t Arena_DeckSupported(void);\n',
    )
    source = replace_firmware_text(
        source, b"            g_stage_type = s_stage_latest_off_type;",
        b"            if (Arena_DeckSupported() != 0U)\n"
        b"            {\n"
        b"                TaskStage_ResetSwitchWindow();\n"
        b"                return;\n"
        b"            }\n"
        b"            g_stage_type = s_stage_latest_off_type;",
    )
    return replace_firmware_text(
        source, b"void Task_Stage_Run(void *argument)",
        b"void Arena_StageConfirmReentry(void)\n"
        b"{\n"
        b"    TaskStage_ResetSwitchWindow();\n"
        b"    s_stage_candidate_type = STAGE_ON_STAGE;\n"
        b"    g_stage_type = STAGE_ON_STAGE;\n"
        b"}\n\n"
        b"void Task_Stage_Run(void *argument)",
    )


def configure_starship_scan(source, *, sparse_lidar=False):
    source = ignore_masked_lidar_zeros(source).replace(b"\r\n", b"\n")
    source = replace_firmware_text(
        source, b"    if (background_ok != 0U)\n    {",
        b"    if (background_ok != 0U)\n    {\n"
        b"        const uint16_t index = (uint16_t)((start_index + (point_count - 1U) / 2U) % size);\n"
        b"        const uint8_t friendly = Arena_IsFriendlyBlockSegment(TrackEnemy_IndexToAngleDeg(index),\n"
        b"                                                           min_distance_mm, width_mm_u16);",
    )
    source = replace_firmware_text(
        source, b"                                        TRACK_ENEMY_DEBUG_REJECT_NONE);\n        return 1U;",
        b"                                        friendly ? ARENA_REJECT_FRIENDLY_BLOCK\n"
        b"                                                 : TRACK_ENEMY_DEBUG_REJECT_NONE);\n"
        b"        return (uint8_t)(friendly == 0U);",
    )
    # The wheels and chassis can give returns a quarter metre apart within
    # one close silhouette. Keep the native width and background checks.
    source = replace_firmware_text(
        source, b"> TRACK_ENEMY_POINT_JUMP_MM)",
        b"> ((distance_mm <= 1600U && prev_distance <= 1600U) ? 260U : TRACK_ENEMY_POINT_JUMP_MM))",
    )
    source = replace_firmware_text(
        source, b"    ++g_track_enemy_debug.update_count;",
        b"    if (LiDAR_IsScanReady() == 0U)\n"
        b"    {\n"
        b"        return (now_tick - tracker->update_tick <= 140U) ? tracker->last_update_found : 0U;\n"
        b"    }\n"
        b"    LiDAR_ClearScanReady();\n"
        b"    tracker->last_update_found = 0U;\n\n"
        b"    ++g_track_enemy_debug.update_count;",
    )
    if sparse_lidar:
        source = replace_firmware_text(
            source, b"    if (TrackEnemy_FindBasicTarget(tracker->scan_distances, LIDAR_SCAN_POINT_COUNT, &detected_enemy_info) == 0U)",
            b"    const uint8_t needs_close_target = (uint8_t)(TrackEnemy_FindBasicTarget("
            b"tracker->scan_distances, LIDAR_SCAN_POINT_COUNT, &detected_enemy_info) == 0U);\n"
            b"    if (needs_close_target != 0U && Arena_ConfirmCloseFrontTarget(&detected_enemy_info) == 0U)",
        )
    confirm_close = b"needs_close_target != 0U || " if sparse_lidar else b""
    source = replace_firmware_text(
        source, b"    TaskTrainLog_NotifyEnemyHit();",
        b"    TaskTrainLog_NotifyEnemyHit();\n"
        b"    const uint8_t confirmed = " + confirm_close + b"Arena_ConfirmTrackTarget(&detected_enemy_info);",
    )
    source = replace_firmware_text(
        source, b"    if ((uint32_t)(now_tick - tracker->pending_start_tick) < TRACK_ENEMY_CONFIRM_TIME_MS)",
        b"    if (confirmed == 0U &&\n"
        b"        (uint32_t)(now_tick - tracker->pending_start_tick) < TRACK_ENEMY_CONFIRM_TIME_MS)",
    )
    return b'#include "starship_tracking.h"\n' + source


def set_firmware_defines(source, filename, defines):
    for name, value in defines:
        source, count = re.subn(
            rb"(?m)^(#define[ \t]+" + name.encode("ascii") + rb"[ \t]+)[0-9]+(?=U?[ \t\r\n/])",
            rb"\g<1>" + str(value).encode("ascii"),
            source,
        )
        if count != 1:
            raise RuntimeError(f"Expected one {name} in {filename}")
    return source


def compile_firmware(compiler, env, work, candidate, profile, yellow_edge_enabled, *,
                     opening_reverse_pwm=0, reentry_retry=False, sparse_lidar=False):
    use_danger_model = profile == "native"
    use_desktop_drive = profile == "tuned"
    modules = tuple(name for name in MODULES if use_danger_model or name != "DangerModel")
    sources = source_hashes(modules)
    # Relative paths keep the workspace's Unicode name out of MSVC's arguments.
    firmware = os.path.relpath(FIRMWARE, work)
    adapter = os.path.relpath(ROOT / "firmware", work)
    sdk = os.path.relpath(ROOT / "sdk", work)
    reentry_tuned = profile in ("no-extra-protection", "starship-reentry")
    common = [compiler, "/nologo", "/O2", "/utf-8", "/wd4828", "/TC", "/c", "/MT", f"/I{adapter}"]
    reentry_reverse_pwm = 520 if reentry_retry else 430
    if reentry_retry:
        common.append("/DARENA_REENTRY_RETRY=1")
    models = ("StageModel", "DangerModel") if use_danger_model else ("StageModel",)
    separate = models if use_danger_model else (*models, "Task_Danger")
    sources_to_compile = [f"{firmware}/{name}.c" for name in modules if name not in separate]
    halftime_guard = profile == "starship-halftime"
    track_pwm = 350 if halftime_guard else reference_2026.TRACK_PWM if reentry_tuned else None
    apriltag_pwm = 300 if halftime_guard else reference_2026.APRILTAG_ATTACK_PWM
    track_wide_drop = reference_2026.TRACK_WIDE_DROP_PWM if reentry_tuned else 140
    track_stale_pwm = reference_2026.TRACK_STALE_PWM if reentry_tuned else 190
    attack_stale_pwm = reference_2026.ATTACK_STALE_PWM if reentry_tuned else 300
    tag_edge_pwm = reference_2026.TAG_EDGE_ATTACK_PWM - (50 if halftime_guard else 0)
    danger_source = f"{firmware}/Task_Danger.c"
    if track_pwm is not None:
        # Apply simulator tuning to a temporary copy of the competition source.
        source = (FIRMWARE / "Task_Main.c").read_bytes()
        defines = (("TASKMAIN_TRACK_FORWARD_SPEED", track_pwm),
                   ("TASKMAIN_ATTACK_SPEED", reference_2026.FULL_ATTACK_PWM),
                   ("TASKMAIN_OFFSTAGE_STUCK_MS", NO_EXTRA_PROTECTION_OFFSTAGE_STUCK_MS),
                   ("TASKMAIN_TRACK_ENTER_ATTACK_DELAY_MS", 50),
                   ("TASKMAIN_TARGET_SINGLE_HIT_HOLD_MS", 180),
                   ("TASKMAIN_TARGET_CONFIRMED_HOLD_MS", 340),
                   ("TASKMAIN_TARGET_CONFIRM_HIT_COUNT", 2))
        if reentry_tuned:
            defines += (("TASKMAIN_PATROL_SPEED", reference_2026.PATROL_PWM),)
        source = set_firmware_defines(source, "Task_Main.c", defines)
        source = interrupt_reentry(source, reentry_tuned=reentry_tuned, opening_reverse_pwm=opening_reverse_pwm,
                                   reentry_reverse_pwm=reentry_reverse_pwm)
        (work / "Task_Main.c").write_bytes(configure_starship_main(extend_patrol_edge_turn(source)))
        sources_to_compile[sources_to_compile.index(f"{firmware}/Task_Main.c")] = "Task_Main.c"
        source = (FIRMWARE / "Task_Stage.c").read_bytes()
        (work / "Task_Stage.c").write_bytes(configure_starship_stage(source))
        sources_to_compile[sources_to_compile.index(f"{firmware}/Task_Stage.c")] = "Task_Stage.c"
        source = (FIRMWARE / "Track_Enemy.c").read_bytes()
        (work / "Track_Enemy.c").write_bytes(configure_starship_scan(source, sparse_lidar=sparse_lidar))
        if sparse_lidar:
            # Lift only the two global zero-count caps. Empty scans and invalid
            # samples still go through the normal per-scan and segment checks.
            tracker_header = FIRMWARE / "Track_Enemy.h"
            (work / tracker_header.name).write_bytes(set_firmware_defines(
                tracker_header.read_bytes(), tracker_header.name,
                (("TRACK_ENEMY_MAX_ZERO_POINTS", 500), ("TRACK_ENEMY_MAX_ZERO_RUN_POINTS", 500))))
        sources_to_compile[sources_to_compile.index(f"{firmware}/Track_Enemy.c")] = "Track_Enemy.c"
        (work / "Motor.c").write_bytes(set_firmware_defines(
            (FIRMWARE / "Motor.c").read_bytes(), "Motor.c",
            (("MOTOR_MAX_PWM", reference_2026.FULL_ATTACK_PWM),)))
        sources_to_compile[sources_to_compile.index(f"{firmware}/Motor.c")] = "Motor.c"
        danger_source = "Task_Danger.c"
        source = set_firmware_defines(
            (FIRMWARE / danger_source).read_bytes(), danger_source,
            (("TASKDANGER_ATTACK_APRILTAG_LIMIT_PWM", apriltag_pwm),))
        (work / danger_source).write_bytes(
            source + b"\nuint8_t Arena_RecentAprilTag(void)\n"
            b"{\n"
            b"    return TaskDanger_IsAprilTagDetected();\n"
            b"}\n")
    subprocess.run(common + [f"/I{firmware}", *sources_to_compile],
                   cwd=work, env=env, check=True)
    if not use_danger_model:
        # Apply the real firmware's model switch to Task_Danger alone. StageModel stays active.
        override = work / "without_danger_model.h"
        override.write_text('#include "CombatCar_TuneConfig.h"\n'
                            '#undef COMBATCAR_FAST_PARAM_TUNE\n'
                            '#define COMBATCAR_FAST_PARAM_TUNE 1U\n', encoding="ascii")
        subprocess.run(common + ["/I.", f"/I{firmware}", f"/FI{override.name}", danger_source],
                       cwd=work, env=env, check=True)
    # Keep original model implementations and count calls at their desktop entry points.
    subprocess.run(common + [f"/D{name}_Predict=Arena_{name}_Predict" for name in models]
                   + [f"{firmware}/{name}.c" for name in models], cwd=work, env=env, check=True)
    subprocess.run(
        [compiler, "/nologo", "/O2", "/utf-8", "/wd4828", "/EHsc", "/std:c++17", "/MT",
         f"/DARENA_DANGER_MODEL={int(use_danger_model)}", f"/DARENA_TUNED_DRIVE={int(use_desktop_drive)}",
         f"/DARENA_YELLOW_EDGE={int(yellow_edge_enabled)}", f"/DARENA_GYRO_TRACK_PWM={track_pwm or 0}",
         f"/DARENA_TRACK_WIDE_DROP_PWM={track_wide_drop}", f"/DARENA_TRACK_STALE_PWM={track_stale_pwm}",
         f"/DARENA_ATTACK_STALE_PWM={attack_stale_pwm}",
         f"/DARENA_CAMERA_FORWARD_M={reference_2026.CAMERA_ORIGIN[0]}",
         f"/DARENA_WHEEL_PWM_LIMIT={reference_2026.FULL_ATTACK_PWM if track_pwm else 800}",
         f"/DARENA_YELLOW_EDGE_PWM_LIMIT={reference_2026.YELLOW_EDGE_ATTACK_PWM}",
         f"/DARENA_APRILTAG_ATTACK_PWM={apriltag_pwm}",
         f"/DARENA_TAG_EDGE_ATTACK_PWM={tag_edge_pwm}",
         f"/DARENA_HALFTIME_GUARD={int(halftime_guard)}",
         f"/DARENA_OPENING_REVERSE_PWM={opening_reverse_pwm}",
         f"/DARENA_SPARSE_LIDAR={int(sparse_lidar)}",
         f"/I{adapter}", f"/I{sdk}", f"/I{firmware}", f"{adapter}/adapter.cpp",
         *[f"{name}.obj" for name in modules], "/Fe:bot.exe"],
        cwd=work, env=env, check=True,
    )
    if sources != source_hashes(modules):
        raise RuntimeError("Firmware sources changed during compilation; run build again")
    manifest = {"format": 1, "profile": profile, "yellow_edge_enabled": yellow_edge_enabled,
                "desktop_drive_enabled": use_desktop_drive,
                "modules": modules, "files": sources,
                "executable_sha256": sha256(candidate.read_bytes()).hexdigest()}
    if track_pwm is not None:
        manifest["track_forward_pwm"] = track_pwm
        manifest["track_wide_drop_pwm"] = track_wide_drop
        manifest["track_stale_pwm"] = track_stale_pwm
        manifest["attack_stale_pwm"] = attack_stale_pwm
        manifest["wheel_pwm_limit"] = reference_2026.FULL_ATTACK_PWM
        manifest["yellow_edge_pwm_limit"] = reference_2026.YELLOW_EDGE_ATTACK_PWM
        manifest["attack_apriltag_pwm_limit"] = apriltag_pwm
        manifest["attack_apriltag_yellow_edge_pwm_limit"] = tag_edge_pwm
        if halftime_guard:
            manifest["halftime_guard"] = True
        if reentry_tuned:
            manifest["reentry_reverse_pwm"] = -reentry_reverse_pwm
            manifest["patrol_pwm"] = reference_2026.PATROL_PWM
        if reentry_retry:
            manifest["retry_reverse_climb_after_pitch_stall"] = True
        if opening_reverse_pwm:
            manifest["opening_reverse_pwm"] = -opening_reverse_pwm
        manifest["offstage_stuck_ms"] = NO_EXTRA_PROTECTION_OFFSTAGE_STUCK_MS
        manifest["patrol_edge_turn_ms"] = NO_EXTRA_PROTECTION_PATROL_TURN_MS
        manifest["interrupt_reentry_on_stage"] = True
        manifest["extend_reverse_on_climb_slope"] = True
        manifest["outward_drive_guard"] = True
        manifest["reject_offstage_when_deck_supported"] = True
        manifest["ignore_masked_lidar_zeros"] = True
        if sparse_lidar:
            manifest["sparse_lidar"] = True
        manifest["prepared_start"] = True
        manifest["track_once_per_lidar_sample"] = True
        manifest["friendly_block_reverse_turn_deg"] = 180
    (work / "firmware-source.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
