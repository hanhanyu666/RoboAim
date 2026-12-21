from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .build import ROOT, msvc_env


SOURCE = ROOT.parent / "2025/(最终版)对抗车国赛前2.0/25car"
ADAPTER = ROOT / "firmware/legacy"
MODULES = ("main_task", "MotorDriver", "Task_Gpio", "Task_ADC", "Task_Tim", "JY901S")


def bound_tracking_retry(contents):
    # The first inner aiming loop in the 2025 code never increments its retry counter.
    newline = b"\r\n" if b"\r\n" in contents else b"\n"
    indent = b"\t" * 8
    delay = indent + b"HAL_Delay(5);" + newline
    original = indent + b"Turn_left(-20, 20);" + newline + delay
    closing = b"\t" * 7 + b"}"
    match = original + closing
    if contents.count(match) != 1:
        raise RuntimeError("2025 firmware changed; check its first tracking retry loop before rebuilding")
    return contents.replace(match, original + indent + b"count_suo_bu1 += 1;" + newline + closing, 1)


def install_close_tracking(contents):
    # Adjust on-stage branches in the temporary source copy.
    newline = b"\r\n" if b"\r\n" in contents else b"\n"
    start = newline + b"\t\telse if (gpio_signal == 0) // "
    end = newline.join((b"\t\t\t\tback(-70);", b"\t\t\t\tHAL_Delay(10);", b"\t\t\t}", b"\t\t}", b""))
    before, has_start, rest = contents.partition(start)
    _, has_end, after = rest.partition(end)
    if not has_start or not has_end or contents.count(start) != 1 or contents.count(end) != 1:
        raise RuntimeError("2025 firmware changed; check the on-stage tracking branch before rebuilding")
    # In the six existing edge escapes, keep centre-stage tracking untouched.
    # Shorten blind forward travel away from rear edges, and apply counterdrive
    # sooner when either front probe loses support.
    for old,new,count in ((b"back(-35);", b"back(-48);", 3),
                          (newline+b"\t\t\tHAL_Delay(50);", newline+b"\t\t\tHAL_Delay(10);", 6)):
        if before.count(old) != count:
            raise RuntimeError("2025 edge timings changed upstream")
        before = before.replace(old,new)
    for duration in (b"220",b"200"):
        old = b"run_Forword(50);" + newline + b"\t\t\tHAL_Delay(" + duration + b");"
        if before.count(old) != (1 if duration == b"220" else 2):
            raise RuntimeError("2025 rear-edge escape changed upstream")
        before = before.replace(old, old.replace(duration,b"95"))
    tracking = newline.join((
        b"", b"\t\telse if (gpio_signal == 0)", b"\t\t{",
        b"\t\t\tLegacy_TrackOnStage();", b"\t\t}", b"\t\telse", b"\t\t{",
        b"\t\t\tLegacy_RecoverMixedEdge();", b"\t\t}", b"",
    ))
    return b'#include "close_tracking.h"' + newline + before + tracking + after


def guard_final_reentry(contents):
    newline = b"\r\n" if b"\r\n" in contents else b"\n"
    indent = b"\t" * 4
    for duration in (b"350", b"400"):
        before = indent + b"run_Forword(27);" + newline + indent + b"HAL_Delay(" + duration + b");"
        if contents.count(before) != 1:
            raise RuntimeError("2025 firmware changed; check the final reentry steps before rebuilding")
        contents = contents.replace(before, indent + b"Legacy_ForwardUntilShovelEdge(" + duration + b"U);")
    return contents


def build_2025(output=None, *, tuned=False):
    env = msvc_env()
    path = next(value for key, value in env.items() if key.upper() == "PATH")
    compiler = shutil.which("cl.exe", path=path)
    if not compiler:
        raise RuntimeError("Visual Studio C++ compiler was not found in the build environment")
    build_dir = ROOT / "build"
    build_dir.mkdir(exist_ok=True)
    profile = "2025-tuned" if tuned else "2025"
    destination = Path(output).resolve() if output else build_dir / f"firmware-{profile}.exe"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="legacy-", dir=build_dir) as temp:
        work = Path(temp)
        originals = work / "source"
        originals.mkdir()
        source_files = [SOURCE / "User" / f"{name}.c" for name in MODULES]
        source_files += [SOURCE / "User" / f"{name}.h" for name in (*MODULES, "Task_Usart")]
        files = {}
        for source in source_files:
            contents = source.read_bytes()
            files[source.relative_to(ROOT.parent).as_posix()] = sha256(contents).hexdigest()
            if source.name == "main_task.c":
                if tuned:
                    contents = guard_final_reentry(install_close_tracking(contents))
                else:
                    contents = bound_tracking_retry(contents)
            (originals / source.name).write_bytes(contents)
        startup = SOURCE / "Core/Src/main.c"
        files[startup.relative_to(ROOT.parent).as_posix()] = sha256(startup.read_bytes()).hexdigest()
        for source in (*sorted(ADAPTER.iterdir()), ROOT / "sdk/bot.hpp", ROOT / "sdk/uart.hpp",
                       Path(__file__).resolve()):
            files[source.relative_to(ROOT.parent).as_posix()] = sha256(source.read_bytes()).hexdigest()
        adapter = os.path.relpath(ADAPTER, work)
        sdk = os.path.relpath(ROOT / "sdk", work)
        common = [compiler, "/nologo", "/O2", "/utf-8", "/wd4828", "/MT", f"/I{adapter}"]
        sources = [f"source/{name}.c" for name in MODULES]
        modules = MODULES
        if tuned:
            sources.append(f"{adapter}/close_tracking.c")
            modules = (*MODULES, "close_tracking")
        subprocess.run(common + ["/Isource", "/TC", "/c", *sources],
                       cwd=work, env=env, check=True)
        subprocess.run(common + ["/EHsc", "/std:c++17", "/Isource", f"/I{sdk}",
                                  f"/DARENA_2025_NEUTRAL_OPENING={int(tuned)}", f"{adapter}/adapter.cpp",
                                  *(f"{name}.obj" for name in modules), "/Fe:bot.exe"],
                       cwd=work, env=env, check=True)
        binary = work / "bot.exe"
        patch = ("After the reverse climb, search for the neutral block's AprilTag and steer toward it using the IMU. "
                 "Cross-check stage transitions with optical and wall measurements. Cap outward drive using the "
                 "three gray probes. Align to the selected wall with fixed wheel PWM, transition directly to reverse "
                 "climb, then pivot inward after confirming deck support. Turn faster during side-target acquisition. "
                 "Steer inward when the front and rear edge probes disagree."
                 if tuned else "increment the existing 25-attempt tracking retry counter in main_task.c")
        manifest = {"format": 1, "profile": profile, "modules": modules, "files": files,
                    "desktop_patch": patch,
                    "executable_sha256": sha256(binary.read_bytes()).hexdigest()}
        (work / "source.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(binary, destination)
        os.replace(work / "source.json", destination.with_suffix(".source.json"))
    return destination
