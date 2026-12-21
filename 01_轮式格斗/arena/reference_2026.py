"""Dimensions and mass estimates for the Starship reference car."""

from dataclasses import replace
from functools import cache
import json
import math
from pathlib import Path

from .hardware import (AWG15_LOOP_OHMS_PER_M, BATTERIES, BOARDS, CAMERA_MODELS, MAIXCAM_CENTER, PRO_CAMERA,
                       PRO_CAMERA_LENS_PROTRUSION, SENSOR_WIRING, Cable, Component, FLAT_EDGE_SWITCH, LOCKNUT_RADIUS,
                       LIDAR_WINDOW_FROM_CAP, LOCKNUT_THICKNESS, MODULES, Point, RANGEFINDER, RANGEFINDER_HEAD_SIZE,
                       WIRE_DIAMETERS, YELLOW_DEFAULT_RANGE, YELLOW_SWITCH, camera_axes, check_supply,
                       install_switch_leads, length, main_power_sources, motor_driver_component, wire_gauge)

TOTAL_MASS = 3.20
BOARD_STANDOFF = .010
BOTTOM_PLATE = "底层板-1"
BLOCK_PLACEMENT = (.50, -.78)
TRACK_PWM = 440
TRACK_WIDE_DROP_PWM = 160
TRACK_STALE_PWM = 250
ATTACK_STALE_PWM = 360
PATROL_PWM = 350
FULL_ATTACK_PWM = 850
YELLOW_EDGE_ATTACK_PWM = 500
APRILTAG_ATTACK_PWM = 430
TAG_EDGE_ATTACK_PWM = 250
WHEEL_MASS = .095
REGULATOR_MASS = MODULES["24v"].mass
REGULATOR_SIZE = (MODULES["24v"].size[1], MODULES["24v"].size[0], MODULES["24v"].size[2])
# Centre of the installed housing and flanges once its separate lead is excluded.
REGULATOR_POS = (.0135789, .0043572, -.0204991)

# The bottom of the inverted CAD rotor is 8.3 mm above the chassis origin.
LIDAR_ORIGIN = (.0057508, 0., .00830 + LIDAR_WINDOW_FROM_CAP)
MODEL_DIR = Path(__file__).resolve().parents[1] / "viewer/models"
WIRING_VERSION = "mounted-power-ports"


@cache
def lidar_structure():
    """Nearest CAD surfaces on the 500 scan rays, in millimetres."""
    ranges = [None] * 500
    for first, distances in json.loads((MODEL_DIR / "starship-lidar-cad.json").read_text(encoding="utf-8")):
        ranges[first:first+len(distances)] = distances
    return tuple(ranges)

# The near probes sit in the lower blade pockets. Their pigtails enter
# laterally between the blade plates, below the upper face of the shovel.
# Two ears rest on the -50 mm shelves. The window is 6 mm below the ear seat.
EDGE_OPENINGS = {"body": (.11543, .10302, -.056)}
# Centres of the two 18 mm bores on the lower annular faces of 上板保护1-1.
# A fitted normal points out of each collar, including its lateral cant.
FAR_PROBE_FACES = {
    1: ((.1431283, .1200620, .0436586), (.391868, .158359, -.906290)),
    -1: ((.1431281, -.1200883, .0436590), (.391810, -.158377, -.906312)),
}
# CAD collar depth. Nut dimensions and the exposed lens lip are estimated from
# the owner's product photograph; lengths are along the probe axis.
FAR_COLLAR_DEPTH = .0205
FAR_NUT_THICKNESS = LOCKNUT_THICKNESS
FAR_NUT_RADIUS = LOCKNUT_RADIUS
FAR_LENS_LIP = .001


def _fore_aft_rangefinder(clamp_face_x, beam_z, outward):
    # Both 20 m clamp assemblies use the front module's measured placement.
    # The rear assembly is yawed 180°, including the 2 mm optical offset.
    face = (clamp_face_x + outward*.0022469, outward*.002, beam_z)
    return face, (outward, 0., 0.), RANGEFINDER_HEAD_SIZE


RANGEFINDER_MOUNTS = {
    # Exterior planes of the two identical CAD jaws. The rear sits 0.897 mm lower.
    "fore_aft": (_fore_aft_rangefinder(.1064731, -.0215, 1.),
                 _fore_aft_rangefinder(-.0729510, -.022397, -1.)),
    # The side pocket's rear wall is at |y|=104.517 mm, the cover rim at
    # 111.017 mm. The PCB stands vertically, centred at z=-22.4 mm in its
    # 15.3 × 21.2 mm pocket. Its optical window is 2 mm below this centre.
    "sides": tuple(((.0000008, side*.112767, -.0244), (0., side, 0.), RANGEFINDER_HEAD_SIZE)
                   for side in (1., -1.)),
}
# The side cover's convex contact envelope ends behind the calibrated optical exit.
SIDE_RANGEFINDER_GUARD_CENTER = (0., .10877, -.0184)
SIDE_RANGEFINDER_GUARD_HALF_SIZE = (.01565, .00225, .0214)
CAMERA_AIM = (.9063078, 0., -.4226183)
CAMERA_UP = (-CAMERA_AIM[2], 0., CAMERA_AIM[0])
# Front rim of the CAD mount, measured along its +Z axis from the housing centre.
CAMERA_FRAME_FRONT_Z = .02522367
# The original optical datum is about 2 mm in front of that rim. Seat the Pro
# on the rim plane, with the full lens protrusion ahead of the front panel.
_CAMERA_FRAME_AXIS_DATUM = (.06107009, 0., .16957636)
CAMERA_AXIAL_SHIFT = CAMERA_FRAME_FRONT_Z + MAIXCAM_CENTER[2] + PRO_CAMERA_LENS_PROTRUSION
CAMERA_ORIGIN = tuple(p + CAMERA_AXIAL_SHIFT*d for p, d in zip(_CAMERA_FRAME_AXIS_DATUM, CAMERA_AIM))
# Stand-alone IMU hot-glued to the horizontal grey camera mounting flange.
STARSHIP_YELLOW_RANGE = .150
IMU_POS = (.019, .008, .15321055 + .003)


def mounted_devices():
    devices = [
        {"kind": "laser", **RANGEFINDER, "ray": {"pos": pos, "dir": aim},
         **({"housing_roll": -math.pi/2} if mount == "sides" else {})}
        for mount, heads in RANGEFINDER_MOUNTS.items() for pos, aim, _ in heads
    ]
    camera = CAMERA_MODELS[PRO_CAMERA]
    devices.extend((
        {"kind": "tag", "model": PRO_CAMERA, "upright": True, "fps": camera.fps,
         "ray": {"pos": CAMERA_ORIGIN, "dir": CAMERA_AIM},
         "housing_size": camera.size, "housing_center": camera.center},
        {"kind": "imu", "pos": IMU_POS},
    ))
    for side in (-1, 1):
        px, py, pz = EDGE_OPENINGS["body"]
        collar, direction = FAR_PROBE_FACES[side]
        face = tuple(p + (FAR_NUT_THICKNESS + FAR_LENS_LIP)*d for p,d in zip(collar,direction))
        devices.extend((
            {"kind": "edge", **FLAT_EDGE_SWITCH, "housing_roll": 0. if side == 1 else 3.141592653589793,
             "ray": {"pos": (px, side*py, pz), "dir": (0., 0., -1.)}},
            {"kind": "edge_yellow", **YELLOW_SWITCH, "switch_range_m": STARSHIP_YELLOW_RANGE,
             "ray": {"pos": face, "dir": direction}},
        ))
    return devices

HARNESS_DEVICES = {
    "lidar": "lidar/body", "camera": "tag/body", "imu": "imu/body",
    "near_left": "edge/body/1", "near_right": "edge/body/2",
    "far_left": "edge_yellow/shovel/1", "far_right": "edge_yellow/shovel/2",
    "激光测距传感器前下固定-1": "laser/fore_aft/1",
    "激光测距传感器前下固定-2": "laser/fore_aft/2",
    "激光连接件整装配体-2": "laser/sides/1",
    "激光连接件整装配体-1": "laser/sides/2",
    "_电机-1": "motor/rear_right", "_电机-2": "motor/front_right",
    "_电机-3": "motor/rear_left", "_电机-4": "motor/front_left",
}

@cache
def wire_cables():
    path = MODEL_DIR / f"starship-wiring-{WIRING_VERSION}.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    main_power = main_power_sources({"tractionRegulator": "24v", "distribution": "pdb"},
                                    ((r["source"], r["target"]) for r in rows if r["source"] != "controller"))
    cables = []
    for row in rows:
        source, target = row["source"], row["target"]
        device = HARNESS_DEVICES.get(target, target)
        power = source != "controller"
        if device == "tag/body" and power:
            continue  # The installed Pro carries its own battery.
        gauge = wire_gauge(source, device, power=power, main_power=main_power)
        points = tuple(Point(point["frame"], tuple(point["pos"])) for point in row["points"])
        if device == "tag/body":
            camera = CAMERA_MODELS[PRO_CAMERA]
            socket, outward = camera.data
            terminal = tuple(a+b for a, b in zip(camera.center, socket))
            lead = tuple(p + .007*d for p, d in zip(terminal, outward))
            axes = camera_axes(CAMERA_AIM)
            # Rise outside the right rail before turning onto the front socket.
            side = .042
            bends = ((side, lead[1], -.040), (side, lead[1], lead[2]), lead, terminal)
            upper = tuple(Point("body", tuple(origin + sum(v*axis[i] for v, axis in zip(bend, axes))
                                              for i, origin in enumerate(CAMERA_ORIGIN))) for bend in bends)
            points = (*points[:3], Point("body", (.0175, side, .110)), *upper)
        cables.append(Cable(source, target, source, device, gauge, WIRE_DIAMETERS[gauge], row["strands"],
                            0., points, power=power))
    # Both board leads join inside the guards. The existing supply route then
    # continues to the switch as its factory three-core jacketed cable.
    splice_points = {"near_right": (8, 10), "near_left": (9, 9),
                     "far_right": (3, 3), "far_left": (3, 4)}
    for target, (power_start, signal_end) in splice_points.items():
        power = next(c for c in cables if c.target == target and c.power)
        index = next(i for i, c in enumerate(cables) if c.target == target and not c.power)
        signal = cables[index]
        cables[index] = replace(signal, points=signal.points[:signal_end] + power.points[power_start:])
    return install_switch_leads(cables, {HARNESS_DEVICES[target] for target in splice_points})

@cache
def drive_feed():
    loads = {"battery": BATTERIES["high"], "drive": motor_driver_component("torque"),
             "controller": BOARDS["stm32h7"], "tractionRegulator": MODULES["24v"], "logicRegulator": MODULES["5v"],
             "distribution": replace(MODULES["pdb"], input_ranges=((5., 5.),))}
    feeds, resistances = {}, {}
    for cable in wire_cables():
        if not cable.power or cable.end_device.startswith("motor/") or cable.start_device.endswith("/wire-junction"):
            continue
        device = cable.end_device.removesuffix("/wire-junction")
        if device not in loads:
            _, current, volts = SENSOR_WIRING[device.split("/", 1)[0]]
            loads[device] = Component((), 0., (volts,), current)
        feeds[device] = cable.start_device
        if cable.gauge == "awg15":
            resistances[device] = AWG15_LOOP_OHMS_PER_M * (length([p.pos for p in cable.points]) + cable.slack)
    return check_supply(loads, feeds, resistances)


# Bridge the seam between the front guard and the deck. The lower surface starts
# above the lidar scan plane and the fixed lower rangefinder opening.
FRONT_GUARD_FILL_WIDTH = .248
FRONT_GUARD_FILL_PROFILE = ((.094, .022), (.115, .022), (.120, .032),
                            (.114, .048), (.094, .048))

# Front, right and left upper guards, from the aligned SolidWorks GLB.
# The simplified hull vertices are in metres in the chassis frame. They were
# selected with a 1 mm plane tolerance; holes and concavities are filled.
UPPER_GUARDS = {
    "guard_front": (
        (0.0971015377, -0.135438385, 0.0484819616),
        (0.136944635, -0.129354479, 0.0652292891),
        (0.135059944, -0.102819951, 0.0748180857),
        (0.113104908, 0.12474863, 0.0260970814),
        (0.154915361, 0.121342955, 0.0489779337),
        (0.135059944, 0.102793595, 0.0748180857),
        (0.118196888, -0.117170068, 0.0260970814),
        (0.0971015377, 0.135412035, 0.0484819616),
        (0.155080689, -0.118707599, 0.0485811549),
        (0.0971015377, -0.124774995, 0.0260970814),
        (0.139341837, 0.128484962, 0.0661055072),
        (0.0971015377, 0.12474863, 0.0260970814),
        (0.144979386, -0.132611336, 0.0466468631),
        (0.142499527, 0.132899103, 0.045621855),
        (0.146219326, -0.120724561, 0.0677256843),
        (0.14689715, 0.118086075, 0.0675603597),
        (0.113104908, -0.126808467, 0.0275849996),
        (0.151526226, 0.128567619, 0.0487795452),
        (0.151526226, -0.128593983, 0.0487795452),
        (0.113104908, 0.131163208, 0.0332886799),
        (0.0971015377, -0.131404491, 0.0337185225),
        (0.0971015377, 0.131163208, 0.0332886799),
        (0.118196888, 0.117838083, 0.0260970814),
        (0.138498685, -0.10491957, 0.0748180857),
        (0.138498685, 0.104893213, 0.0748180857),
        (0.145078583, 0.12314499, 0.067659553),
        (0.143491475, -0.125337096, 0.0673619693),
        (0.113104908, -0.131404491, 0.0337185225),
        (0.14737658, 0.131725309, 0.047539614),
        (0.154254062, -0.123981448, 0.0491432565),
        (0.113104908, -0.124774995, 0.0260970814),
        (0.152551232, 0.111473111, 0.0462335533),
    ),
    "guard_right": (
        (-0.0917526978, -0.139447361, 0.0733137205),
        (-0.0698694486, -0.145765603, 0.110612087),
        (-0.0917526978, -0.139528066, 0.0657156892),
        (0.0971372974, -0.105850004, 0.029800877),
        (-0.0917526978, -0.105850004, 0.029800877),
        (0.0971372974, -0.138328984, 0.0465419069),
        (0.0971372974, -0.129324347, 0.0733137205),
        (-0.0917526978, -0.131088376, 0.0304234773),
        (0.0971372974, -0.126199812, 0.026745528),
        (0.0971372974, -0.139447361, 0.0733137205),
        (-0.0836819607, -0.130846247, 0.0870685727),
        (-0.00982311847, -0.133878544, 0.0972031206),
        (-0.0917526978, -0.129324347, 0.0733137205),
        (-0.0917526978, -0.126199812, 0.026745528),
        (-0.0917526978, -0.137406617, 0.0423335955),
        (-0.0749540228, -0.136495769, 0.101953335),
        (0.0971372974, -0.13473174, 0.0354273394),
        (-0.0435242403, -0.138640285, 0.10473197),
        (0.0971372974, -0.117852353, 0.026745528),
        (-0.0917526978, -0.117852353, 0.026745528),
        (0.0971372974, -0.106115185, 0.0324526951),
    ),
    "guard_left": (
        (0.0175943476, 0.139729545, 0.0910808891),
        (0.0971372974, 0.129329816, 0.0733137205),
        (0.0971372974, 0.13945283, 0.0733137205),
        (-0.0917526978, 0.12620528, 0.026745528),
        (0.0971372974, 0.12620528, 0.026745528),
        (-0.0917526978, 0.105913125, 0.031968452),
        (-0.0698694486, 0.145771071, 0.110612087),
        (0.0971372974, 0.10585548, 0.031449616),
        (-0.0917526978, 0.13945283, 0.0733137205),
        (0.0971372974, 0.137412086, 0.0423335955),
        (-0.0917526978, 0.137412086, 0.0423335955),
        (-0.0850770372, 0.130448192, 0.0846934691),
        (-0.00982311847, 0.133872494, 0.0972031206),
        (-0.0758302707, 0.135555819, 0.100466006),
        (-0.0917526978, 0.129329816, 0.0733137205),
        (-0.0917526978, 0.10585548, 0.029800877),
        (0.0971372974, 0.133053884, 0.0327409357),
        (-0.0917526978, 0.133053884, 0.0327409357),
        (0.0971372974, 0.117846295, 0.026745528),
        (0.0971372974, 0.10585548, 0.029800877),
        (-0.0435242403, 0.138634235, 0.10473197),
        (-0.0917526978, 0.117846295, 0.026745528),
    ),
}

