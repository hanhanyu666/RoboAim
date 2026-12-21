"""First-order model of the 2026 reference car's regulated four-motor drive."""

from functools import cache
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

BUS_VOLTS = 24.
BUS_AMPS = 30.
PWM_LIMIT = .80
NO_LOAD_RAD_S = 1100 * math.tau / 60
NO_LOAD_AMPS = 1.4  # Midpoint of the supplier's 1.2–1.6 A interval.
STALL_AMPS = 91.
STALL_TORQUE = 16.
RESISTANCE = BUS_VOLTS / STALL_AMPS
BACK_EMF = (BUS_VOLTS - NO_LOAD_AMPS * RESISTANCE) / NO_LOAD_RAD_S
TORQUE_PER_AMP = STALL_TORQUE / STALL_AMPS
GEAR_DRAG = TORQUE_PER_AMP * NO_LOAD_AMPS / NO_LOAD_RAD_S
VELOCITY_BIAS = -TORQUE_PER_AMP * BACK_EMF / RESISTANCE - GEAR_DRAG
# Effective short-brake damping at zero PWM. Replace after a coast-down measurement.
BRAKE_FRACTION = .55
MODEL = "deke-z390-1100"
MOTOR_MASS = .172
HOUSING_SECTIONS = (2, 3)


@cache
def motor_hulls():
    return json.loads((Path(__file__).with_name("assets") / f"{MODEL}.json").read_text("utf-8"))


def motor_anchor(x, track, wheel_half_width, side):
    sign = 1 if side == "left" else -1
    return (x, sign * (track - wheel_half_width), -.025)


@cache
def local_motor_bounds():
    vertices = [v for section in motor_hulls() for v in section["vertices"]]
    return tuple((min(axis), max(axis)) for axis in zip(*vertices))


def motor_limits(axle, track, wheel_half_width):
    (xmin, xmax), (ymin, ymax), _ = local_motor_bounds()
    anchor_y = track - wheel_half_width
    width = max(abs(anchor_y+ymin), abs(anchor_y+ymax))
    return (-axle + xmin, axle + xmax), (-width, width)


def install_motor(assets, body, name, anchor, side, collision):
    # The gearbox shaft intentionally enters its own wheel hub.
    sign = 1 if side == "left" else -1
    quat = "1 0 0 0" if side == "left" else "0 1 0 0"
    for index, hull in enumerate(motor_hulls()):
        shape = f"{MODEL}-{index}"
        if assets.find(f"mesh[@name='{shape}']") is None:
            vertices = " ".join(str(v) for point in hull["vertices"] for v in point)
            faces = " ".join(str(v) for face in hull["faces"] for v in face)
            ET.SubElement(assets, "mesh", name=shape, vertex=vertices, face=faces)
        ET.SubElement(body, "geom", name=f"{name}_motor_{index}", type="mesh", mesh=shape,
                      pos=" ".join(map(str, anchor)), quat=quat, mass="0", **collision)
    # Retain the calibrated mass distribution independently of tessellation.
    x, y, z = anchor
    ET.SubElement(body, "geom", name=name+"_drive", type="box", mass=str(MOTOR_MASS),
                  pos=f"{x+.0149} {y-sign*.0286} {z}", size=".0235 .041 .015",
                  group="5", contype="0", conaffinity="0")


def winding_current(voltage, duty, speed):
    if not duty:
        return -BRAKE_FRACTION * BACK_EMF * speed / RESISTANCE
    return (voltage * duty - BACK_EMF * speed) / RESISTANCE


def draw_at(voltage, duties, speeds):
    amps = tuple(winding_current(voltage, duty, speed) for duty, speed in zip(duties, speeds))
    return sum(max(0., duty * amp) for duty, amp in zip(duties, amps)), amps


def regulated_supply(duties, speeds, current_limit, bus_volts=BUS_VOLTS, wire_resistance=0.):
    if current_limit <= 0. or bus_volts <= 0.:
        duties = (0.,) * len(duties)
        return bus_volts, 0., draw_at(bus_volts, duties, speeds)[1], duties

    # This is the physical voltage at the current limit. Limit the common
    # PWM scale there so the left/right steering ratio stays intact.
    low = max(0., bus_volts - current_limit * wire_resistance)
    if draw_at(low, duties, speeds)[0] > current_limit:
        peak = max(map(abs, duties))
        proportions = tuple(duty / peak for duty in duties)
        allowed, requested = 0., max(1., peak)
        for _ in range(20):
            scale = (allowed + requested) / 2
            scaled = tuple(duty * scale for duty in proportions)
            if draw_at(low, scaled, speeds)[0] <= current_limit:
                allowed = scale
            else:
                requested = scale
        duties = tuple(duty * allowed for duty in proportions)

    current, amps = draw_at(bus_volts, duties, speeds)
    if current * wire_resistance <= 1e-9:
        return bus_volts, current, amps, duties
    # On one conducting branch current is affine in voltage. Fall back to a
    # load-line solve if the voltage drop changes which motors draw power.
    slope = sum(duty*duty / RESISTANCE for duty, amp in zip(duties, amps) if duty*amp > 0.)
    voltage = max(low, bus_volts - current*wire_resistance / (1. + slope*wire_resistance))
    current, amps = draw_at(voltage, duties, speeds)
    if abs(voltage + current*wire_resistance - bus_volts) < 1e-8:
        return voltage, current, amps, duties
    high = bus_volts
    for _ in range(16):
        mid = (low + high) / 2
        current, _ = draw_at(mid, duties, speeds)
        if mid + current*wire_resistance <= bus_volts:
            low = mid
        else:
            high = mid
    current, amps = draw_at(low, duties, speeds)
    return low, current, amps, duties


def torque_parameters(voltage, duty):
    if not duty:
        return 0., -GEAR_DRAG - BRAKE_FRACTION * TORQUE_PER_AMP * BACK_EMF / RESISTANCE
    return TORQUE_PER_AMP * voltage * duty / RESISTANCE, VELOCITY_BIAS
