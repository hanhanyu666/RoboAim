from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
import math
import re

from .design import bounded, mounted_vector, moved, object_fields, position, quarter_turn, vector
from .inspection import report
from .power_supply import (BATTERY_PACKS, DEFAULT_EFFICIENCY, HIGH_BATTERY, LIGHT_BATTERY, OFF_RAIL,
                           PACK_FULL_V, DriveFeed, PowerStep)


WIRE_DIAMETERS = {"awg15": .0032, "dupont": .0015}
SWITCH_JACKET_DIAMETER = .005
SWITCH_LEAD_DIAMETER = WIRE_DIAMETERS["dupont"]
SWITCH_JACKET_MASS_PER_METRE = .017
PDB_TAP_COUNT = 15
PDB_PIN_PITCH = .00254
PDB_ROW_SPAN = .005


@dataclass(frozen=True)
class Supply:
    minimum: float
    nominal: float
    maximum: float
    amps: float


@dataclass(frozen=True)
class Component:
    size: tuple
    mass: float
    input_ranges: tuple = ()
    current: float = 0.
    supply: Supply | None = None
    pass_through: float | None = None
    efficiency: float = DEFAULT_EFFICIENCY


# Starship-mounted parts use the solid CAD bodies. The separately routed
# external leads are not counted a second time in the device envelope.
BOARDS = {
    "stm32h7": Component((.06688, .04064, .005), .020, ((3.15, 3.45), (4.75, 5.25)), .15),
    "stm32f103": Component((.053, .023, .005), .008, ((3.15, 3.45), (4.75, 5.25)), .055),
}
BATTERIES = {
    # Installed envelope specified by the team for the 2026 battery.
    "high": Component((.073, .065, .044), .480, supply=Supply(18., 21.6, PACK_FULL_V, HIGH_BATTERY.amps)),
    "light": Component((.068, .056, .037), .320,
                       supply=Supply(LIGHT_BATTERY.cutoff_voltage, 21.6, PACK_FULL_V, LIGHT_BATTERY.amps)),
}
MODULES = {
    "24v": Component((.100, .080, .039), .500, ((10., 36.),), supply=Supply(24., 24., 24., 35.),
                      efficiency=.95),
    "5v": Component((.048, .025, .020), .045, ((8., 60.),), supply=Supply(5., 5., 5., 2.)),
    "3v3": Component((.043, .021, .014), .012, ((4.5, 35.),), supply=Supply(3.3, 3.3, 3.3, 1.)),
    "pdb": Component((.070, .025, .0186), .020, ((6., 36.),), pass_through=30.),
    "pdb-dual": Component((.070, .025, .0186), .032, ((3.15, 36.),), pass_through=30.),
    "luckfox-board": Component((.029, .021, .0045), .005, ((4.75, 5.25),), .30),
}
# The four 5 mm holes in the solid 24 V converter flanges, relative to the
# housing centre with its 100 mm side along X.
REGULATOR_24V_HOLES = tuple((x, y) for x in (-.024, .024) for y in (-.035, .035))

# Fixed selections from the controllers' alternate functions. Ports which use
# the same pin cannot be selected together.
PIN_BANKS = {
    "stm32h7": {
        # USART1–3, UART4–5, USART6 and UART7–8 in Starship's H743 wiring.
        # Each pair is TX then RX. The first four PWM pins are its TIM1 drive outputs.
        "uart": ("PB14 PB15", "PA2 PA3", "PB10 PB11", "PA0 PA1", "PB13 PB12",
                 "PC6 PC7", "PE8 PE7", "PE1 PE0"),
        "i2c": ("PB6 PB7", "PB10 PB11"),
        "adc": (*[f"PA{i}" for i in range(8)], "PB0", "PB1", *[f"PC{i}" for i in range(6)]),
        "pwm": ("PE9", "PE11", "PE13", "PE14", "PB0", "PB1", "PA8", "PA11"),
        "gpio": (*[f"PD{i}" for i in range(4, 16)], "PE2", "PE3", "PE4", "PE5"),
        "encoder": ("PA0 PA1", "PA6 PA7", "PB6 PB7", "PD12 PD13"),
    },
    "stm32f103": {
        "uart": ("PA9 PA10", "PA2 PA3", "PB10 PB11"),
        "i2c": ("PB6 PB7", "PB10 PB11"),
        "adc": (*[f"PA{i}" for i in range(8)], "PB0", "PB1"),
        # Reserve TIM1 for drive PWM. TIM2–4 can then decode encoders.
        "pwm": ("PA8", "PA11", "PA9", "PA10"),
        "gpio": (*[f"PA{i}" for i in range(12)], "PB0", "PB1", *[f"PB{i}" for i in range(5, 16)]),
        "encoder": ("PA0 PA1", "PA6 PA7", "PB6 PB7"),
    },
}
# Blue Pill header order from the USB end. Non-signal positions are reserved.
F103_HEADERS = {
    "left": (None, None, None, None, *[f"PA{i}" for i in range(8)],
             "PB0", "PB1", "PB10", "PB11", None, None, None, None),
    "right": (None, None, None, "PB9", "PB8", "PB7", "PB6", "PB5", None, None, None, None,
              "PA11", "PA10", "PA9", "PA8", "PB15", "PB14", "PB13", "PB12"),
}
F103_PIN_POSITIONS = {
    pin: (face, (index - (len(row) - 1)/2) * .00254)
    for face, row in F103_HEADERS.items()
    for index, pin in enumerate(row) if pin is not None
}

# Expected continuous load on the bench, in amperes. These are simulation
# profiles for the SDK devices, which do not identify an exact sensor SKU.
SENSOR_WIRING = {
    "adc": ("adc", .035, (4.5, 5.5)),
    "gray": ("gpio", .020, (3.15, 5.5)),
    "edge": ("gpio", .012, (4.5, 5.5)),
    "edge_yellow": ("gpio", .012, (4.5, 5.5)),
    "laser": ("uart", .040, (4.5, 5.5)),
    "lidar": ("uart", .25, (4.75, 5.25)),
    "tag": ("uart", .30, (4.75, 5.25)),
    "camera": ("uart", .30, (4.75, 5.25)),
    "imu": ("uart", .015, (3.15, 5.5)),
    "power": ("i2c", .010, (3.15, 5.5)),
    "encoder": ("encoder", .012, (3.15, 5.5)),
}
FLAT_EDGE_SWITCH = {"model": "starship-black-edge", "housing_size": (.0258, .020, .009)}
# Side pigtail at the housing boundary, measured from the sensing face.
FLAT_EDGE_LEAD = (-.00343, FLAT_EDGE_SWITCH["housing_size"][1] / 2, -.00725)
GRAY_PROBE = {"model": "arena-gray", "housing_size": (.011, .019, .006)}
FLAT_EDGE_RANGE = .040
# Module coordinates are side, up and forward. The ray starts at the head's optical face.
RANGEFINDER_HEAD_SIZE = (.008, .008, .008)
RANGEFINDER_PCB_SIZE = (.021, .015, .003)
RANGEFINDER_PCB_OFFSET = (-.002, 0., -.00275)
RANGEFINDER = {"model": "starship-rangefinder", "housing_size": RANGEFINDER_HEAD_SIZE, "upright": True,
               "retained_board": {"center": RANGEFINDER_PCB_OFFSET,
                                  "half_size": tuple(v/2 for v in RANGEFINDER_PCB_SIZE),
                                  # Installed PCB and component envelope at the three jaw heights.
                                  "sections": (
                                      {"center": (-.002, 0., -.00375), "half_size": (.0105, .0075, .0005)},
                                      {"center": (-.004025, 0., -.00275), "half_size": (.008475, .0075, .0005)},
                                      {"center": (-.004025, 0., -.00175), "half_size": (.008475, .004875, .0005)},
                                  )}}


def board_sections(board):
    return board.get("sections", (board,))


def pcb_suffix(index):
    return "_pcb" if index == 0 else f"_pcb_{index}"


# The owner specifies 68 mm from optical face to cable end on both vehicles.
# Calibrated to a close fit in the 18 mm CAD bores. Flexible leads are routed separately.
YELLOW_PROBE_RADIUS = .00875
YELLOW_PROBE_LENGTH = .068
LOCKNUT_THICKNESS = .003
LOCKNUT_RADIUS = .012
YELLOW_SWITCH = {"model": "yellow-68-cad", "housing_size": (2*YELLOW_PROBE_RADIUS, 2*YELLOW_PROBE_RADIUS, YELLOW_PROBE_LENGTH)}
YELLOW_DEFAULT_RANGE = .125
YELLOW_MIN_RANGE, YELLOW_MAX_RANGE = .070, .300
OPTICAL_SIZES = {
    "edge": FLAT_EDGE_SWITCH["housing_size"],
    "gray": GRAY_PROBE["housing_size"], "adc": (.04451, .018912, .02159),
    "laser": RANGEFINDER_HEAD_SIZE, "tag": (.036, .026, .019), "camera": (.036, .026, .019),
}
# Mounting ears on the national Sharp module. Coordinates are in the ADC mesh
# frame, centred in depth. The two holes are 37 mm apart along the case.
ADC_SCREWS = ((-.018498, 0., -.010795), (.018498, 0., -.010795))
# Radius and axial extent from the flange seat for the low-profile M3 fixings.
ADC_M3_FITTINGS = (
    ("shaft", .0015, -.008, .0015),
    ("head", .00265, .0015, .0032),
    ("nut", .00315, -.008, -.0055),
)
BOARD_SIZES = {"imu": (.017, .014, .006), "power": (.028, .019, .006)}
# STL-06NBJ datasheet section 5.1. The window is 7.7 mm from the
# rotating cap's outer end. Ray positions mark the centre of the window.
LIDAR_MODEL = "stl-06nbj"
LIDAR_RADIUS = .01930
LIDAR_HEIGHT = .03350
LIDAR_WINDOW_FROM_CAP = .00770
# Four bores in the attached flange and matching Starship mounting plate.
LIDAR_SCREWS = tuple((x,y,LIDAR_HEIGHT/2) for x in (-.0141,.0141) for y in (-.0141,.0141))
LIDAR_MIN_RANGE, LIDAR_MAX_RANGE = .030, 12.
# The connector is on the fixed housing, 3.35 mm from the flange.
LIDAR_SOCKET = (-.01739, 0., LIDAR_HEIGHT - LIDAR_WINDOW_FROM_CAP - .00335)


def lidar_bottom(orientation):
    return -(LIDAR_HEIGHT - LIDAR_WINDOW_FROM_CAP if orientation == "upright" else LIDAR_WINDOW_FROM_CAP)


# The mounting footprint is taken from Starship's board. Height includes terminals.
MOTOR_DRIVER_SIZE = (.09714, .05290, .005)
MOTOR_DRIVER_MASS = .055
# Controller envelope already rendered on the low-profile practice car.
PRACTICE_CONTROLLER_POS = (-.033, -.068, -.009)
PRACTICE_CONTROLLER_SIZE = (.040, .023, .002)
AWG15_LOOP_OHMS_PER_M = .021
MOTOR_CHANNELS = ("front_left", "front_right", "rear_left", "rear_right")
ID = re.compile(r"[a-z][a-z0-9_]{0,23}")
RESERVED = {"body", "shovel", "battery", "drive", "controller"}
MAX_WIRES = 1024
MAX_WAYPOINTS = 256
MAX_MODULES = 64
FACES = {"front": (1., 0.), "rear": (-1., 0.), "left": (0., 1.), "right": (0., -1.)}


@dataclass(frozen=True)
class Module:
    id: str
    kind: str
    pos: tuple
    size: tuple
    mass: float
    yaw: float
    mount: int
    roll: float = 0.
    pitch: float = 0.


@dataclass(frozen=True)
class Point:
    frame: str
    pos: tuple


@dataclass(frozen=True)
class Port:
    device: str
    role: str
    protocols: tuple
    point: Point
    direction: tuple
    pins: tuple = ()
    minimum_lead: float = 0.
    strand_span: tuple = ()


@dataclass(frozen=True)
class SensorHousing:
    id: str
    frame: str
    pos: tuple
    size: tuple
    direction: tuple = (0., 0., 1.)
    yaw: float = 0.
    upright: bool = False
    roll: float = 0.


@dataclass(frozen=True)
class Cable:
    source: str
    target: str
    start_device: str
    end_device: str
    gauge: str
    diameter: float
    strands: int
    slack: float
    points: tuple
    power: bool = False
    jacket_diameter: float = 0.
    wire_color: str = ""
    ribbon_width: float = 0.
    source_span: tuple = ()
    target_span: tuple = ()

    @property
    def radius(self):
        # A factory jacket is one round cable. Separate conductors run side by side.
        return (self.ribbon_width or self.jacket_diameter or self.diameter * self.strands) / 2

    @property
    def mass_per_metre(self):
        core = .005 if self.ribbon_width else .043 if self.gauge == "awg15" else .002 * self.strands
        return core + (SWITCH_JACKET_MASS_PER_METRE if self.jacket_diameter else 0.)


@dataclass(frozen=True)
class Hardware:
    modules: tuple
    cables: tuple
    drive_voltage: float
    drive_limit: float
    drive_resistance: float
    cable_mass: float
    standoffs: dict = field(default_factory=dict)
    fasteners: dict = field(default_factory=dict)
    drive_feed: DriveFeed | None = None

    def public(self):
        data = asdict(self)
        del data["drive_feed"]
        return data


def route_points(cable, hinge, angle):
    return tuple(moved(p.pos, hinge, angle) if p.frame == "shovel" else p.pos for p in cable.points)


def length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def switch_leads(power, signal, jacket):
    """Turn the two electrical connections into physical wires and their common lead."""
    end_device = power.end_device
    common = 0
    if jacket:
        for a, b in zip(reversed(power.points), reversed(signal.points)):
            if a != b:
                break
            common += 1
    # Both ports share a cable exit. To keep a longer jacket, share the last waypoints.
    split = end_device
    jacket_slack = 0.
    trunk = ()
    if common >= 2:
        split = f"{end_device}/wire-junction"
        points = power.points[-common:]
        if len({p.frame for p in points}) > 1:
            jacket_slack = min(power.slack, signal.slack)
        trunk = (Cable(split, power.target, split, end_device, "dupont", SWITCH_LEAD_DIAMETER, 3,
                       jacket_slack, points, power=True, jacket_diameter=SWITCH_JACKET_DIAMETER),)
    def branch(cable, color, offset):
        points = cable.points[:len(cable.points) - common + 1] if trunk else cable.points
        shifted = []
        for i, point in enumerate(points):
            if cable.source_span and i < 2:
                shift = tuple(v * (.5 if color == "red" else -.5) for v in cable.source_span)
            else:
                shift = (0., offset if i < len(points)-1 else 0., 0.)
            shifted.append(Point(point.frame, tuple(v+d for v, d in zip(point.pos, shift))))
        return replace(cable, end_device=split, points=tuple(shifted), slack=cable.slack-jacket_slack,
                       gauge="dupont", diameter=SWITCH_LEAD_DIAMETER, strands=1, wire_color=color, source_span=())

    return (branch(power, "red", SWITCH_LEAD_DIAMETER),
            branch(power, "black", -SWITCH_LEAD_DIAMETER), branch(signal, "white", 0.), *trunk)


def install_switch_leads(cables, switch_devices, bare_devices=()):
    pairs = defaultdict(dict)
    for cable in cables:
        if cable.end_device in switch_devices:
            pairs[cable.end_device][cable.power] = cable
    converted = []
    for cable in cables:
        pair = pairs.get(cable.end_device)
        if not pair or len(pair) != 2:
            converted.append(cable)
        elif cable.power:
            converted.extend(switch_leads(cable, pair[False], cable.end_device not in bare_devices))
    return tuple(converted)


def mounted_module(name, kind, pos, yaw, mount, component, design, *, roll=0., pitch=0.):
    if type(mount) is not int or not 0 <= mount < len(design.parts) or design.parts[mount].frame != "body":
        raise ValueError(f"hardware {name}: mount must be the index of a chassis part")
    if any(mount in bearing.screws for bearing in design.shovel_bearings):
        raise ValueError(f"hardware {name}: mount must be a chassis surface, not a bearing screw")
    return Module(name, kind, pos, component.size, component.mass, yaw, mount, roll, pitch)


def read_module(name, raw, choices, design, *, extra_fields=()):
    object_fields(raw, ("kind", "pos", "mount"), f"hardware {name}", optional=("yaw", "roll", "pitch", *extra_fields))
    kind = raw["kind"]
    if not isinstance(kind, str) or kind not in choices:
        raise ValueError(f"hardware {name}: select one of {', '.join(choices)}")
    return mounted_module(name, kind, position(raw["pos"], -.15, .30, f"{name}.pos"),
                          bounded(raw.get("yaw", 0), -math.pi, math.pi, f"{name}.yaw"),
                          raw["mount"], choices[kind], design,
                          roll=quarter_turn(raw.get("roll", 0), f"{name}.roll"),
                          pitch=quarter_turn(raw.get("pitch", 0), f"{name}.pitch"))


def placed_port(module, role, local_pos, normal, protocol=(), pins=(), *, minimum_lead=0., strand_span=()):
    angles = (module.roll, module.pitch, module.yaw)
    pos = tuple(a + b for a, b in zip(module.pos, mounted_vector(local_pos, *angles)))
    direction = mounted_vector(normal, *angles)
    span = mounted_vector(strand_span, *angles) if strand_span else ()
    return Port(module.id, role, protocol, Point("body", pos), direction, pins, minimum_lead, span)


def module_port(module, role, face, along=0., protocol=(), pins=(), *, vertical=False):
    nx, ny = FACES[face]
    x = module.size[0] * (nx/2 if nx else along)
    y = module.size[1] * (ny/2 if ny else along)
    z = 0.
    normal = (nx, ny, 0.)
    if module.kind in BOARDS or module.kind == "motor_driver":
        z = module.size[2]/2 - (.0005 if role == "power_in" and not vertical else 0.)
    if vertical:
        x, y = x - .001*nx, y - .001*ny
        normal = (0., 0., 1.)
    return placed_port(module, role, (x, y, z), normal, protocol, pins)


def distribution_taps(module, bank):
    # The matching two rows are continuous rails, with a separate physical tap
    # for each pair of conductors. Dimensions are relative to the board centre.
    y = -.0055 if bank == 1 else .0055
    return tuple(placed_port(module, "power_out", ((PDB_TAP_COUNT//2 - i)*PDB_PIN_PITCH, y, .0013),
                             (0., 0., 1.), minimum_lead=.012, strand_span=(0., PDB_ROW_SPAN, 0.))
                 for i in range(PDB_TAP_COUNT))


# The Starship bracket centre relative to the lens in optical axes.
MAIXCAM_CENTER = (.00000064, -.01937853, -.02722388)
# The smaller 2025 housing, in its optical axes, including the lens protrusion.
MAIXCAM_2025_SIZE = (.0623, .0443, .01565)
MAIXCAM_2025_CENTER = (0., -.00185, -.007825)

PRO_CAMERA = "maixcam-pro-battery"
PRO_CAMERA_LENS_PROTRUSION = .0155
PRO_CAMERA_SCREW_CASE = "starship-pro-camera"
PRO_CAMERA_CASE_OFFSET = (MAIXCAM_CENTER[0], MAIXCAM_CENTER[1], -.04072367)
# The two housing bores and bottom-seat normal measured in the housing's optical axes.
PRO_CAMERA_CASE_HOLES = ((-.00000064, -.02897034, -.01783473), (-.00000064, -.02503999, -.00940607))
PRO_CAMERA_CASE_AXIS = (0., .90630777, -.42261829)
LUCKFOX_CAMERA = "luckfox"
LUCKFOX_BOARD = "luckfox-board"
LUCKFOX_SCREWS = tuple((x, y, -.012375) for x in (-.015, .015) for y in (-.015, .015))
RIBBON_WIDTH, RIBBON_THICKNESS = .010, .00025
CAMERA_CATALOGS = {
    "full": ("maixcam-pro", "maixcam-lite", LUCKFOX_CAMERA),
    "simple": ("maixcam-pro", LUCKFOX_CAMERA),
}


@dataclass(frozen=True)
class CameraHardware:
    size: tuple
    center: tuple
    mass: float
    fps: int
    # Local socket position and exit direction, from the housing centre.
    data: tuple
    power: tuple | None = None


CAMERA_MODELS = {
    PRO_CAMERA: CameraHardware((.06725, .05072, .035), (0., 0., -.0175), .070, 60,
                               ((.0298, -.010, .002), (0., 0., 1.))),
    PRO_CAMERA_SCREW_CASE: CameraHardware(
        (.07379872, .09585702, .06594735), PRO_CAMERA_CASE_OFFSET, .080, 60,
        ((.02979936, .00937853, .02522367), (0., 0., 1.))),
    "maixcam-lite": CameraHardware((.0245, .03556, .024), (0., -.0063, -.012), .014, 60,
                                   ((.007, -.01778, -.006), (0., -1., 0.)),
                                   ((-.005, -.01778, -.006), (0., -1., 0.))),
    LUCKFOX_CAMERA: CameraHardware((.038, .038, .02475), (0., 0., -.012375), .019, 15,
                                  ((0., -.019, -.0108), (0., 0., -1.))),
    "maixcam-2025": CameraHardware(MAIXCAM_2025_SIZE, MAIXCAM_2025_CENTER, .050, 60,
                                  ((.011, .006, -.007825), (0., 0., -1.)),
                                  ((-.011, .006, -.007825), (0., 0., -1.))),
}


def camera_axes(direction):
    magnitude = math.hypot(*direction)
    dx, dy, dz = (v / magnitude for v in direction)
    norm = math.hypot(dx, dy)
    side = (-dy/norm, dx/norm, 0.) if norm > 1e-7 else (0., 1., 0.)
    x, y, _ = side
    return side, (-dz*y, dz*x, dx*y-dy*x), (dx,dy,dz)


def rangefinder_axes(direction, roll):
    side, up, forward = camera_axes(direction)
    c, s = math.cos(roll), math.sin(roll)
    return (tuple(c*x+s*y for x,y in zip(side,up)),
            tuple(-s*x+c*y for x,y in zip(side,up)), forward)


def sensor_housings(sensor, design):
    name, kind = sensor["id"], sensor["kind"]
    frame = "shovel" if sensor["mount"] == "shovel" and design.hinge else "body"
    if kind == "encoder":
        # The feedback element is inside the motor. It exposes only its power and signal connectors.
        return []
    if kind in BOARD_SIZES:
        if "pos" not in sensor:
            return []  # Older fixed practice cars had only a virtual IMU.
        x, y, z = sensor["pos"]
        return [SensorHousing(name, frame, (x, y, z+.002), BOARD_SIZES[kind],
                              yaw=sensor.get("yaw", 0.))]
    if kind == "lidar":
        x, y, z = sensor["rays"][0]["pos"]
        bottom = lidar_bottom(sensor.get("orientation", "inverted"))
        return [SensorHousing(name, frame, (x, y, z + bottom + LIDAR_HEIGHT/2),
                              (LIDAR_RADIUS, LIDAR_HEIGHT))]
    rays = sensor.get("rays", ())
    if not rays:
        return []
    if sensor.get("model") in CAMERA_MODELS:
        ray, = rays
        axes = camera_axes(ray["dir"])
        center = tuple(p + sum(v*axis[i] for v,axis in zip(sensor["housing_center"],axes))
                       for i,p in enumerate(ray["pos"]))
        return [SensorHousing(name, frame, center, sensor["housing_size"], ray["dir"], upright=True)]
    if sensor.get("retained_board"):
        housings = []
        for i, ray in enumerate(rays, 1):
            roll = ray.get("roll", 0.)
            _, _, forward = rangefinder_axes(ray["dir"], roll)
            size = sensor["housing_size"]
            center = tuple(p - size[2]/2*d for p,d in zip(ray["pos"], forward))
            housings.append(SensorHousing(name if len(rays) == 1 else f"{name}/{i}", frame, center, size,
                                          forward, upright=True, roll=roll))
        return housings
    if kind == "edge_yellow":
        size, depth = (YELLOW_PROBE_RADIUS, YELLOW_PROBE_LENGTH), YELLOW_PROBE_LENGTH
    else:
        size = OPTICAL_SIZES[kind]
        depth = size[2]
    return [SensorHousing(name if len(rays) == 1 else f"{name}/{i}", frame,
                          tuple(p - depth/2*d for p, d in zip(ray["pos"], ray["dir"])),
                          size, ray["dir"], upright=kind == "adc", roll=ray.get("roll", 0.))
            for i, ray in enumerate(rays, start=1)]


def motor_terminal(design, channel):
    axle, side = channel.split("_")
    sign = 1 if side == "left" else -1
    # Starship's motor supply lead exits on the inboard face of each motor.
    pos = ((design.axle if axle == "front" else -design.axle) + .0265008,
           sign * (design.track - design.width/2 - .0663), -.0165)
    return Point("body", pos), (0., -sign, 0.)


def flat_edge_side_lead(ray, side):
    length = math.hypot(*ray["dir"])
    dx, dy, dz = (v / length for v in ray["dir"])
    if dz < -.999999999:
        along, across = (1., 0., 0.), (0., -1., 0.)
    else:
        c = 1. / (1. + dz)
        along = (1.-dx*dx*c, -dx*dy*c, -dx)
        across = (-dx*dy*c, 1.-dy*dy*c, -dy)
    sign = 1 if side == "left" else -1
    x, y, z = FLAT_EDGE_LEAD
    outward = tuple(sign * n for n in across)
    return (tuple(p+x*u+y*v+z*w for p, u, v, w in zip(ray["pos"], along, outward, ray["dir"])), outward)


def install_sensor_ports(ports, loads, sensor, design):
    name, kind = sensor["id"], sensor["kind"]
    protocol, current, voltage = SENSOR_WIRING[kind]
    frame = "shovel" if sensor["mount"] == "shovel" and design.hinge else "body"
    camera = CAMERA_MODELS.get(sensor.get("model"))
    if camera is not None:
        housing, = sensor_housings(sensor, design)
        axes = camera_axes(housing.direction)
        terminals = [("data", "data_in", (protocol,), camera.data)]
        if camera.power is not None:
            loads[name] = Component((), 0., (voltage,), current)
            terminals.append(("power", "power_in", (), camera.power))
        if sensor["model"] == LUCKFOX_CAMERA:
            terminals = [("csi", "ribbon_in", (sensor["processor"],), camera.data)]
        for suffix, role, signals, (socket, outward) in terminals:
            pos = tuple(p + sum(v*axis[i] for v, axis in zip(socket, axes))
                        for i, p in enumerate(housing.pos))
            direction = tuple(sum(v*axis[i] for v, axis in zip(outward, axes)) for i in range(3))
            ports[f"{name}.{suffix}"] = Port(name, role, signals, Point(frame, pos), direction)
        return
    if kind == "encoder":
        if "wheel" not in sensor:
            raise ValueError(f"hardware {name}: wire each encoder to a named wheel")
        axle, side = sensor["wheel"].split("_")
        sign = 1 if side == "left" else -1
        # The feedback cable exits the rear of the Z390, opposite its wheel output shaft.
        locations = [(((design.axle if axle == "front" else -design.axle) + .0175004,
                       sign * (design.track - design.width/2 - .0743), -.025), (0., -sign, 0.))]
    elif "pos" in sensor:
        yaw = sensor.get("yaw", 0.)
        direction = (-math.cos(yaw), -math.sin(yaw), 0.)
        x, y, z = (p + BOARD_SIZES[kind][0]/2*d for p, d in zip(sensor["pos"], direction))
        locations = [((x, y, z+.004), direction)]
    elif kind == "lidar" and sensor.get("rays"):
        ray = sensor["rays"][0]
        x, y, z = ray["pos"]
        dx, dy, _ = ray["dir"]
        rear, _, height = LIDAR_SOCKET
        direction = (-dx, -dy, 0.)
        if sensor.get("orientation") == "upright":
            height = -height
        locations = [((x + rear*dx, y + rear*dy, z + height), direction)]
    elif kind == "adc" and sensor.get("rays"):
        locations = []
        for ray in sensor["rays"]:
            roll = ray.get("roll", 0.)
            up = rangefinder_axes(ray["dir"], roll)[1] if roll or ray["dir"][2] else (0., 0., 1.)
            socket = tuple(p-.01579*f-.01240*u for p, f, u in zip(ray["pos"], ray["dir"], up))
            locations.append((socket, tuple(-u for u in up)))
    elif sensor.get("retained_board"):
        board = sensor["retained_board"]
        # The connector is on the exposed long end of the PCB, opposite the optical head.
        x, y, z = board["center"]
        terminal = (x - board["half_size"][0], y, z)
        locations = []
        for housing in sensor_housings(sensor, design):
            axes = rangefinder_axes(housing.direction, housing.roll)
            pos = tuple(p + sum(v*axis[i] for v,axis in zip(terminal,axes)) for i,p in enumerate(housing.pos))
            locations.append((pos, tuple(-v for v in axes[0])))
    elif kind == "edge" and sensor.get("lead_exit"):
        locations = [flat_edge_side_lead(ray, sensor["lead_exit"]) for ray in sensor["rays"]]
    elif sensor.get("rays"):
        depth = YELLOW_PROBE_LENGTH if kind == "edge_yellow" else OPTICAL_SIZES[kind][2]
        locations = [(tuple(p - depth*d for p, d in zip(ray["pos"], ray["dir"])),
                      tuple(-d for d in ray["dir"])) for ray in sensor["rays"]]
    else:
        raise ValueError(f"hardware {name}: declare the sensor's installation position")
    for index, (pos, direction) in enumerate(locations, start=1):
        device = name if len(locations) == 1 else f"{name}/{index}"
        loads[device] = Component((), 0., (voltage,), current)
        power_pos = data_pos = pos
        if kind == "lidar":
            # Separate the supply pair and UART pair in the four-pin socket.
            dx, dy, _ = direction
            pin_offset = -.0015 if sensor.get("orientation") == "upright" else .0015
            power_pos = (pos[0] - pin_offset*dy, pos[1] + pin_offset*dx, pos[2])
            data_pos = (pos[0] + pin_offset*dy, pos[1] - pin_offset*dx, pos[2])
        ports[f"{device}.power"] = Port(device, "power_in", (), Point(frame, power_pos), direction)
        ports[f"{device}.data"] = Port(device, "data_in", tuple(protocol.split()), Point(frame, data_pos), direction)


def cable_point(raw, design):
    if isinstance(raw, dict):
        object_fields(raw, ("frame", "pos"), "wire waypoint")
        if raw["frame"] != "shovel" or not design.hinge:
            raise ValueError("moving wire waypoint requires an articulated shovel")
        return Point("shovel", position(raw["pos"], -.30, .30, "wire waypoint"))
    return Point("body", position(raw, -.30, .30, "wire waypoint"))


def connector_lead(port, clearance):
    clearance = max(clearance, port.minimum_lead)
    return Point(port.point.frame, tuple(p + clearance*d for p, d in zip(port.point.pos, port.direction)))


def supply_node(device, port):
    """Keep a dual distribution board's electrical rails separate from its physical ID."""
    if device == "drive" and port == "drive.logic":
        return "drive/logic"
    if port in (f"{device}.in1", f"{device}.out1", f"{device}.in2", f"{device}.out2"):
        return f"{device}/{port[-1]}"
    return device


def main_power_sources(module_kinds, power_links):
    sources = {"battery"} | {name for name, kind in module_kinds.items() if kind == "24v"}
    distribution = defaultdict(set)
    for source, target in power_links:
        if module_kinds.get(target) in ("pdb", "pdb-dual"):
            distribution[source].add(target)
    remaining = list(sources)
    while remaining:
        downstream = distribution[remaining.pop()] - sources
        sources.update(downstream)
        remaining.extend(downstream)
    return sources


def wire_gauge(source, target, *, power, main_power):
    return "awg15" if power and (source in main_power or target.startswith("motor/")) else "dupont"


def read_cable(row, ports, design, connected, pins, shared, switch_devices, main_power, taps, tap_counts):
    object_fields(row, ("from", "to"), "hardware wire", optional=("via", "slack", "jacket"))
    src, dst = row["from"], row["to"]
    if any(not isinstance(n, str) or n not in ports for n in (src, dst)):
        raise ValueError(f"unknown wire port {src!r} -> {dst!r}")
    source, target = ports[src], ports[dst]
    if src in taps:
        tap = tap_counts[src]
        if tap >= len(taps[src]):
            raise ValueError(f"{src} has no free pair of pins")
        source = taps[src][tap]
    optical_switch = target.device in switch_devices
    if "jacket" in row and (not optical_switch or target.role != "power_in" or type(row["jacket"]) is not bool):
        raise ValueError("jacket must be true or false on an edge or edge_yellow power wire")
    if dst in connected or source.device == target.device:
        raise ValueError(f"invalid or duplicate connection to {dst}")
    i2c_key, signal_pins = None, ()
    roles = (source.role, target.role)
    ribbon = roles == ("ribbon_out", "ribbon_in") and target.protocols == (source.device,)
    if roles == ("power_out", "power_in") or (roles == ("motor_out", "motor_in") and source.protocols == target.protocols):
        strands = 2
    elif (source.role, target.role) == ("data_out", "data_in") and source.protocols[0] in target.protocols:
        protocol = source.protocols[0]
        if protocol == "i2c":
            # The default address of each emulated I2C sensor type is fixed.
            i2c_key = (src, target.device.split("/")[0])
            if i2c_key in shared:
                raise ValueError(f"duplicate I2C device address on {src}")
        signal_pins = source.pins
        for pin in signal_pins:
            if pin in pins and (pins[pin] != src or protocol != "i2c"):
                raise ValueError(f"{src} conflicts with {pins[pin]} on pin {pin}")
        strands = len(signal_pins)
    elif ribbon:
        strands = 1
    else:
        raise ValueError(f"incompatible wire ports {src} -> {dst}")
    power = target.role in ("power_in", "motor_in")
    gauge = "ffc" if ribbon else wire_gauge(supply_node(source.device, src), target.device,
                                           power=power, main_power=main_power)
    diameter = RIBBON_THICKNESS if ribbon else WIRE_DIAMETERS[gauge]
    clearance = .003 if ribbon else .010 if gauge == "awg15" else .006
    via = row.get("via", [])
    if not isinstance(via, list) or len(via) > MAX_WAYPOINTS:
        raise ValueError(f"wire via must contain at most {MAX_WAYPOINTS} waypoints")
    points = (source.point, connector_lead(source, clearance),
              *(cable_point(p, design) for p in via), connector_lead(target, clearance), target.point)
    if any(a.frame == b.frame and math.dist(a.pos, b.pos) < .0005 for a, b in zip(points, points[1:])):
        raise ValueError(f"wire {src} -> {dst} has duplicate or very close waypoints")
    slack = bounded(row.get("slack", 0.), 0., .30, "wire slack")
    connected.add(dst)
    pins.update((pin, src) for pin in signal_pins)
    if i2c_key is not None:
        shared.add(i2c_key)
    return Cable(src, dst, source.device, target.device, gauge, diameter, strands,
                 slack, points, power=power, ribbon_width=RIBBON_WIDTH if ribbon else 0.,
                 source_span=source.strand_span, target_span=target.strand_span)


def read_wires(raw, ports, design, switch_devices, *, module_kinds=None, taps=None, issues=None):
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_WIRES:
        report(issues, f"hardware.wires must contain 1 to {MAX_WIRES} cables")
        raw = raw[:MAX_WIRES] if isinstance(raw, list) else []
    power_outputs = {name: supply_node(port.device, name) for name, port in ports.items() if port.role == "power_out"}
    power_inputs = {name: supply_node(port.device, name) for name, port in ports.items() if port.role == "power_in"}
    feeds = {}
    for row in raw:
        if isinstance(row, dict):
            source, target = row.get("from"), row.get("to")
            if isinstance(source, str) and isinstance(target, str) and source in power_outputs and target in power_inputs:
                if power_outputs[source] != power_inputs[target]:
                    feeds.setdefault(power_inputs[target], power_outputs[source])
    main_power = main_power_sources(module_kinds or {}, ((src, dst) for dst, src in feeds.items()))
    cables, supplied, connected, pins, shared = [], {}, set(), {}, set()
    taps = taps or {}
    tap_counts = defaultdict(int)
    bare_devices = set()
    for index, row in enumerate(raw):
        try:
            cable = read_cable(row, ports, design, connected, pins, shared, switch_devices, main_power, taps, tap_counts)
        except ValueError as error:
            report(issues, f"hardware.wires[{index}]: {error}")
            continue
        cables.append(cable)
        if cable.source in taps:
            tap_counts[cable.source] += 1
        if ports[cable.target].role == "power_in":
            supplied[power_inputs[cable.target]] = power_outputs[cable.source]
        if row.get("jacket") is False:
            bare_devices.add(cable.end_device)
    used_rails = {power_outputs[cable.source] for cable in cables if cable.source in power_outputs}
    missing = {name for name, port in ports.items() if port.role.endswith("_in")
               and (power_inputs.get(name, port.device) == port.device or power_inputs[name] in used_rails)} - connected
    if missing:
        report(issues, f"unwired hardware ports: {', '.join(sorted(missing))}")
    return install_switch_leads(cables, switch_devices, bare_devices), supplied


def check_supply(loads, supplied, wire_resistance=None, *, battery=HIGH_BATTERY, issues=None):
    wire_resistance = wire_resistance or {}
    ranges = {"battery": loads["battery"].supply}
    children = defaultdict(list)
    for device, parent in supplied.items():
        children[parent].append(device)

    def voltage(device, upstream=()):
        if device in ranges:
            return ranges[device]
        if device in upstream:
            cycle = upstream[upstream.index(device):]
            report(issues, f"power loop at {device}: {' -> '.join((*cycle, device))}", key=frozenset(cycle))
            return None
        parent = supplied.get(device)
        feed = voltage(parent, (*upstream, device)) if parent is not None else None
        if feed is None:
            ranges[device] = None
            return None
        part = loads[device]
        if not any(lo <= feed.minimum and feed.maximum <= hi for lo, hi in part.input_ranges):
            report(issues, f"{device} cannot take {feed.minimum:g}–{feed.maximum:g} V from {parent}")
            ranges[device] = None
            return None
        if part.pass_through is not None:
            feed = Supply(feed.minimum, feed.nominal, feed.maximum, min(feed.amps, part.pass_through))
        ranges[device] = part.supply or feed
        return ranges[device]

    # Resolve every branch before counting simultaneous continuous loads.
    for device in loads:
        voltage(device)

    draws, consumers = {}, {}
    def demand(device):
        part = loads[device]
        branches = [child for child in children[device] if ranges[child] is not None]
        amps = sum(demand(child) for child in branches)
        output = ranges[device]
        if amps > output.amps + 1e-6:
            report(issues, f"{device} supplies {output.amps:g} A, connected loads need {amps:.2f} A")
        ratio = 1.
        if part.supply and device != "battery":
            ratio = output.nominal / (part.efficiency * ranges[supplied[device]].minimum)
            amps *= ratio
        consumers[device] = {name: current * ratio for child in branches
                             for name, current in consumers[child].items()}
        if part.current:
            consumers[device][device] = part.current
        draws[device] = part.current + amps
        return draws[device]

    demand("battery")
    if ranges["drive"] is None:
        return None
    path = []
    downstream = "drive"
    while downstream != "battery":
        upstream = supplied[downstream]
        part = loads[downstream]
        feed = ranges[upstream]
        floor = min(lo for lo, hi in part.input_ranges if lo <= feed.minimum and feed.maximum <= hi)
        branches = [child for child in children[upstream] if child != downstream and child in draws]
        other_load = sum(draws[child] for child in branches)
        other_loads = tuple(load for child in branches for load in consumers[child].items())
        path.append(PowerStep(wire_resistance.get(downstream, 0.), other_load, floor,
                              part.pass_through if part.pass_through is not None else math.inf,
                              part.supply.nominal if part.supply else 0., part.supply.amps if part.supply else 0.,
                              part.efficiency, other_loads))
        downstream = upstream
    return DriveFeed(tuple(reversed(path)), battery)


def motor_driver_component(motor):
    return Component(MOTOR_DRIVER_SIZE, MOTOR_DRIVER_MASS,
                     ((8.5, 26.4 if motor == "torque" else 14.),), 10. if motor == "torque" else 5.)


def read_hardware(raw, design, sensors, battery, motor, *, issues=None):
    object_fields(raw, ("controller", "mounts", "modules", "wires"), "hardware", optional=("standoffs", "fasteners"))
    object_fields(raw["mounts"], ("battery", "drive"), "hardware.mounts")
    loads = {"battery": BATTERIES[battery], "drive": motor_driver_component(motor)}
    modules = []
    for slot, part in loads.items():
        try:
            roll, pitch, yaw = design.module_angles(slot)
            module = mounted_module(slot, "motor_driver" if slot == "drive" else slot,
                                    getattr(design, slot), yaw, raw["mounts"][slot], part, design,
                                    roll=roll, pitch=pitch)
        except ValueError as error:
            report(issues, str(error))
        else:
            modules.append(module)
    try:
        board = read_module("controller", raw["controller"], BOARDS, design, extra_fields=("power_header", "header_entry"))
        power_header = raw["controller"].get("power_header")
        if "power_header" in raw["controller"] and power_header not in ("left", "right"):
            raise ValueError("hardware controller.power_header must be left or right")
        header_entry = raw["controller"].get("header_entry", "side")
        if header_entry not in ("side", "vertical"):
            raise ValueError("hardware controller.header_entry must be side or vertical")
    except ValueError as error:
        report(issues, str(error))
    else:
        modules.append(board)
        loads["controller"] = BOARDS[board.kind]
    extra = raw["modules"]
    if not isinstance(extra, dict) or len(extra) > MAX_MODULES:
        report(issues, f"hardware.modules must be an object with at most {MAX_MODULES} modules")
        return None
    for name, entry in extra.items():
        try:
            if not ID.fullmatch(name) or name in RESERVED:
                raise ValueError(f"invalid or reserved hardware module id {name!r}")
            module = read_module(name, entry, MODULES, design)
        except ValueError as error:
            report(issues, str(error))
        else:
            modules.append(module)
            if module.kind == "pdb-dual":
                loads.update({f"{name}/{bank}": MODULES[module.kind] for bank in (1, 2)})
            else:
                loads[name] = MODULES[module.kind]
    if len(modules) != len(extra) + 3:
        return None  # The unrecognised mounts and devices cannot supply valid wire endpoints.
    processors = [sensor["processor"] for sensor in sensors if sensor.get("model") == LUCKFOX_CAMERA]
    mounted_processors = {module.id for module in modules if module.kind == LUCKFOX_BOARD}
    if len(processors) != len(mounted_processors) or set(processors) != mounted_processors:
        report(issues, "each luckfox camera must have a dedicated luckfox-board processor")
    vertical = header_entry == "vertical"
    taps = {}
    power_along = .38 if power_header else 0.
    if power_header and board.kind == "stm32f103":
        power_along = (.02032 if power_header == "left" else -.02159) / board.size[0]
    ports = {"battery.out": module_port(modules[0], "power_out", "front"),
             "drive.power": module_port(modules[1], "power_in", "rear"),
             "drive.logic": module_port(modules[1], "power_in", "left", .38),
             "drive.left": module_port(modules[1], "data_in", "left", -.25, ("pwm",)),
             "drive.right": module_port(modules[1], "data_in", "left", .25, ("pwm",)),
             "controller.power": module_port(board, "power_in", power_header or "rear", power_along,
                                             vertical=vertical and power_header is not None)}
    for i, channel in enumerate(MOTOR_CHANNELS):
        point, direction = motor_terminal(design, channel)
        ports[f"drive.{channel}"] = module_port(modules[1], "motor_out", "front", (i-1.5)*.22, (channel,))
        ports[f"motor.{channel}"] = Port(f"motor/{channel}", "motor_in", (channel,), point, direction)
    for protocol, bank in PIN_BANKS[board.kind].items():
        for i, pins in enumerate(bank, start=1):
            pins = tuple(pins.split())
            if board.kind == "stm32f103":
                face = F103_PIN_POSITIONS[pins[0]][0]
                along = sum(F103_PIN_POSITIONS[pin][1] for pin in pins) / (len(pins) * board.size[0])
            else:
                face = "left" if protocol in ("uart", "i2c", "encoder") else "right"
                along = (i - (len(bank) + 1)/2) * .8 / len(bank)
            ports[f"controller.{protocol}{i}"] = module_port(board, "data_out", face, along,
                                                              (protocol,), pins, vertical=vertical)
    for module in modules[3:]:
        if module.kind == LUCKFOX_BOARD:
            ports[f"{module.id}.power"] = module_port(module, "power_in", "rear")
            ports[f"{module.id}.data"] = module_port(module, "data_in", "left", protocol=("uart",))
            ports[f"{module.id}.csi"] = module_port(module, "ribbon_out", "front")
        elif module.kind == "pdb-dual":
            for bank, x in ((1, -.024), (2, .024)):
                ports[f"{module.id}.in{bank}"] = placed_port(module, "power_in", (x, 0., module.size[2]/2),
                                                              (0., 0., 1.), strand_span=(0., .0075, 0.))
                name = f"{module.id}.out{bank}"
                taps[name] = distribution_taps(module, bank)
                ports[name] = taps[name][0]
        else:
            ports[f"{module.id}.in"] = module_port(module, "power_in", "rear")
            ports[f"{module.id}.out"] = module_port(module, "power_out", "front")
    loads["drive/logic"] = Component((), 0., ((3.15, 3.45),), .05)
    for sensor in sensors:
        install_sensor_ports(ports, loads, sensor, design)
    sensor_kinds = {housing.id: sensor["kind"] for sensor in sensors
                    for housing in sensor_housings(sensor, design)}
    switch_devices = {name for name, kind in sensor_kinds.items() if kind in ("edge", "edge_yellow")}
    module_kinds = {module.id: module.kind for module in modules}
    supply_kinds = module_kinds | {f"{module.id}/{bank}": module.kind
                                  for module in modules if module.kind == "pdb-dual" for bank in (1, 2)}
    cables, supplied = read_wires(raw["wires"], ports, design, switch_devices,
                                  module_kinds=supply_kinds, taps=taps, issues=issues)
    used = {cable.start_device for cable in cables}
    for module in modules[3:]:
        if module.id not in used:
            report(issues, f"hardware {module.id}: connect the module output to a load")
    wire_length = {cable: length(route_points(cable, design.hinge, 0.)) + cable.slack for cable in cables}
    power_resistance = {supply_node(cable.end_device, cable.target): AWG15_LOOP_OHMS_PER_M * span
                        for cable, span in wire_length.items()
                        if cable.power and cable.gauge == "awg15"}
    drive_feed = check_supply(loads, supplied, power_resistance, battery=BATTERY_PACKS[battery], issues=issues)
    drive_rail = drive_feed.rail() if drive_feed else OFF_RAIL
    cable_mass = sum(span * cable.mass_per_metre for cable, span in wire_length.items())
    device_kinds = module_kinds | sensor_kinds
    standoffs = raw.get("standoffs", {})
    if not isinstance(standoffs, dict):
        report(issues, "hardware.standoffs must map board IDs to mounting options")
        standoffs = {}
    choices = raw.get("fasteners", {})
    if not isinstance(choices, dict):
        report(issues, "hardware.fasteners must map installed device IDs to a fastening method")
        choices = {}
    fasteners = {}
    for device, choice in choices.items():
        try:
            if device not in device_kinds or device in standoffs:
                raise ValueError(f"{device}: select one fastening method for an installed device")
            fasteners[device] = read_fastener(device, choice, device_kinds[device])
        except ValueError as error:
            report(issues, str(error))
    return Hardware(tuple(modules), cables, drive_rail.voltage, drive_rail.current_limit, drive_rail.resistance,
                    cable_mass, fasteners=fasteners, drive_feed=drive_feed)


def read_tie_loops(device, choice):
    from .cable_ties import TIE_SIZES

    object_fields(choice, ("method", "loops"), f"{device} cable tie")
    loops = choice["loops"]
    if not isinstance(loops, list) or not 1 <= len(loops) <= 64:
        raise ValueError(f"{device}: cable_tie needs 1–64 closed loops")
    result = []
    for i, loop in enumerate(loops, 1):
        label = f"{device} cable tie {i}"
        object_fields(loop, ("mount", "holes"), label, optional=("width_mm", "cover"))
        for key in ("mount", "cover"):
            if key in loop and (type(loop[key]) is not int or loop[key] < 0):
                raise ValueError(f"{label}: {key} must be a design.parts index")
        width = loop.get("width_mm", 2.5)
        if type(width) not in (float, int) or width not in TIE_SIZES:
            raise ValueError(f"{label}: width_mm must be 2.5, 3.6 or 4.6")
        holes = loop["holes"]
        if not isinstance(holes, list) or len(holes) != 2:
            raise ValueError(f"{label}: declare two separate through-slots")
        openings = []
        for hole in holes:
            object_fields(hole, ("pos", "size_mm"), f"{label} slot")
            openings.append({"pos": vector(hole["pos"], 2, -.30, .30, f"{label} slot.pos"),
                             "size_mm": vector(hole["size_mm"], 2, .1, 300., f"{label} slot.size_mm")})
        result.append({**loop, "width_mm": width, "holes": openings})
    return {"method": "cable_tie", "loops": result}


def read_fastener(device, choice, kind):
    if isinstance(choice, str) and choice in ("hot_glue", "hook_loop"):
        return {"method": choice}
    if choice == "cable_tie":
        raise ValueError(f"{device}: cable_tie must declare loops through two real slots in a mounting plate")
    if isinstance(choice, dict) and choice.get("method") == "cable_tie":
        return read_tie_loops(device, choice)
    if isinstance(choice, dict) and choice.get("method") == "screws":
        object_fields(choice, ("method", "nut"), f"{device} clamp screws")
        if kind not in ("adc", "edge", "24v", "tag", "camera", "lidar") or choice["nut"] not in ("lock_nut", "heat_insert"):
            raise ValueError(f"{device}: screws require a supported mounting hole and lock_nut or heat_insert")
        return dict(choice)
    object_fields(choice, ("method", "front_mm", "grip_mm"), f"{device} locknuts")
    if choice["method"] != "locknuts" or kind != "edge_yellow":
        raise ValueError(f"{device}: opposed locknuts require a yellow photoelectric switch")
    front = bounded(choice["front_mm"], .1, 60, f"{device} front_mm") / 1000
    grip = bounded(choice["grip_mm"], 1, 60, f"{device} grip_mm") / 1000
    excess = front + grip + 2 * LOCKNUT_THICKNESS - YELLOW_PROBE_LENGTH
    if excess > 0.:
        raise ValueError(f"{device}: locknuts extend past the threaded body by {excess*1000:.3f} mm toward the cable end")
    first = YELLOW_PROBE_LENGTH/2 - front - LOCKNUT_THICKNESS/2
    return {"method": "locknuts", "axial_centers": (first, first-grip-LOCKNUT_THICKNESS),
            "outer_radius": LOCKNUT_RADIUS, "bore_radius": YELLOW_PROBE_RADIUS,
            "thickness": LOCKNUT_THICKNESS}
