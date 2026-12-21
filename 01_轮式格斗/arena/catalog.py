from colorsys import rgb_to_hsv
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import re

from .camera import DEFAULT_FPS, TAG_FOVY
from .design import MODULE_SIZE, PAINT_HEX, Design, bounded, footprint, moved, position, read_design, vector
from . import deke
from .hardware import (BATTERIES, BOARDS, CAMERA_CATALOGS, CAMERA_MODELS, FLAT_EDGE_SWITCH, GRAY_PROBE, Hardware,
                       LIDAR_HEIGHT, LIDAR_MODEL, LIDAR_RADIUS, MAIXCAM_2025_CENTER, MAIXCAM_2025_SIZE,
                       LUCKFOX_CAMERA, MOTOR_CHANNELS, MOTOR_DRIVER_MASS, MOTOR_DRIVER_SIZE, OPTICAL_SIZES, PRO_CAMERA,
                       PRO_CAMERA_SCREW_CASE, RANGEFINDER, YELLOW_DEFAULT_RANGE, YELLOW_MAX_RANGE, YELLOW_MIN_RANGE,
                       YELLOW_SWITCH, lidar_bottom, read_hardware, sensor_housings)
from .inspection import report
from .power_supply import BATTERY_PACKS, HIGH_BATTERY
from .protocol import MAX_SENSORS
from .standoffs import PITCH, build_mounts
from .reference_2025 import TOTAL_MASS as LEGACY_MASS
from . import reference_mounts
from .reference_2026 import (FRONT_GUARD_FILL_PROFILE, FRONT_GUARD_FILL_WIDTH, LIDAR_ORIGIN as STARSHIP_LIDAR_ORIGIN,
                             TOTAL_MASS as STARSHIP_MASS, WIRING_VERSION, mounted_devices, wire_cables)


PARTS = {
    "chassis": {"short": 1.32, "wide": 1.68},
    "shovel": {"fixed": 0.23, "lift": 0.31},
    "assist": {"rear": 0.10, "front": 0.10},
    "motor": {"endurance": 0.57, "torque": 0.72},
    "battery": {"light": 0.38, "high": 0.64},
}
# Values per sample are variable for AprilTag detections.
SENSORS = {
    "edge": (.025, 10, 2), "edge_yellow": (.015, 10, 1), "gray": (.025, 10, 3),
    "adc": (.035, 5, 3), "laser": (.045, 40, 2),
    "imu": (.015, 10, 6), "encoder": (0., 10, 2),
    "power": (.025, 40, 3), "tag": (.050, None, None), "camera": (.050, None, None),
    "lidar": (.060, 100, 500),
}
RAY_COUNTS = {"edge": 2, "edge_yellow": 1, "gray": 3, "adc": 3, "laser": 2, "lidar": 1, "tag": 1, "camera": 1}
WHEEL_CHANNELS = MOTOR_CHANNELS
SENSOR_NAME = re.compile(r"[a-zA-Z0-9_-]{1,32}")
PAINT_PRESETS = ("graphite", "ivory", "copper", "sage")


@dataclass(frozen=True)
class Robot:
    name: str
    chassis: str
    shovel: str
    assist: str
    motor: str
    battery: str
    sensors: tuple
    block: tuple
    color: str
    mass: float
    drive_profile: str = ""
    design: Design | None = None
    reference_model: str = ""
    accent_color: str = ""
    entrant: str = ""
    ai_model: str = ""
    hardware: Hardware | None = None
    drive_pwm_limit: float | None = None
    preview_reference_mounts: bool = False
    start_layouts: tuple = ()
    adc_mount_parts: tuple = ()
    wheel_color: str = ""
    hub_color: str = ""

    @property
    def deke_drive(self):
        return self.drive_profile == "deke-z390-1100"

    @property
    def deke_motor(self):
        return self.deke_drive or self.hardware is not None

    @property
    def battery_pack(self):
        return BATTERY_PACKS[self.battery] if self.hardware else HIGH_BATTERY

    @property
    def reference_adc_housings(self):
        return self.deke_drive and self.design is not None and not self.reference_model

    @property
    def cables(self):
        if self.hardware:
            return self.hardware.cables
        return wire_cables() if self.deke_drive and self.design is None else ()

    @property
    def passive_shovel(self):
        return self.reference_model == "solidworks-2025"

    @property
    def wheel_radius(self):
        if self.design is not None:
            return self.design.radius
        return .0335 if self.deke_drive else .035

    @property
    def wheel_half_width(self):
        if self.design is not None:
            return self.design.width / 2
        return .020 if self.deke_drive else .013

    @property
    def wheel_friction(self):
        return self.design.wheel_friction if self.design is not None and not self.passive_shovel else 1.25

    def public(self):
        data = {key: val for key, val in vars(self).items()
                if key not in ("design", "reference_model", "accent_color", "wheel_color", "hub_color", "entrant",
                               "ai_model", "hardware", "drive_pwm_limit",
                               "preview_reference_mounts", "start_layouts", "adc_mount_parts")}
        if self.start_layouts:
            data["start_poses"] = dict(zip(("A", "B"), self.start_layouts))
        if self.drive_pwm_limit is not None:
            data["drive_pwm_limit"] = self.drive_pwm_limit
        data.update(sensors=[dict(s) for s in self.sensors], wheel_radius=self.wheel_radius,
                    wheel_width=2*self.wheel_half_width)
        if self.design is not None:
            data["design"] = self.design.public()
        if self.reference_model:
            data["reference_model"] = self.reference_model
        if self.accent_color:
            data["accent_color"] = self.accent_color
        if self.wheel_color:
            data["wheel_color"] = self.wheel_color
        if self.hub_color:
            data["hub_color"] = self.hub_color
        if self.entrant:
            data["entrant"] = self.entrant
        if self.ai_model:
            data["ai_model"] = self.ai_model
        if self.hardware:
            data["hardware"] = self.hardware.public()
            data["motor_model"] = deke.MODEL
        profile = reference_mounts.assembly(self)
        if profile:
            data["reference_mounts"] = reference_mounts.public_devices(profile)
            data["reference_cad_sha256"] = profile["sha256"]
            data["reference_component_detachment"] = self.deke_drive and self.design is None
        if self.deke_drive and self.design is None:
            data["reference_wiring"] = WIRING_VERSION
            data["reference_cables"] = [asdict(cable) for cable in self.cables]
            data["reference_plates"] = reference_mounts.starship_plates()
            data["reference_devices"] = mounted_devices()
            data["front_guard_fill"] = {"profile": FRONT_GUARD_FILL_PROFILE, "width": FRONT_GUARD_FILL_WIDTH}
            data["side_rangefinder_guards"] = True
        return data


def validate_block(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("block must contain inward distance and lateral offset in metres")
    if any(type(n) not in (int, float) or not math.isfinite(n) for n in value):
        raise ValueError("block coordinates must be finite")
    inward, lateral = value
    if not (.075 <= inward <= 1.125 and abs(lateral) <= 1.125):
        raise ValueError("own block must fit in the team's half")
    if inward < .15 and abs(lateral) < .15:
        raise ValueError("own block overlaps the centre block")
    return tuple(value)


def read_start_layouts(value, *, issues=None):
    if not isinstance(value, dict) or set(value) != {"A", "B"}:
        report(issues, "start_poses must contain both A and B")
        value = value if isinstance(value, dict) else {}
    poses = []
    for name in ("A", "B"):
        pose = value.get(name)
        if (not isinstance(pose, list) or len(pose) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in pose)):
            if name in value:
                report(issues, f"start_poses.{name} requires [inward_m, lateral_m, heading_deg]")
            poses.append(None)
        else:
            poses.append((pose[0], pose[1], pose[2] % 360.))
    if poses[0] is not None and poses[0] == poses[1]:
        report(issues, "start_poses.A and B must be different positions or headings")
    return tuple(poses)


def read_sensor(entry, design, shovel, model, wired, starship, bounds, sensor_ids, camera_catalog="full"):
    if not isinstance(entry, dict):
        raise ValueError("sensor entry must be an object")
    kind = entry.get("kind")
    if not isinstance(kind, str) or kind not in SENSORS:
        raise ValueError(f"invalid sensor: {kind!r}")
    rays = entry.get("rays")
    single_ray = "ray" in entry or (kind in RAY_COUNTS and isinstance(rays, list) and len(rays) == 1)
    single_encoder = kind == "encoder" and "wheel" in entry
    allowed = {"body"}
    if kind in ("edge", "edge_yellow", "gray"):
        allowed |= {"shovel", "rear"}
    if kind == "laser":
        allowed = {"fore_aft", "sides"}
    if single_ray and not model:
        allowed |= {"body", "shovel", "rear"}
    if model and kind == "adc":
        allowed = {"ring"}
    if kind in ("imu", "power"):
        allowed.add("shovel")
    mount = entry.get("mount", "fore_aft" if kind == "laser" and not single_ray else "body")
    if not isinstance(mount, str) or mount not in allowed:
        raise ValueError(f"invalid mount: {kind}/{mount}")
    if ("ray" in entry and ("rays" in entry or kind not in RAY_COUNTS)) or (single_ray and mount == "ring"):
        raise ValueError(f"invalid single probe for {kind}/{mount}")
    national_rear_pair = bool(model and kind == "edge_yellow" and mount == "rear" and not single_ray)
    starship_shovel_pair = starship and kind == "edge_yellow" and mount == "shovel" and not single_ray
    if kind == "edge_yellow" and not (single_ray or national_rear_pair or starship_shovel_pair):
        raise ValueError("edge_yellow requires one ray")
    if kind == "camera" and not single_ray:
        raise ValueError("camera requires a lens position and direction")
    if "wheel" in entry and (not single_encoder or entry["wheel"] not in WHEEL_CHANNELS):
        raise ValueError("wheel must select front_left, front_right, rear_left or rear_right for an encoder")
    suffix = entry.get("id", entry["wheel"] if single_encoder else mount)
    if not isinstance(suffix, str) or not SENSOR_NAME.fullmatch(suffix):
        raise ValueError("sensor id must be 1–32 ASCII letters, digits, underscores or hyphens")
    sensor_id = f"{kind}/{suffix}"
    if sensor_id in sensor_ids or (sensor_id == "adc/ring" and mount != "ring"):
        raise ValueError(f"duplicate or reserved sensor id: {sensor_id}")
    ray_count = RAY_COUNTS.get(kind)
    if mount == "ring":
        ray_count = 12
    if design is not None and ray_count is not None and not (single_ray or "rays" in entry):
        raise ValueError(f"custom design requires a physical mounting for {kind}/{mount}")
    sensor = {"kind": kind, "mount": mount, "id": sensor_id}
    if "orientation" in entry and (kind != "lidar" or not single_ray):
        raise ValueError("sensor.orientation requires a lidar with one physical ray")
    if "case" in entry and (kind not in ("tag", "camera") or model):
        raise ValueError("case is only available on a stock maixcam-pro")
    if "lead_exit" in entry:
        if kind != "edge" or not wired or entry["lead_exit"] not in ("left", "right"):
            raise ValueError("lead_exit must be left or right on a wired black photoelectric switch")
        sensor["lead_exit"] = entry["lead_exit"]
    if kind in ("tag", "camera"):
        sensor["fps"] = DEFAULT_FPS
    if kind in ("tag", "camera") and not model:
        choice = entry.get("model", "maixcam-pro")
        choices = CAMERA_CATALOGS[camera_catalog]
        if not isinstance(choice, str) or choice not in choices:
            raise ValueError(f"{kind}.model must be {' or '.join(choices)}")
        camera_model = PRO_CAMERA if choice == "maixcam-pro" else choice
        if "case" in entry:
            if choice != "maixcam-pro" or entry["case"] != "screw_base" or not wired or not single_ray:
                raise ValueError(f"{kind}.case: screw_base requires a wired maixcam-pro with a lens ray")
            camera_model = PRO_CAMERA_SCREW_CASE
        if "model" in entry and (not wired or not single_ray):
            raise ValueError(f"{kind}: a selected camera model requires hardware wiring and a physical lens ray")
        if camera_model == LUCKFOX_CAMERA:
            processor = entry.get("processor")
            if not isinstance(processor, str) or not SENSOR_NAME.fullmatch(processor):
                raise ValueError(f"{kind}: luckfox requires the id of its dedicated processor")
            sensor["processor"] = processor
        elif "processor" in entry:
            raise ValueError(f"{kind}: processor is only used with luckfox")
        if "fovy_deg" in entry and not math.isclose(
                bounded(entry["fovy_deg"], 5., 160., "fovy_deg"), TAG_FOVY, abs_tol=.01):
            raise ValueError(f"{kind}: the {choice} lens has a fixed {TAG_FOVY:.2f} degree vertical field of view")
        sensor["fovy_deg"] = TAG_FOVY
        if design is not None:
            camera = CAMERA_MODELS[camera_model]
            sensor.update(model=camera_model, housing_size=camera.size, housing_center=camera.center,
                          fps=camera.fps, upright=True)
    elif kind == "camera":
        sensor["fovy_deg"] = bounded(entry.get("fovy_deg", 55.), 5., 160., "fovy_deg")
    if "pos" in entry:
        if kind not in ("imu", "power"):
            raise ValueError(f"{kind} uses a ray or wheel for mounting")
        sensor["pos"] = position(entry["pos"], -.29, .29, "sensor.pos")
    if "yaw" in entry:
        if kind not in ("imu", "power") or "pos" not in sensor:
            raise ValueError("sensor.yaw requires a positioned IMU or power monitor")
        sensor["yaw"] = bounded(entry["yaw"], -math.pi, math.pi, "sensor.yaw")
    if single_encoder:
        sensor["wheel"] = entry["wheel"]
    if kind == "edge":
        sensor.update(FLAT_EDGE_SWITCH)
        if "switch_range_m" in entry:
            sensor["switch_range_m"] = bounded(entry["switch_range_m"], .001, .050, "edge.switch_range_m")
        if model and sensor_id == "edge/shovel":
            sensor["housing_roll"] = math.pi/2
    elif kind == "gray":
        sensor.update(GRAY_PROBE)
    elif kind == "edge_yellow":
        sensor.update(YELLOW_SWITCH)
        sensor["switch_range_m"] = bounded(entry.get("switch_range_m", YELLOW_DEFAULT_RANGE),
                                           YELLOW_MIN_RANGE, YELLOW_MAX_RANGE, "edge_yellow.switch_range_m")
    elif kind == "adc":
        sensor["model"] = "adc-2025"
        sensor["housing_size"] = OPTICAL_SIZES[kind]
    elif kind == "laser":
        sensor.update(RANGEFINDER)
    elif kind == "lidar":
        orientation = entry.get("orientation", "inverted")
        if orientation not in ("inverted", "upright"):
            raise ValueError("lidar.orientation must be inverted or upright")
        sensor["orientation"] = orientation
        sensor["model"] = LIDAR_MODEL
        sensor["housing_follows_scan_yaw"] = True
        sensor["lidar_bounds"] = (LIDAR_RADIUS, LIDAR_HEIGHT, lidar_bottom(orientation))
    if "ray" in entry or "rays" in entry:
        if "ray" in entry:
            rays = [entry["ray"]]
        expected = 2 if national_rear_pair else (1 if single_ray else ray_count)
        if (not single_ray and design is None) or not isinstance(rays, list) or len(rays) != expected:
            raise ValueError(f"invalid ray mounting for {kind}/{mount}")
        sensor["rays"] = []
        for ray in rays:
            allowed_ray = {"pos", "dir", "mount"}
            if kind == "adc" or sensor.get("retained_board"):
                allowed_ray.add("roll")
            if not isinstance(ray, dict) or not {"pos", "dir"} <= ray.keys() <= allowed_ray:
                raise ValueError("each sensor ray requires pos and dir")
            probe = {"pos": position(ray["pos"], -.29, .29, "ray.pos"),
                     "dir": vector(ray["dir"], 3, -1., 1., "ray.dir")}
            if "roll" in ray:
                probe["roll"] = bounded(ray["roll"], -math.pi, math.pi, "ray.roll")
            if "mount" in ray:
                if (not model or (kind, mount) not in (("adc", "ring"), ("laser", "fore_aft"))
                        or ray["mount"] != "shovel"):
                    raise ValueError(f"invalid ray mount for {sensor_id}")
                probe["mount"] = ray["mount"]
            sensor["rays"].append(probe)
        if any(abs(math.hypot(*ray["dir"])-1) > .001 for ray in sensor["rays"]):
            raise ValueError("sensor ray directions must be unit vectors")
        if kind == "lidar" and any(abs(ray["dir"][2]) > .001 for ray in sensor["rays"]):
            raise ValueError(f"{kind} axis must lie in its mounting plane")
        if kind == "edge_yellow" and any(ray["dir"][2] >= 0 for ray in sensor["rays"]):
            raise ValueError("edge_yellow must point toward the floor in its mounting frame")
    if starship and (starship_shovel_pair or (kind, mount) == ("edge", "body")) and "rays" not in sensor:
        probes = [device["ray"] for device in mounted_devices() if device["kind"] == kind]
        sensor["rays"] = sorted(probes, key=lambda ray: ray["pos"][1], reverse=True)
    locations = [(ray.get("mount", mount), ray["pos"]) for ray in sensor.get("rays", ())]
    if "pos" in sensor:
        locations.append((mount, sensor["pos"]))
    for probe_mount, pos in locations:
        if probe_mount == "shovel" and design and design.hinge:
            pos = moved(pos, design.hinge, design.stowed_angle)
        elif probe_mount == "shovel" and not design and shovel == "lift":
            pos = moved(pos, (.095, 0, -.015), 1.45)
        envelope = bounds or ((-.158, .158), (-.136, .136), (-.068, .19))
        if national_rear_pair:
            # Actual rear guide extends behind the simplified inertia profile.
            envelope = ((-.1683, envelope[0][1]), *envelope[1:])
        # Wired vehicles have the actual housing, footprint and mounting face
        # checked by the physical validator.
        if not wired and any(not lo-.008 <= p <= hi+.008 for p, (lo, hi) in zip(pos, envelope)):
            raise ValueError("stowed sensor must stay within the vehicle's envelope")
    sensor_mass = SENSORS[kind][0]
    if national_rear_pair or starship_shovel_pair:
        sensor_mass *= 2
    elif single_ray:
        sensor_mass /= RAY_COUNTS[kind]
    if "housing_center" in sensor and sensor.get("model") in CAMERA_MODELS:
        sensor_mass = CAMERA_MODELS[sensor["model"]].mass
    if single_ray or single_encoder or national_rear_pair or starship_shovel_pair:
        sensor["mass"] = sensor_mass
    sensor_ids.add(sensor_id)
    return sensor, sensor_mass


def read_robot(path: Path, *, reference=False, require_hardware=False, issues=None, camera_catalog="full"):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("robot configuration must be an object")
    name = raw.get("name", path.stem)
    entrant = raw.get("entrant", "")
    ai_model = raw.get("ai_model", "")
    color = raw.get("color", "graphite")
    accent = raw.get("accent_color", "")
    if not isinstance(name, str) or not 1 <= len(name) <= 40:
        report(issues, "name must contain 1 to 40 characters")
        name = path.stem
    if (not isinstance(entrant, str) or len(entrant) > 40
            or (entrant and (not entrant.strip() or not entrant.isprintable()))):
        report(issues, "entrant must contain up to 40 printable characters")
        entrant = ""
    if (not isinstance(ai_model, str) or len(ai_model) > 60
            or (ai_model and (not ai_model.strip() or not ai_model.isprintable()))):
        report(issues, "ai_model must contain up to 60 printable characters")
        ai_model = ""
    if not isinstance(color, str) or (color not in PAINT_PRESETS and not PAINT_HEX.fullmatch(color)):
        report(issues, "color must be a paint preset or a #RRGGBB value")
        color = "graphite"
    if require_hardware and color.startswith("#"):
        hue, saturation, value = rgb_to_hsv(*(int(color[i:i+2], 16)/255 for i in (1, 3, 5)))
        if saturation >= .35 and value >= .20 and (42 <= hue*360 <= 70 or 194 <= hue*360 <= 260):
            report(issues, "official vehicle body paint cannot be predominantly blue or yellow")
    if not isinstance(accent, str) or (accent and not PAINT_HEX.fullmatch(accent)):
        report(issues, "accent_color must be a #RRGGBB value")
        accent = ""
    wheel_colors = {}
    for field in ("wheel_color", "hub_color"):
        if field in raw:
            paint = raw[field]
            if not isinstance(paint, str) or not PAINT_HEX.fullmatch(paint):
                report(issues, f"{field} must be a #RRGGBB value")
            else:
                wheel_colors[field] = paint.lower()

    try:
        block = validate_block(raw.get("block", [.54, .58]))
    except ValueError as error:
        report(issues, str(error))
        block = (.54, .58)
    start_layouts = read_start_layouts(raw["start_poses"], issues=issues) if "start_poses" in raw else ()
    if issues is not None and require_hardware and not start_layouts:
        report(issues, f"{name}: declare start_poses.A and B in robot.json")
    parts = {slot: raw.get(slot) for slot in PARTS}
    invalid_parts = False
    if "design" in raw and "chassis" not in raw:
        parts["chassis"] = "custom"
    for slot, part in parts.items():
        if slot == "chassis" and part == "custom" and "design" in raw:
            continue
        if not isinstance(part, str) or part not in PARTS[slot]:
            report(issues, f"invalid {slot}: {part!r}")
            invalid_parts = True
    if invalid_parts:
        return None
    model = raw.get("reference_model", "")
    if model and (not reference or model != "solidworks-2025" or "design" not in raw or parts["shovel"] != "lift"):
        raise ValueError("invalid reference model")
    wired = "hardware" in raw
    if require_hardware and not wired:
        report(issues, f"{path}: a hardware layout is required")
    if wired and (reference or "design" not in raw):
        raise ValueError("hardware layout requires a custom vehicle design")
    if wired:
        allowed_motor = parts["motor"] == "torque"
        allowed_battery = parts["battery"] in BATTERIES
        if not allowed_motor:
            report(issues, "hardware motor: select torque (Starship Z390-1100 motor)")
        if not allowed_battery:
            report(issues, f"hardware battery: select one of {', '.join(BATTERIES)}")
        if not allowed_motor or not allowed_battery:
            return None
    battery_size = BATTERIES[parts["battery"]].size if wired else MODULE_SIZE["battery"]
    drive_size = MOTOR_DRIVER_SIZE if wired else MODULE_SIZE["drive"]
    design = (read_design(raw["design"], parts["shovel"] == "lift", legacy=bool(model),
                          battery_size=battery_size, drive_size=drive_size, check_assembly=wired, issues=issues)
              if "design" in raw else None)
    if design is None and "design" in raw:
        return None
    if design is None:
        mass = sum(PARTS[slot][part] for slot, part in parts.items())
    else:
        mass = (sum(p.mass for p in design.parts) + 4 * design.wheel_mass_and_inertia()[0]
                + PARTS["motor"][parts["motor"]] + PARTS["battery"][parts["battery"]])
    sensor_ids = set()
    bounds = footprint(design) if design else None
    if "servo" in raw:
        report(issues, "servo is not supported; an articulated shovel must be passive")
    sensors = []
    if not isinstance(raw.get("sensors", []), list):
        raise ValueError("sensors must be an array")
    starship = reference and design is None and raw.get("drive_profile") == "deke-z390-1100"
    entries = raw.get("sensors", [])
    if len(entries) > MAX_SENSORS:
        raise ValueError(f"sensors may contain at most {MAX_SENSORS} entries")
    for index, entry in enumerate(entries):
        try:
            sensor, sensor_mass = read_sensor(entry, design, parts["shovel"], model, wired, starship, bounds, sensor_ids,
                                              camera_catalog)
        except ValueError as error:
            report(issues, f"sensors[{index}]: {error}")
            continue
        sensors.append(sensor)
        mass += sensor_mass
    if len(sensors) != len(entries):
        # The missing device IDs and dimensions would produce secondary wiring errors.
        return None
    hardware = None
    if wired:
        battery_mass = PARTS["battery"][parts["battery"]]
        hardware = read_hardware(raw["hardware"], design, sensors, parts["battery"], parts["motor"], issues=issues)
        if hardware is None:
            return None
        if "standoffs" in raw["hardware"]:
            boards = {m.id: (m.kind,m.pos,m.size,m.yaw,m.mount) for m in hardware.modules
                      if m.kind in PITCH and not (m.roll or m.pitch)}
            for sensor in sensors:
                if sensor["kind"] == "power":
                    housing, = sensor_housings(sensor, design)
                    boards[housing.id] = ("power",housing.pos,housing.size,housing.yaw,None)
            mounts, fittings = build_mounts(raw["hardware"]["standoffs"], design, boards, issues=issues)
            design = replace(design, parts=design.parts + fittings)
            hardware = replace(hardware, standoffs=mounts)
            mass += sum(p.mass for p in fittings)
        mass += BATTERIES[parts["battery"]].mass - battery_mass + hardware.cable_mass
        mass += 4*deke.MOTOR_MASS + MOTOR_DRIVER_MASS - PARTS["motor"][parts["motor"]]
        mass += sum(module.mass for module in hardware.modules if module.id not in ("drive", "battery"))
    if mass > 4:
        report(issues, f"configuration weighs {mass:.3f} kg, maximum is 4")
    drive_profile = raw.get("drive_profile", "")
    if drive_profile and (not reference or drive_profile != "deke-z390-1100"
                          or parts["motor"] != "torque" or parts["battery"] != "high"):
        raise ValueError("invalid reference drive profile")
    adc_mount_parts = ()
    if "adc_mount_parts" in raw:
        mounts = raw["adc_mount_parts"]
        if not reference or not drive_profile or model or design is None:
            raise ValueError("adc_mount_parts is reserved for the low-profile reference")
        probes = {housing.id for sensor in sensors if sensor["kind"] == "adc"
                  for housing in sensor_housings(sensor, design)}
        if (not isinstance(mounts, dict) or mounts.keys() != probes or
                any(not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1] or
                    any(type(i) is not int or not 0 <= i < len(design.parts) or
                        design.parts[i].frame != "body" for i in pair) for pair in mounts.values())):
            raise ValueError("adc_mount_parts must specify two chassis screw seats for each ADC")
        adc_mount_parts = tuple((device, tuple(pair)) for device, pair in mounts.items())
        mass += BOARDS["stm32h7"].mass
        for sensor in sensors:
            if sensor["kind"] == "tag":
                legacy_mass = CAMERA_MODELS["maixcam-2025"].mass
                mass += legacy_mass - sensor.get("mass", SENSORS["tag"][0])
                sensor.update(model="maixcam-2025", housing_size=MAIXCAM_2025_SIZE,
                              housing_center=MAIXCAM_2025_CENTER, upright=True, mass=legacy_mass)
    if model:
        mass = LEGACY_MASS
    elif drive_profile and design is None:
        mass = STARSHIP_MASS
        for sensor in sensors:
            if sensor["kind"] == "lidar":
                sensor["scan_origin"] = STARSHIP_LIDAR_ORIGIN
    return Robot(name, **parts, sensors=tuple(sensors), block=block,
                 start_layouts=start_layouts,
                 color=color.lower(), mass=round(mass, 4), drive_profile=drive_profile,
                 preview_reference_mounts=bool(model or drive_profile),
                 design=design, reference_model=model, accent_color=accent.lower(), entrant=entrant.strip(),
                 ai_model=ai_model.strip(), hardware=hardware,
                 adc_mount_parts=adc_mount_parts, **wheel_colors)
