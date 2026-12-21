from dataclasses import dataclass
import math
import re
from sys import float_info

from .inspection import BODY_AXES, STOWED_SIZE, check_envelope, report
from .structural_joints import check_plate_seams


# Geometry in metres, in the frame of the axle midpoint. +X front, +Y left, +Z up.
# Nominal material densities in kg/m³. Printed materials use solid density.
MATERIALS = {
    "aluminum": 2700.,
    "steel": 7850.,
    "polymer": 1250.,
    "nylon": 1140.,
    "pla": 1240.,
    "petg": 1270.,
    "pa6_cf": 1170.,
    "carbon_fiber": 1550.,
    "acrylic": 1190.,
}
HUB_MATERIALS = ("aluminum", "steel", "polymer", "nylon", "pla", "petg", "pa6_cf", "acrylic")
DEFAULT_TREAD_THICKNESS = .005
TREAD_DENSITY = 1200.
HUB_BORE_RADIUS = .003
HUB_FILL = .50
MODULE_SIZE = {"drive": (.130, .102, .040), "battery": (.105, .055, .031)}
HINGE_LIMIT = (.05, 1.75)
SHOVEL_BEARING_RADIUS = .008
SHOVEL_BEARING_WIDTH = .006
BEARING_CLAMP_RADIUS = .010
BEARING_FLANGE_WIDTH = .012
BEARING_FLANGE_HEIGHT = .004
BEARING_SCREW_OFFSET = .0135
MAX_STRUCTURAL_PARTS = 1024
MAX_PROFILE_POINTS = 512
PAINT_HEX = re.compile(r"#[0-9a-fA-F]{6}")
PLATE_ID = re.compile(r"[a-zA-Z0-9_-]{1,64}")


def object_fields(value, required, label, optional=()):
    if (not isinstance(value, dict) or not set(required) <= value.keys()
            or value.keys() - set(required) - set(optional)):
        raise ValueError(f"{label} must contain {', '.join(required)}; optional: {', '.join(optional)}")
    return value


def bounded(value, minimum, maximum, label, *, mm=False):
    numeric = type(value) in (int, float)
    if numeric and minimum <= value <= maximum and math.isfinite(value):
        return float(value)
    if mm and numeric and abs(value) < float_info.max / 1000:
        difference, direction = (minimum - value, "below") if value < minimum else (value - maximum, "above")
        limit = minimum if direction == "below" else maximum
        raise ValueError(f"{label}: {value*1000:g} mm is {difference*1000:.3f} mm {direction} the {limit*1000:g} mm limit")
    raise ValueError(f"{label} must be between {minimum} and {maximum}")


def vector(value, size, lo, hi, label):
    if not isinstance(value, (tuple, list)) or len(value) != size:
        raise ValueError(f"{label} must contain {size} coordinates")
    return tuple(bounded(v, lo, hi, label) for v in value)


def position(value, lo, hi, label):
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f"{label} must contain 3 coordinates")
    x, y, z = value
    return bounded(x, lo, hi, label), bounded(y, lo, hi, label), bounded(z, lo, math.inf, label)


def quarter_turn(value, label):
    angle = bounded(value, -math.pi, math.pi, label)
    snapped = round(angle / (math.pi / 2)) * (math.pi / 2)
    if abs(angle - snapped) > 1e-6:
        raise ValueError(f"{label} must be a multiple of 90° in radians")
    return snapped


def mounted_vector(vector, roll, pitch, yaw):
    """Rotate a local displacement about X, then Y, then Z."""
    x, y, z = vector
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        y, z = c*y-s*z, s*y+c*z
    if pitch:
        c, s = math.cos(pitch), math.sin(pitch)
        x, z = c*x+s*z, -s*x+c*z
    c, s = math.cos(yaw), math.sin(yaw)
    return c*x-s*y, s*x+c*y, z


def mounted_bounds(pos, size, roll, pitch, yaw):
    points = (mounted_vector((sx*size[0]/2, sy*size[1]/2, sz*size[2]/2), roll, pitch, yaw)
              for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))
    return tuple((p+lo, p+hi) for p, (lo, hi) in zip(pos, bounds_of(points)))


def profile_point(x, ordinate, transverse, axis):
    return (x, ordinate, transverse) if axis == "z" else (x, transverse, ordinate)


@dataclass(frozen=True)
class Part:
    frame: str
    material: str
    shape: str
    pos: tuple
    size: tuple = ()
    outline: tuple = ()
    yaw: float = 0.
    surface: str = ""
    color: str = ""
    axis: str = "y"
    plate: str = ""

    def vertices(self):
        x, y, z = self.pos
        if self.shape == "profile":
            points = [profile_point(u, v, side*self.size[0]/2, self.axis)
                      for u, v in self.outline for side in (-1, 1)]
        elif self.shape == "box":
            points = [(sx*self.size[0]/2, sy*self.size[1]/2, sz*self.size[2]/2)
                      for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        else:
            radius, height = self.size
            # The cylinder is rotationally symmetric about its own Z axis.
            return [(x+radius*math.cos(i*math.tau/48), y+radius*math.sin(i*math.tau/48), z+side*height/2)
                    for i in range(48) for side in (-1, 1)]
        s, c = math.sin(self.yaw), math.cos(self.yaw)
        return [(x+c*u-s*v, y+s*u+c*v, z+w) for u, v, w in points]

    @property
    def mass(self):
        if self.shape == "box":
            volume = math.prod(self.size)
        elif self.shape == "cylinder":
            radius, height = self.size
            volume = math.pi * radius**2 * height
        else:
            area = abs(sum(a*d-b*c for (a, b), (c, d) in zip(self.outline, self.outline[1:] + self.outline[:1]))) / 2
            volume = area * self.size[0]
        return MATERIALS[self.material] * volume

    def public(self):
        data = {"frame": self.frame, "shape": self.shape, "material": self.material,
                "pos": self.pos, "size": self.size}
        if self.outline:
            data["outline"] = self.outline
        if self.yaw:
            data["yaw"] = self.yaw
        if self.surface:
            data["surface"] = self.surface
        if self.color:
            data["color"] = self.color
        if self.axis != "y":
            data["axis"] = self.axis
        if self.plate:
            data["plate"] = self.plate
        return data


@dataclass(frozen=True)
class ShovelBearing:
    outer: tuple[int, ...]
    inner: tuple[int, ...]
    clamp: tuple[int, ...]
    mount: int
    screws: tuple[int, ...]


@dataclass(frozen=True)
class Design:
    axle: float
    track: float
    radius: float
    width: float
    hinge: tuple
    stowed_angle: float
    parts: tuple
    drive: tuple
    battery: tuple
    drive_yaw: float = 0.
    battery_yaw: float = 0.
    battery_size: tuple = MODULE_SIZE["battery"]
    drive_size: tuple = MODULE_SIZE["drive"]
    drive_roll: float = 0.
    drive_pitch: float = 0.
    battery_roll: float = 0.
    battery_pitch: float = 0.
    hub_material: str = "pa6_cf"
    plate_seams: tuple = ()
    tread_thickness: float = DEFAULT_TREAD_THICKNESS
    shovel_bearings: tuple[ShovelBearing, ...] = ()

    def module_angles(self, name):
        return tuple(getattr(self, f"{name}_{axis}") for axis in ("roll", "pitch", "yaw"))

    def mounting_parts(self, index):
        mount = self.parts[index]
        if not mount.plate:
            return (index,)
        return tuple(i for i, part in enumerate(self.parts) if part.plate == mount.plate and part.frame == mount.frame)

    @property
    def wheel_friction(self):
        width_mm = self.width * 1000
        narrowness = max(0., 46. - width_mm) / 34.
        # Quantize uniformly to preserve the 40 mm calibration point.
        return round(1.26 - .31 * narrowness**2, 3)

    def wheel_mass_and_inertia(self):
        """Return a wheel's mass and principal moments in chassis X/Y/Z."""
        tread_start = self.radius - self.tread_thickness
        mass = spin = cross = 0.
        for inner, outer, density in ((HUB_BORE_RADIUS, tread_start, MATERIALS[self.hub_material] * HUB_FILL),
                                      (tread_start, self.radius, TREAD_DENSITY)):
            part_mass = math.pi * self.width * density * (outer**2 - inner**2)
            radii_squared = outer**2 + inner**2
            mass += part_mass
            spin += part_mass * radii_squared / 2
            cross += part_mass * (3 * radii_squared + self.width**2) / 12
        return mass, (cross, spin, cross)

    def public(self):
        options = {f"{name}_{axis}": angle for name in MODULE_SIZE for axis in ("roll", "pitch")
                   if (angle := getattr(self, f"{name}_{axis}"))}
        if self.tread_thickness != DEFAULT_TREAD_THICKNESS:
            options["tread_thickness"] = self.tread_thickness
        return {"axle": self.axle, "track": self.track, "radius": self.radius, "width": self.width,
                "hinge": self.hinge, "stowed_angle": self.stowed_angle,
                "parts": [part.public() for part in self.parts], "drive": self.drive, "battery": self.battery,
                "drive_yaw": self.drive_yaw, "battery_yaw": self.battery_yaw, "hub_material": self.hub_material, **options}


def check_convex_outline(polygon):
    ordered = sorted(set(polygon))
    if len(ordered) != len(polygon):
        raise ValueError("profile outline contains duplicate vertices")

    def half_hull(points):
        half = []
        for x, z in points:
            while len(half) >= 2:
                (ax, az), (bx, bz) = half[-2:]
                if (bx-ax)*(z-az) - (bz-az)*(x-ax) > 1e-15:
                    break
                half.pop()
            half.append((x, z))
        return half[:-1]

    hull = tuple(half_hull(ordered) + half_hull(reversed(ordered)))
    start = polygon.index(ordered[0])
    boundary = polygon[start:] + polygon[:start]
    if boundary != hull and (boundary[0], *reversed(boundary[1:])) != hull:
        raise ValueError("profile outline must be convex with no collinear vertices")


def parse_part(entry, lift):
    if not isinstance(entry, dict):
        raise ValueError("every part must be an object")
    kind = entry.get("shape")
    if kind not in ("box", "cylinder", "profile"):
        raise ValueError("shape must be box, cylinder or profile")
    object_fields(entry, ("frame", "shape", "material", "pos", "size"), "part",
                  optional=("yaw", "color", "outline", "surface", "axis", "plate") if kind == "profile"
                  else ("yaw", "color"))
    frame, material = entry["frame"], entry["material"]
    if frame not in ("body", "shovel") or not isinstance(material, str) or material not in MATERIALS:
        raise ValueError("parts need a body/shovel frame and a catalog material")
    if frame == "shovel" and not lift:
        raise ValueError("a fixed shovel is part of the body frame")
    pos = position(entry["pos"], -.28, .28, "part.pos")
    size = vector(entry["size"], {"box": 3, "cylinder": 2, "profile": 1}[kind], .001, .30, "part.size")
    yaw = bounded(entry.get("yaw", 0), -math.pi, math.pi, "part.yaw")
    color = entry.get("color", "")
    if not isinstance(color, str) or (color and not PAINT_HEX.fullmatch(color)):
        raise ValueError("part.color must be a #RRGGBB value")
    color = color.lower()
    if kind != "profile":
        return Part(frame, material, kind, pos, size, yaw=yaw, color=color)
    surface = entry.get("surface", "")
    if surface not in ("", "skid"):
        raise ValueError("profile.surface must be empty or skid")
    axis = entry.get("axis", "y")
    if axis not in ("y", "z"):
        raise ValueError('profile.axis must be "y" (X/Z outline) or "z" (X/Y outline)')
    plate = entry.get("plate", "")
    if "plate" in entry and (axis != "z" or not isinstance(plate, str) or not PLATE_ID.fullmatch(plate)):
        raise ValueError('profile.plate requires axis "z" and a nonempty plate ID using letters, numbers, _ or -')
    polygon = entry.get("outline")
    if not isinstance(polygon, list) or not 3 <= len(polygon) <= MAX_PROFILE_POINTS:
        raise ValueError(f"a profile requires 3–{MAX_PROFILE_POINTS} convex outline points")
    polygon = tuple(vector(p, 2, -.29, .29, "profile.outline") for p in polygon)
    check_convex_outline(polygon)
    return Part(frame, material, kind, pos, size, polygon, yaw, surface, color, axis, plate)


def moved(vertex, hinge, angle):
    x, y, z = vertex
    a, b, c = hinge
    sin, cos = math.sin(angle), math.cos(angle)
    return (a+x*cos-z*sin, b+y, c+x*sin+z*cos)


def component_bounds(design, extra_modules=()):
    for end, x in (("front", design.axle), ("rear", -design.axle)):
        for side, y in (("left", design.track), ("right", -design.track)):
            yield f"{end}_{side} tire", ((x-design.radius, x+design.radius),
                                        (y-design.width/2, y+design.width/2),
                                        (-.025-design.radius, -.025+design.radius))
    module_sizes = {"drive": design.drive_size, "battery": design.battery_size}
    for name, size in module_sizes.items():
        yield name, mounted_bounds(getattr(design, name), size, *design.module_angles(name))
    for module in extra_modules:
        yield module.id, mounted_bounds(module.pos, module.size, module.roll, module.pitch, module.yaw)
    for index, part in enumerate(design.parts):
        points = part.vertices()
        if part.frame == "shovel":
            points = [moved(p, design.hinge, design.stowed_angle) for p in points]
            if part.shape == "cylinder":
                radius, height = part.size
                c = moved(part.pos, design.hinge, design.stowed_angle)
                sin, cos = math.sin(design.stowed_angle), math.cos(design.stowed_angle)
                extents = (radius*abs(cos)+height/2*abs(sin), radius,
                           radius*abs(sin)+height/2*abs(cos))
                points.extend(tuple(p + side*d for p, d in zip(c, extents)) for side in (-1, 1))
        yield f"design.parts[{index}]", bounds_of(points)


def bounds_of(points):
    return tuple((min(axis), max(axis)) for axis in zip(*points))


def vertical_span(part, x, y):
    """Material interval of a vertical screw axis in the selected solid."""
    dx, dy = x - part.pos[0], y - part.pos[1]
    c, s = math.cos(part.yaw), math.sin(part.yaw)
    u, v = c*dx + s*dy, -s*dx + c*dy
    if part.shape == "box":
        if abs(u) <= part.size[0]/2 and abs(v) <= part.size[1]/2:
            return part.pos[2]-part.size[2]/2, part.pos[2]+part.size[2]/2
    elif part.shape == "cylinder":
        if math.hypot(u, v) <= part.size[0]:
            return part.pos[2]-part.size[1]/2, part.pos[2]+part.size[1]/2
    elif part.axis == "z":
        distances = [((bx-ax)*(v-ay)-(by-ay)*(u-ax))/math.hypot(bx-ax, by-ay)
                     for (ax, ay), (bx, by) in zip(part.outline, part.outline[1:]+part.outline[:1])]
        if min(distances) >= -1e-9 or max(distances) <= 1e-9:
            return part.pos[2]-part.size[0]/2, part.pos[2]+part.size[0]/2
    elif abs(v) <= part.size[0]/2:
        heights = []
        for (a, b), (d, e) in zip(part.outline, part.outline[1:]+part.outline[:1]):
            if a != d and min(a, d) <= u <= max(a, d):
                heights.append(part.pos[2]+b+(u-a)*(e-b)/(d-a))
        if heights:
            return min(heights), max(heights)
    return None


def footprint(design, extra_modules=()):
    return tuple((min(lo for lo, _ in axis), max(hi for _, hi in axis))
                 for axis in zip(*(bounds for _, bounds in component_bounds(design, extra_modules))))


def check_stowed_box(issues, components, *, tolerance=1e-6):
    components = tuple(components)
    for axis, (negative, positive) in enumerate(BODY_AXES[:2]):
        rear, minimum = min(components, key=lambda item: item[1][axis][0])
        front, maximum = max(components, key=lambda item: item[1][axis][1])
        size = maximum[axis][1] - minimum[axis][0]
        if size > STOWED_SIZE + tolerance:
            report(issues, f"{rear} ({negative}) to {front} ({positive}): stowed projection "
                           f"{size*1000:.3f} mm exceeds the limit to fit the 0.30 m square "
                           f"by {(size-STOWED_SIZE)*1000:.3f} mm", key=("stowed projection", axis, rear, front))


def containment_clearance(container, part, vertices):
    """Minimum clearance to the container's walls, negative if the part protrudes."""
    x, y, z = container.pos
    c, s = math.cos(container.yaw), math.sin(container.yaw)

    def local(point):
        u, v, w = point
        return (c*(u-x) + s*(v-y), -s*(u-x) + c*(v-y), w-z)

    center = local(part.pos)
    points = tuple(map(local, vertices)) if part.shape != "cylinder" else ()
    if container.shape == "cylinder":
        radius, height = container.size
        if part.shape == "cylinder":
            radial = math.hypot(*center[:2]) + part.size[0]
            vertical = abs(center[2]) + part.size[1]/2
        else:
            radial = max(math.hypot(u, v) for u, v, _ in points)
            vertical = max(abs(w) for _, _, w in points)
        return min(radius - radial, height/2 - vertical)

    if container.shape == "box":
        faces = [(tuple(sign if i == axis else 0. for i in range(3)), width/2)
                 for axis, width in enumerate(container.size) for sign in (-1., 1.)]
    else:
        half_width = container.size[0]/2
        faces = [(profile_point(0., 0., sign, container.axis), half_width) for sign in (-1., 1.)]
        polygon = container.outline
        edges = tuple(zip(polygon, polygon[1:] + polygon[:1]))
        winding = math.copysign(1., sum(u*q - w*p for (u, w), (p, q) in edges))
        for (u, w), (p, q) in edges:
            scale = winding / math.hypot(p-u, q-w)
            nx, nv = (q-w)*scale, (u-p)*scale
            faces.append((profile_point(nx, nv, 0., container.axis), nx*u + nv*w))
    if part.shape == "cylinder":
        radius, height = part.size
        return min(limit - math.sumprod(normal, center) - radius*math.hypot(*normal[:2])
                   - height/2*abs(normal[2]) for normal, limit in faces)
    return min(limit - max(math.sumprod(normal, point) for point in points) for normal, limit in faces)


def check_nested_parts(parts, issues):
    # Keep touching and partially overlapping structural joints. Only reject a
    # solid wholly inside another, where the same material volume is counted twice.
    tolerance = 1e-6
    solids = []
    for index, part in parts.items():
        vertices = part.vertices()
        solids.append((index, part, vertices, bounds_of(vertices)))
    solids.sort(key=lambda solid: (solid[1].frame, solid[3][0][0]))
    for i, first in enumerate(solids):
        for j in range(i + 1, len(solids)):
            second = solids[j]
            if first[1].frame != second[1].frame or second[3][0][0] > first[3][0][1] + tolerance:
                break
            for outer, inner in ((first, second), (second, first)):
                outer_index, container, _, outer_bounds = outer
                index, part, vertices, bounds = inner
                if any(lo < wall_lo-tolerance or hi > wall_hi+tolerance
                       for (lo, hi), (wall_lo, wall_hi) in zip(bounds, outer_bounds)):
                    continue
                clearance = containment_clearance(container, part, vertices)
                if clearance >= -tolerance:
                    report(issues, f"design.parts[{index}]: solid is fully inside design.parts[{outer_index}] "
                           f"(minimum wall clearance {max(0., clearance)*1000:.3f} mm)")
                    break


def add_shovel_bearings(parts, hinge, bearings):
    if not isinstance(bearings, list) or not bearings:
        raise ValueError("design.hinge.bearings must list at least one round bearing with a screw mount")
    hx, hy, hz = hinge
    requests = []
    screw_xs = (hx-BEARING_SCREW_OFFSET, hx+BEARING_SCREW_OFFSET)
    for i, entry in enumerate(bearings):
        label = f"design.hinge.bearings[{i}]"
        object_fields(entry, ("y", "mount"), label, optional=("mount_side",))
        y = bounded(entry["y"], -STOWED_SIZE, STOWED_SIZE, label+".y")
        mount = entry["mount"]
        if type(mount) is not int or not 0 <= mount < len(parts) or parts[mount].frame != "body":
            raise ValueError(f"{label}.mount must be a chassis part for the bearing screws")
        mount_side = entry.get("mount_side", "above")
        if mount_side not in ("above", "below"):
            raise ValueError(f"{label}.mount_side must be above or below")
        direction = 1 if mount_side == "above" else -1
        requests.append((y, mount, direction, label))
    ordered = sorted(requests, key=lambda request: request[0])
    for a, b in zip(ordered, ordered[1:]):
        width = BEARING_FLANGE_WIDTH if a[2] == b[2] else SHOVEL_BEARING_WIDTH + .002
        if b[0]-a[0] < width-1e-9:
            raise ValueError("design.hinge bearing clamps must not overlap")

    # Resolve the support behind both screws before generating any geometry.
    seats = []
    for y, mount, direction, label in requests:
        seat = parts[mount]
        supports = ([p for p in parts if p.frame == "body" and p.plate == seat.plate]
                    if seat.plate else [seat])
        plane = hz + direction * (BEARING_CLAMP_RADIUS + BEARING_FLANGE_HEIGHT)
        faces = tuple(bearing_bolt_exit(supports, x, y, plane, direction, label) for x in screw_xs)
        seats.append((y, mount, direction, faces))

    angles = tuple((i+.5) * math.tau / 16 for i in range(16))
    directions = tuple((math.cos(a), math.sin(a)) for a in angles)

    def ring(frame, center, bore, rim, color, *, width=SHOVEL_BEARING_WIDTH, material="steel"):
        group = tuple(range(len(parts), len(parts) + len(directions)))
        inside = tuple((bore*x, bore*z) for x, z in directions)
        outside = tuple((rim*x, rim*z) for x, z in directions)
        for i in range(len(directions)):
            j = (i + 1) % len(directions)
            points = (inside[i], outside[i], outside[j], inside[j])
            parts.append(Part(frame, material, "profile", center, (width,), points, color=color))
        return group

    # The fixed race clears the rotating race throughout its motion. Both
    # races are hollow, and the solver couples them at the shared hinge axis.
    cosine = math.cos(math.pi / len(directions))
    groups, seams = [], []
    for y, mount, direction, faces in seats:
        outer = ring("body", (hx, y, hz), .00502/cosine, SHOVEL_BEARING_RADIUS/cosine, "#adb8c1")
        inner = ring("shovel", (0., y-hy, 0.), .003/cosine, .005, "#617d86")
        clamp_color = "#54768a"
        ring_indices = ring("body", (hx, y, hz), SHOVEL_BEARING_RADIUS/cosine,
                            BEARING_CLAMP_RADIUS/cosine, clamp_color, material="aluminum")
        # Two lips retain the outer race along the axis while the inner race
        # and the shovel's connector can turn inside their openings.
        lips = tuple(ring("body", (hx, y+sign*.0035, hz), .0053/cosine, BEARING_CLAMP_RADIUS/cosine,
                          clamp_color, width=.001, material="aluminum") for sign in (-1, 1))
        flange = len(parts)
        z = hz + direction*(BEARING_CLAMP_RADIUS+BEARING_FLANGE_HEIGHT/2)
        parts.append(Part("body", "aluminum", "box", (hx, y, z),
                          (.038, BEARING_FLANGE_WIDTH, BEARING_FLANGE_HEIGHT), color=clamp_color))
        seams.extend(zip(ring_indices, ring_indices[1:] + ring_indices[:1]))
        for group in (outer, *lips):
            seams.extend(zip(ring_indices, group))
        seams.append((flange, ring_indices[3 if direction > 0 else 11]))

        first_screw = len(parts)
        near = hz + direction*BEARING_CLAMP_RADIUS
        for x, far in zip(screw_xs, faces):
            tip = far + direction*.0024
            for center, radius, height in (((near+tip)/2, .0015, abs(tip-near)),
                                            (near-direction*.0009, .00275, .0018),
                                            (far+direction*.0012, .003, .0024)):
                parts.append(Part("body", "steel", "cylinder", (x, y, center), (radius, height), color="#c4cdd3"))
        clamp = (*ring_indices, *lips[0], *lips[1], flange)
        groups.append(ShovelBearing(outer, inner, clamp, mount, tuple(range(first_screw, len(parts)))))
    return tuple(groups), tuple(seams)


def bearing_bolt_exit(supports, x, y, plane, direction, label):
    """Require a flat annular seat on both faces where the through bolt clamps."""
    front, back = (0, 1) if direction > 0 else (1, 0)
    far = []
    for i in range(8):
        angle = i * math.tau / 8
        u, v = x+.003*math.cos(angle), y+.003*math.sin(angle)
        spans = (vertical_span(part, u, v) for part in supports)
        span = next((s for s in spans if s and abs(s[front]-plane) <= .0001 and s[1]-s[0] >= .001-1e-9), None)
        if span is None:
            raise ValueError(f"{label}: both M3 screws need a flat seat on the specified chassis mount")
        far.append(span[back])
    if max(far)-min(far) > .0001:
        raise ValueError(f"{label}: both M3 locknuts need flat seats on the back of the chassis mount")
    return sum(far)/len(far)


def read_design(raw, lift, *, legacy=False, battery_size=MODULE_SIZE["battery"], drive_size=MODULE_SIZE["drive"],
                check_assembly=False, issues=None):
    object_fields(raw, ("wheels", "parts", "modules"), "design", optional=("hinge",) if lift else ())
    wheels = object_fields(raw["wheels"], ("wheelbase", "track", "diameter", "width"), "design.wheels",
                           optional=("hub_material", "tread_thickness"))
    hub_material = wheels.get("hub_material", "pa6_cf")
    if not isinstance(hub_material, str) or hub_material not in HUB_MATERIALS:
        raise ValueError(f"design.wheels.hub_material must be one of {', '.join(HUB_MATERIALS)}")
    dimensions = {}
    for field, lo, hi in (("wheelbase", 0., .30), ("track", 0., .30),
                          ("diameter", .050, .082 if legacy else .080), ("width", .012, .050)):
        value = wheels[field]
        try:
            dimensions[field] = bounded(value, lo, hi, f"design.wheels.{field}", mm=True)
        except ValueError as error:
            report(issues, str(error))
            # Oversize tires are still measurable in the inspection model.
            if field in ("diameter", "width") and type(value) in (int, float) and hi < value <= .30:
                dimensions[field] = float(value)
    tread = wheels.get("tread_thickness", DEFAULT_TREAD_THICKNESS)
    if "diameter" in dimensions:
        radius = dimensions["diameter"] / 2
        # Treat decimal values at the bore boundary as equal despite float rounding.
        if (type(tread) not in (int, float) or not 0 < tread < radius
                or not HUB_BORE_RADIUS + math.ulp(radius) < radius - tread < radius):
            limit = (radius - HUB_BORE_RADIUS) * 1000
            report(issues, f"design.wheels.tread_thickness must be greater than 0 and less than {limit:g} mm")
            tread = DEFAULT_TREAD_THICKNESS
    if dimensions.keys() >= {"track", "width"} and dimensions["track"] < dimensions["width"]:
        report(issues, "left and right wheel profiles overlap")
    if dimensions.keys() >= {"wheelbase", "diameter"} and dimensions["wheelbase"] < dimensions["diameter"]:
        report(issues, "front and rear wheel profiles overlap")
    hinge, angle = (), 0.
    if lift:
        data = object_fields(raw.get("hinge"), ("pos", "stowed_angle"), "design.hinge",
                             optional=("bearings",))
        hinge = position(data["pos"], -.15, .15, "hinge.pos")
        angle = bounded(data["stowed_angle"], *HINGE_LIMIT, "hinge.stowed_angle")
        if hinge[0] <= 0:
            raise ValueError("the shovel hinge must be at the front (+X)")
    entries = raw["parts"]
    if not isinstance(entries, list) or not 2 <= len(entries) <= MAX_STRUCTURAL_PARTS:
        raise ValueError(f"design requires 2–{MAX_STRUCTURAL_PARTS} structural parts")
    parts = []
    part_indices = {}
    for index, entry in enumerate(entries):
        try:
            part = parse_part(entry, lift)
        except ValueError as error:
            report(issues, f"design.parts[{index}]: {error}")
            continue
        geometry = (part.frame, tuple(sorted(tuple(round(v, 6) for v in point) for point in part.vertices())))
        if geometry in part_indices:
            first = part_indices[geometry]
            report(issues, f"design.parts[{index}]: duplicates the solid geometry of design.parts[{first}]")
        part_indices.setdefault(geometry, index)
        parts.append(part)
    if len(parts) == len(entries) and (
        not any(p.frame == "body" for p in parts) or lift and not any(p.frame == "shovel" for p in parts)
    ):
        raise ValueError("the chassis and each moving link need physical geometry")
    tilt_fields = [f"{name}_{axis}" for name in MODULE_SIZE for axis in ("roll", "pitch")]
    modules = object_fields(raw["modules"], ("drive", "battery"), "design.modules",
                            optional=("drive_yaw", "battery_yaw", *tilt_fields))
    drive = position(modules["drive"], -.15, .15, "modules.drive")
    battery = position(modules["battery"], -.15, .15, "modules.battery")
    yaws = [bounded(modules.get(name+"_yaw", 0), -math.pi, math.pi, name+"_yaw")
            for name in MODULE_SIZE]
    tilts = {key: quarter_turn(modules.get(key, 0), f"design.modules.{key}") for key in tilt_fields}
    if len(dimensions) != 4 or len(parts) != len(entries):
        return None
    if check_assembly:
        check_nested_parts({i: parts[i] for i in part_indices.values()}, issues)
    plate_seams = check_plate_seams(parts, issues)
    bearings = ()
    if lift and (check_assembly or "bearings" in data):
        try:
            bearings, bearing_seams = add_shovel_bearings(parts, hinge, data.get("bearings"))
            plate_seams += bearing_seams
        except ValueError as error:
            report(issues, str(error))
    axle, track, radius = (dimensions[key] / 2 for key in ("wheelbase", "track", "diameter"))
    design = Design(axle, track, radius, dimensions["width"], hinge, angle, tuple(parts), drive, battery, *yaws,
                    battery_size=battery_size, drive_size=drive_size, hub_material=hub_material,
                    plate_seams=plate_seams, tread_thickness=tread, shovel_bearings=bearings, **tilts)
    components = tuple(component_bounds(design))
    check_stowed_box(issues, components)
    floor = -.025 - radius
    for name, part_bounds in components:
        check_envelope(issues, name, part_bounds[2:], ((floor-.001, math.inf),),
                       "stowed vertical clearance", axes=(("-Z (down)", "+Z (up)"),))
    return design
