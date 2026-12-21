"""Headless multi-view 3D renderer for wheel-arena robot configurations.

Renders a crisp 2x2 quad-view PNG (Top + 300x300 mm inspection box, Side + 60 mm
stage-lip reference, Front, and 3/4 Isometric) from compiled MuJoCo geometry
and the replay wheel hubs, using numpy, mujoco, and the standard library.

Examples:
    python snapshot.py submissions/your-team/robot.json --out output/preview.png
    python snapshot.py chanfei --out output/chanfei-preview.png
    python snapshot.py submissions/your-team/robot.json --stowed --out output/stowed.png
"""

import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys
import zlib

os.environ.setdefault("MUJOCO_GL", "disable")

ROOT = Path(__file__).resolve().parent
if (ROOT / ".deps").is_dir():
    sys.path.insert(0, str(ROOT / ".deps"))

import mujoco as mj
import numpy as np

from arena.catalog import read_robot
from arena.design import DEFAULT_TREAD_THICKNESS, HUB_BORE_RADIUS, moved
from arena.hardware import sensor_housings
from arena.physics import World, shovel_angle


# Minimal 5x7 uppercase/ASCII bitmap font for zero-dependency panel labels.
_FONT = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "!": (0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04),
    "%": (0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "+": (0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00),
    ",": (0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06),
    "/": (0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    ":": (0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00),
    "=": (0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "[": (0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E),
    "]": (0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
    "|": (0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
}

MATERIAL_RGB = {
    "steel": (150, 160, 174),
    "aluminum": (184, 194, 206),
    "carbon_fiber": (46, 52, 60),
    "pa6_cf": (58, 65, 76),
    "nylon": (110, 118, 130),
    "pla": (124, 136, 152),
    "petg": (118, 134, 150),
    "polymer": (98, 108, 122),
    "acrylic": (165, 192, 212),
}

BUILTIN_ROBOTS = {
    "starship": (ROOT / "designs/starship/robot.json", False, True),
    "firmware-no-extra-protection": (ROOT / "robots/firmware.json", True, False),
    "national-2025": (ROOT / "robots/firmware-2025.json", True, False),
    "chanfei": (ROOT / "designs/low-profile/robot.json", False, True),
    "再看就把你铲飞": (ROOT / "designs/low-profile/robot.json", False, True),
    "low-profile": (ROOT / "designs/low-profile/robot.json", False, True),
    "short": (ROOT / "robots/short.json", False, False),
    "long": (ROOT / "robots/long.json", False, False),
}
_WIRED_FIXTURE = ROOT / "designs/wired/robot.json"
if _WIRED_FIXTURE.is_file():
    BUILTIN_ROBOTS["wired"] = (_WIRED_FIXTURE, False, True)


def hex_to_rgb(value, fallback=(120, 130, 145)):
    if not isinstance(value, str):
        return fallback
    s = value.strip().lstrip("#")
    if len(s) != 6:
        return fallback
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return fallback


def write_png(path: Path, rgb: np.ndarray):
    """Write an (H, W, 3) uint8 array to a PNG file using stdlib zlib."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _box_mesh(hx, hy, hz):
    verts = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float64)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5],
        [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)
    return verts, faces


def _cylinder_mesh(radius, half_len, segs=24):
    ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    cx, cy = radius * np.cos(ang), radius * np.sin(ang)
    top = np.column_stack([cx, cy, np.full(segs, half_len)])
    bot = np.column_stack([cx, cy, np.full(segs, -half_len)])
    centers = np.array([[0.0, 0.0, half_len], [0.0, 0.0, -half_len]])
    verts = np.vstack([top, bot, centers])
    c_top, c_bot = 2 * segs, 2 * segs + 1
    faces = []
    for i in range(segs):
        j = (i + 1) % segs
        faces.append([i, segs + i, segs + j])
        faces.append([i, segs + j, j])
        faces.append([c_top, i, j])
        faces.append([c_bot, segs + j, segs + i])
    return verts, np.asarray(faces, dtype=np.int32)


def _capsule_mesh(radius, half_len, segs=10):
    return _cylinder_mesh(radius, half_len + radius * 0.65, segs=segs)


def _replay_wheel():
    # Only this bundled rendering asset uses glTF here.
    data = (ROOT / "viewer/models/deke-wheel-hub.glb").read_bytes()
    header_size = struct.unpack_from("<I", data, 12)[0]
    header = json.loads(data[20:20+header_size])

    def array(index, dtype, elements):
        accessor = header["accessors"][index]
        view = header["bufferViews"][accessor["bufferView"]]
        offset = 28 + header_size + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return np.frombuffer(data, dtype=dtype, count=accessor["count"]*elements, offset=offset).reshape(-1, 3)

    wheel = {}
    for mesh in header["meshes"]:
        primitive = mesh["primitives"][0]
        wheel[mesh["name"]] = (array(primitive["attributes"]["POSITION"], "<f4", 3),
                               array(primitive["indices"], "<u4", 1))
    return wheel


def fit_wheel_vertices(vertices, radius, width, tread_thickness):
    """Fit both CAD layers around the same 48-sided interface and axle bore."""
    stock_radius = .0335
    stock_hub = stock_radius - DEFAULT_TREAD_THICKNESS
    face_angle = math.tau / 48
    radial = np.hypot(vertices[:, 0], vertices[:, 2])
    phase = np.arctan2(vertices[:, 2], vertices[:, 0]) / face_angle
    outline = math.cos(face_angle / 2) / np.cos((phase - np.floor(phase) - .5) * face_angle)
    bore = HUB_BORE_RADIUS * outline
    stock_join = stock_hub * outline
    hub_radius = radius - tread_thickness
    join = hub_radius * outline
    hub_stretch = (hub_radius - HUB_BORE_RADIUS) / (stock_hub - HUB_BORE_RADIUS)
    tread_stretch = (radius - join) / (stock_radius - stock_join)
    fitted = np.where(radial > stock_join, join + (radial - stock_join) * tread_stretch,
                      np.where(radial > bore, bore + (radial - bore) * hub_stretch, radial))
    scale = np.divide(fitted, radial, out=np.ones_like(fitted), where=radial > 0.)
    return vertices * np.column_stack((scale, np.full_like(scale, width / .040), scale))


def _sphere_mesh(radius):
    # Octahedron subdivided once -> 32 triangles
    v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    f = [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
    verts = list(v)
    mid_cache = {}

    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in mid_cache:
            p = 0.5 * (verts[a] + verts[b])
            p = p / np.linalg.norm(p)
            mid_cache[key] = len(verts)
            verts.append(p)
        return mid_cache[key]

    faces = []
    for a, b, c in f:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
    return np.asarray(verts, dtype=np.float64) * radius, np.asarray(faces, dtype=np.int32)


def _geom_color(name: str, robot) -> tuple[int, int, int]:
    base_rgb = hex_to_rgb(robot.color, (72, 118, 198))
    accent_rgb = hex_to_rgb(robot.accent_color, (170, 180, 194))
    wheel_rgb = hex_to_rgb(robot.wheel_color, (46, 50, 58))
    short = name[len("blue_"):] if name.startswith("blue_") else name

    if short in ("front_left", "front_right", "rear_left", "rear_right"):
        return wheel_rgb
    if "_motor_" in short:
        return (116, 124, 136)
    if short.startswith("part_"):
        try:
            idx = int(short.split("_")[1])
            part = robot.design.parts[idx]
            if part.color:
                return hex_to_rgb(part.color, base_rgb)
            return MATERIAL_RGB.get(part.material, base_rgb)
        except (IndexError, ValueError, AttributeError):
            return base_rgb
    if short.startswith("wire_"):
        try:
            ci = int(short.split("_")[1])
            cable = robot.cables[ci]
            if cable.power:
                return (218, 48, 48) if cable.gauge == "awg15" else (210, 68, 52)
            if cable.jacket_diameter:
                return (142, 148, 156)
            return (42, 46, 54)
        except (IndexError, ValueError, AttributeError):
            return (160, 55, 55)
    if "blade" in short:
        return accent_rgb
    if "guard" in short or "deck" in short or "assist" in short:
        return base_rgb
    if "post_" in short or "_nut_" in short or "_locknut_" in short:
        return (188, 192, 198)
    if "hardware_" in short or "ref_" in short:
        low = short.lower()
        if "battery" in low:
            return (222, 226, 232)
        if "controller" in low:
            return (34, 134, 72)
        if "drive" in low:
            return (28, 96, 156)
        if "pdb" in low or "distribution" in low:
            return (32, 120, 86)
        if "24v" in low or "traction" in low:
            return (126, 134, 146)
        if "5v" in low or "3v3" in low or "logic" in low or "aux" in low:
            return (54, 68, 86)
        if "edge_yellow" in low:
            return (236, 196, 38)
        if "edge" in low:
            return (44, 48, 56)
        if "adc" in low:
            return (132, 138, 148)
        if "lidar" in low:
            return (48, 76, 102)
        if "laser" in low:
            return (94, 78, 172)
        if "imu" in low:
            return (38, 158, 92)
        if "tag" in low or "camera" in low:
            return (56, 66, 80)
        return (110, 120, 134)
    if short.startswith("sensor_"):
        sid = short[len("sensor_"):]
        low = sid.lower()
        if "edge_yellow" in low:
            return (236, 196, 38)
        if low.startswith("edge"):
            return (44, 48, 56)
        if low.startswith("adc"):
            if "_pcb" in low:
                return (38, 152, 74)
            return (136, 142, 152)
        if low.startswith("lidar"):
            return (48, 82, 112)
        if low.startswith("laser"):
            return (94, 78, 172)
        if low.startswith("imu"):
            return (38, 158, 92)
        if low.startswith("gray"):
            return (48, 136, 136)
        if low.startswith("tag") or low.startswith("camera"):
            return (54, 64, 78)
        return (128, 136, 146)
    if short == "servo":
        return (48, 92, 158)
    return base_rgb


def extract_scene(robot, *, stowed=False, include_wires=True):
    """Compile robot in MuJoCo and return chassis-frame triangles, bounds, COM, and rays."""
    issues = {}
    short = read_robot(ROOT / "robots/short.json")
    world = World((robot, short), inspection_issues=issues)
    return (*_scene_geometry(world, stowed=stowed, include_wires=include_wires), issues)


def _scene_geometry(world, *, stowed, include_wires):
    robot = world.robots[0]
    m, d = world.model, world.data

    if robot.shovel == "lift":
        d.joint("blue_lift").qpos[0] = shovel_angle(robot) if stowed else 0.
    world.sync_wires()
    mj.mj_forward(m, d)

    body = world.body["blue"]
    b_pos = d.xpos[body].copy()
    b_rot = d.xmat[body].reshape(3, 3).copy()

    # Transform world point/rotation into chassis frame.
    def to_chassis(p_world, r_world):
        return (p_world - b_pos) @ b_rot, b_rot.T @ r_world

    tris_v = []
    tris_c = []
    wheel_z_min = None
    wheel_names = {"blue_front_left", "blue_front_right", "blue_rear_left", "blue_rear_right"}
    wheel_mesh = None
    if robot.design is not None:
        design = robot.design
        wheel_mesh = {name: fit_wheel_vertices(vertices, design.radius, design.width,
                                             design.tread_thickness)[faces]
                      for name, (vertices, faces) in _replay_wheel().items()}

    for g in range(m.ngeom):
        nm = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or ""
        if not nm.startswith("blue_") or nm.startswith("blue_debris_"):
            continue
        if int(m.geom_group[g]) == 5:
            continue
        if not include_wires and nm.startswith("blue_wire_"):
            continue

        gt = int(m.geom_type[g])
        sz = m.geom_size[g]
        gp, gr = to_chassis(d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3))
        color = _geom_color(nm, robot)
        if wheel_mesh is not None and nm in wheel_names:
            side = 1 if gp[1] > 0 else -1
            stock_color = (52, 59, 62)
            material = robot.design.hub_material
            hub_color = hex_to_rgb(robot.hub_color, stock_color if material == "pa6_cf" else MATERIAL_RGB[material])
            tread_color = hex_to_rgb(robot.wheel_color, stock_color)
            for label, rgb in (("road_tread", tread_color), ("road_hub", hub_color)):
                triangles = wheel_mesh[label]
                tris_v.append(triangles * [1, side, side] + gp)
                tris_c.append(np.broadcast_to(rgb, (len(triangles), 3)))
            zmin = gp[2] - robot.design.radius
            wheel_z_min = zmin if wheel_z_min is None else min(wheel_z_min, zmin)
            continue
        if gt == mj.mjtGeom.mjGEOM_BOX:
            lv, lf = _box_mesh(sz[0], sz[1], sz[2])
        elif gt == mj.mjtGeom.mjGEOM_CYLINDER:
            segs = 28 if nm in wheel_names else 16
            lv, lf = _cylinder_mesh(sz[0], sz[1], segs=segs)
        elif gt == mj.mjtGeom.mjGEOM_CAPSULE:
            lv, lf = _capsule_mesh(sz[0], sz[1], segs=8)
        elif gt == mj.mjtGeom.mjGEOM_SPHERE:
            lv, lf = _sphere_mesh(sz[0])
        elif gt == mj.mjtGeom.mjGEOM_MESH:
            did = int(m.geom_dataid[g])
            if did < 0:
                continue
            va, vn = int(m.mesh_vertadr[did]), int(m.mesh_vertnum[did])
            fa, fn = int(m.mesh_faceadr[did]), int(m.mesh_facenum[did])
            lv = m.mesh_vert[va:va + vn].astype(np.float64)
            lf = m.mesh_face[fa:fa + fn].astype(np.int32)
        else:
            continue

        wv = lv @ gr.T + gp
        if nm in wheel_names:
            zmin = float(wv[:, 2].min())
            wheel_z_min = zmin if wheel_z_min is None else min(wheel_z_min, zmin)

        tv = wv[lf]  # (T, 3, 3)
        tris_v.append(tv)
        tris_c.append(np.broadcast_to(color, (len(tv), 3)))

    for loops in world.tie_paths["blue"].values():
        for loop in loops:
            points = np.array(loop["points"])
            across = np.cross(points[-1]-points[0], (0., 0., 1.))
            across /= np.linalg.norm(across)
            for a, b in zip(points, np.roll(points, -1, axis=0)):
                span = np.linalg.norm(b-a)
                direction = (b-a)/span
                axes = np.column_stack((across, np.cross(direction, across), direction))
                vertices, faces = _box_mesh(loop["width"]/2, loop["thickness"]/2, span/2+.000075)
                vertices = vertices @ axes.T + (a+b)/2
                if loop["frame"] == "shovel":
                    vertices = np.array([moved(vertex, robot.design.hinge, world.lift_angle("blue"))
                                         for vertex in vertices])
                tris_v.append(vertices[faces])
                tris_c.append(np.broadcast_to((43, 48, 52), (len(faces), 3)))

    all_v = np.concatenate(tris_v, axis=0)
    all_c = np.concatenate(tris_c, axis=0)

    # Shift Z so the lowest tire contact (or lowest part) sits on ground z = 0.
    z_floor = wheel_z_min if wheel_z_min is not None else float(all_v[:, :, 2].min())
    all_v[:, :, 2] -= z_floor

    # Compute subtree COM in the same z>=0 chassis frame.
    com_world = d.subtree_com[body]
    com_local = (com_world - b_pos) @ b_rot
    com_local[2] -= z_floor

    # Collect sensor optical rays in z>=0 chassis frame.
    rays = []
    hinge_pos = np.array(robot.design.hinge, dtype=np.float64) if (robot.design and robot.design.hinge) else None
    lift_body = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "blue_lift")
    for s in robot.sensors:
        kind = s["kind"]
        if kind in ("imu", "encoder", "power"):
            continue
        ray_col = {
            "adc": (56, 224, 240),
            "laser": (196, 118, 255),
            "lidar": (255, 92, 188),
            "edge": (255, 190, 48),
            "edge_yellow": (255, 224, 48),
            "gray": (84, 232, 180),
            "tag": (88, 236, 120),
            "camera": (88, 236, 120),
        }.get(kind, (80, 220, 240))
        length = 0.045 if kind in ("edge", "edge_yellow", "gray") else 0.070
        try:
            housings = sensor_housings(s, robot.design)
        except (AttributeError, KeyError, TypeError, ValueError):
            housings = ()
        for h in housings:
            p = np.array(h.pos, dtype=np.float64)
            u = np.array(h.direction, dtype=np.float64)
            n = np.linalg.norm(u)
            if n < 1e-9:
                continue
            u = u / n
            if h.frame == "shovel" and lift_body >= 0 and hinge_pos is not None:
                lp, lr = to_chassis(d.xpos[lift_body], d.xmat[lift_body].reshape(3, 3))
                p = p @ lr.T + lp
                u = u @ lr.T
            p0 = p.copy()
            p0[2] -= z_floor
            p1 = p0 + u * length
            rays.append((p0, p1, ray_col))

    mins = all_v.reshape(-1, 3).min(axis=0)
    maxs = all_v.reshape(-1, 3).max(axis=0)
    return all_v, all_c, mins, maxs, com_local, rays


def _camera_basis(view: str):
    """Return (right, up, forward_to_cam) orthonormal basis for orthographic projection."""
    if view == "top":
        # +X points UP on screen (forward), +Y points LEFT on screen!
        right = np.array([0.0, -1.0, 0.0])
        up = np.array([1.0, 0.0, 0.0])
        fwd = np.array([0.0, 0.0, 1.0])
    elif view == "side":
        # Looking from -Y (right side of car): +X points RIGHT, +Z points UP
        right = np.array([1.0, 0.0, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        fwd = np.array([0.0, -1.0, 0.0])
    elif view == "front":
        # Looking from +X (head-on): +Y (car's left) points RIGHT on screen, +Z points UP
        right = np.array([0.0, 1.0, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        fwd = np.array([1.0, 0.0, 0.0])
    elif view == "rear":
        right = np.array([0.0, -1.0, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        fwd = np.array([-1.0, 0.0, 0.0])
    elif view == "iso_rear":
        fwd = np.array([-0.72, -0.58, 0.44])
        fwd /= np.linalg.norm(fwd)
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(world_up, fwd)
        right /= np.linalg.norm(right)
        up = np.cross(fwd, right)
    else:  # "iso" — classic front-right 3/4 view matching viewer screenshots
        fwd = np.array([0.74, -0.58, 0.44])
        fwd /= np.linalg.norm(fwd)
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(world_up, fwd)
        right /= np.linalg.norm(right)
        up = np.cross(fwd, right)
    return right, up, fwd


def _draw_line(img, x0, y0, x1, y1, color, dashed=False, thickness=1):
    h, w, _ = img.shape
    dx, dy = x1 - x0, y1 - y0
    steps = int(max(abs(dx), abs(dy))) + 1
    if steps <= 1:
        return
    xs = np.rint(np.linspace(x0, x1, steps)).astype(np.int32)
    ys = np.rint(np.linspace(y0, y1, steps)).astype(np.int32)
    if dashed:
        keep = (np.arange(steps) // 6) % 2 == 0
        xs, ys = xs[keep], ys[keep]
    for oy in range(-(thickness // 2), (thickness + 1) // 2):
        for ox in range(-(thickness // 2), (thickness + 1) // 2):
            px, py = xs + ox, ys + oy
            m = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            img[py[m], px[m]] = color


def _draw_text(img, x, y, text, color=(232, 238, 246), scale=2):
    h, w, _ = img.shape
    cx = int(x)
    for ch in text.upper():
        glyph = _FONT.get(ch, _FONT[" "])
        for row_i, bits in enumerate(glyph):
            if not bits:
                continue
            for col_i in range(5):
                if bits & (1 << (4 - col_i)):
                    py0 = y + row_i * scale
                    px0 = cx + col_i * scale
                    py1, px1 = min(h, py0 + scale), min(w, px0 + scale)
                    if py0 < h and px0 < w and py1 > 0 and px1 > 0:
                        img[max(0, py0):py1, max(0, px0):px1] = color
        cx += 6 * scale


def render_panel(tris_v, tris_c, rays, view, width, height, *, bg=(28, 32, 40), span_m=0.38, fit_center=(0., 0.)):
    """Rasterize shaded 3D triangles + reference guides into an (H, W, 3) uint8 panel."""
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:] = bg
    zbuf = np.full((height, width), -1e9, dtype=np.float32)

    right, up, fwd = _camera_basis(view)
    # Center vertically around vehicle midpoint; horizontally at chassis origin (0, 0).
    z_mid = 0.5 * float(tris_v[:, :, 2].max())
    center = np.array([0.0, 0.0, 0.0 if view == "top" else z_mid], dtype=np.float64)

    rel = tris_v - center  # (T, 3, 3)
    px = rel @ right
    py = rel @ up
    pz = rel @ fwd

    scale = min(width, height) * 0.84 / span_m
    sx = width * 0.5 + px * scale
    sy = height * 0.53 - py * scale

    # Pre-draw subtle background reference grid / floor lines BEFORE 3D geometry.
    def proj_pt(p):
        r = p - center
        return (width * 0.5 + float(r @ right) * scale, height * 0.53 - float(r @ up) * scale)

    if view == "top":
        # A 300 mm inspection square can move to the centre of the footprint.
        fit_x, fit_y = fit_center
        corners = [
            np.array([fit_x-.15, fit_y-.15, 0.0]), np.array([fit_x+.15, fit_y-.15, 0.0]),
            np.array([fit_x+.15, fit_y+.15, 0.0]), np.array([fit_x-.15, fit_y+.15, 0.0]),
        ]
        pts = [proj_pt(c) for c in corners]
        for i in range(4):
            _draw_line(img, *pts[i], *pts[(i + 1) % 4], (84, 198, 224), dashed=True, thickness=2)
        # Center crosshairs
        _draw_line(img, *proj_pt(np.array([-0.17, 0.0, 0.0])), *proj_pt(np.array([0.17, 0.0, 0.0])), (52, 60, 72))
        _draw_line(img, *proj_pt(np.array([0.0, -0.17, 0.0])), *proj_pt(np.array([0.0, 0.17, 0.0])), (52, 60, 72))
    elif view in ("side", "front", "rear"):
        # Ground plane z = 0 and 60 mm stage lip height reference line
        axis = np.array([0.19, 0.0, 0.0]) if view == "side" else np.array([0.0, 0.19, 0.0])
        _draw_line(img, *proj_pt(-axis), *proj_pt(axis), (96, 108, 124), thickness=2)
        lip = np.array([0.0, 0.0, 0.060])
        _draw_line(img, *proj_pt(-axis + lip), *proj_pt(axis + lip), (196, 148, 62), dashed=True, thickness=1)
        lx, ly = proj_pt(axis + lip)
        _draw_text(img, max(8, int(lx) - 62), max(8, int(ly) - 14), "60MM", (214, 166, 78), scale=1)
    else:
        # Isometric ground shadow grid (-0.15..0.15 m)
        for v in (-0.15, -0.075, 0.0, 0.075, 0.15):
            _draw_line(img, *proj_pt(np.array([v, -0.15, 0.0])), *proj_pt(np.array([v, 0.15, 0.0])), (44, 50, 62))
            _draw_line(img, *proj_pt(np.array([-0.15, v, 0.0])), *proj_pt(np.array([0.15, v, 0.0])), (44, 50, 62))

    # Flat Phong lighting (key light from upper front-left + fill from opposite side).
    e1 = tris_v[:, 1] - tris_v[:, 0]
    e2 = tris_v[:, 2] - tris_v[:, 0]
    norms = np.cross(e1, e2)
    nlen = np.linalg.norm(norms, axis=1, keepdims=True)
    valid = nlen[:, 0] > 1e-12
    norms = np.where(valid[:, None], norms / np.maximum(nlen, 1e-12), np.array([0.0, 0.0, 1.0]))

    # Two-sided shading aligned toward camera so inverted mesh windings never go black.
    facing = (norms @ fwd) < 0.0
    norms = np.where(facing[:, None], -norms, norms)

    l_key = (0.55 * fwd + 0.65 * up - 0.52 * right)
    l_key /= np.linalg.norm(l_key)
    l_fill = (0.35 * fwd - 0.25 * up + 0.85 * right)
    l_fill /= np.linalg.norm(l_fill)

    nd1 = np.maximum(0.0, norms @ l_key)
    nd2 = np.maximum(0.0, norms @ l_fill)
    shade = np.clip(0.32 + 0.58 * nd1 + 0.22 * nd2, 0.0, 1.12)
    shaded = np.clip(tris_c * shade[:, None], 0.0, 255.0).astype(np.uint8)

    # Bounding boxes & rasterization
    x0 = np.maximum(0, np.floor(sx.min(axis=1)).astype(np.int32))
    x1 = np.minimum(width - 1, np.ceil(sx.max(axis=1)).astype(np.int32))
    y0 = np.maximum(0, np.floor(sy.min(axis=1)).astype(np.int32))
    y1 = np.minimum(height - 1, np.ceil(sy.max(axis=1)).astype(np.int32))

    ax, ay = sx[:, 0], sy[:, 0]
    bx, by = sx[:, 1], sy[:, 1]
    cx, cy = sx[:, 2], sy[:, 2]
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    # Paint far-to-near only improves branch misses; exact Z-buffer resolves all overlaps.
    active = np.flatnonzero(valid & (np.abs(area) > 0.05) & (x1 >= x0) & (y1 >= y0))
    for i in active:
        ix0, ix1, iy0, iy1 = int(x0[i]), int(x1[i]), int(y0[i]), int(y1[i])
        xs = np.arange(ix0, ix1 + 1, dtype=np.float32)[None, :] + 0.5
        ys = np.arange(iy0, iy1 + 1, dtype=np.float32)[:, None] + 0.5
        inv_a = 1.0 / area[i]
        w0 = ((bx[i] - xs) * (cy[i] - ys) - (by[i] - ys) * (cx[i] - xs)) * inv_a
        w1 = ((cx[i] - xs) * (ay[i] - ys) - (cy[i] - ys) * (ax[i] - xs)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        z_interp = w0 * pz[i, 0] + w1 * pz[i, 1] + w2 * pz[i, 2]
        sub_z = zbuf[iy0:iy1 + 1, ix0:ix1 + 1]
        upd = inside & (z_interp > sub_z)
        if upd.any():
            sub_z[upd] = z_interp[upd]
            img[iy0:iy1 + 1, ix0:ix1 + 1][upd] = shaded[i]

    # Overlay sensor optical rays cleanly on top so every sensor direction is unmistakable.
    for p0, p1, rcol in rays:
        _draw_line(img, *proj_pt(p0), *proj_pt(p1), rcol, thickness=2)

    # Axis indicator on Top view (+X front arrow)
    if view == "top":
        a0 = proj_pt(np.array([0.155, 0.0, 0.0]))
        a1 = proj_pt(np.array([0.185, 0.0, 0.0]))
        _draw_line(img, *a0, *a1, (240, 82, 82), thickness=2)
        _draw_text(img, int(a1[0]) + 6, max(4, int(a1[1]) - 4), "+X FRONT", (240, 108, 108), scale=1)
        _draw_text(img, 12, height - 20, "300X300MM BOX", (84, 198, 224), scale=1)

    labels = {
        "top": "TOP (+Z)",
        "side": "RIGHT SIDE (-Y, +X RIGHT)",
        "front": "FRONT (+X)",
        "rear": "REAR (-X)",
        "iso": "ISOMETRIC 3/4 FRONT",
        "iso_rear": "ISOMETRIC 3/4 REAR",
    }
    _draw_text(img, 12, 10, labels.get(view, view.upper()), (228, 236, 246), scale=2)
    return img


def load_target(target: str, require_hardware: bool | None):
    if target in BUILTIN_ROBOTS:
        path, ref, req = BUILTIN_ROBOTS[target]
        issues = {}
        robot = read_robot(path, reference=ref, require_hardware=req if require_hardware is None else require_hardware, issues=issues)
        return robot, Path(target).stem, issues
    path = Path(target)
    if not path.is_file():
        raise FileNotFoundError(f"robot configuration not found: {path}")
    issues = {}
    if require_hardware is None:
        # Auto-detect whether hardware block is present so partial WIP drafts still render.
        import json
        raw = json.loads(path.read_text(encoding="utf-8"))
        require_hardware = bool(raw.get("hardware"))
    robot = read_robot(path, require_hardware=require_hardware, issues=issues)
    return robot, path.parent.name if path.stem == "robot" else path.stem, issues


def main():
    parser = argparse.ArgumentParser(description="Render headless 3D multi-view PNG snapshot of a robot.json")
    parser.add_argument("robot", help="Path to robot.json or official baseline alias (starship, national-2025, chanfei)")
    parser.add_argument("--out", type=Path, help="Output PNG path (default: output/<name>-preview.png)")
    parser.add_argument("--view", choices=("quad", "iso", "iso_rear", "top", "side", "front", "rear"), default="quad")
    parser.add_argument("--width", type=int, default=1280, help="Output image width in pixels (default: 1280)")
    parser.add_argument("--height", type=int, default=960, help="Output image height in pixels (default: 960)")
    parser.add_argument("--stowed", action="store_true", help="Render lift shovel at stowed_angle")
    parser.add_argument("--no-rays", action="store_true", help="Hide sensor optical direction rays")
    parser.add_argument("--no-wires", action="store_true", help="Hide routed cable geometry")
    args = parser.parse_args()

    robot, stem, issues = load_target(args.robot, require_hardware=None)
    if robot is None:
        raise RuntimeError(f"Could not parse robot configuration: {issues}")
    world = World((robot, read_robot(ROOT / "robots/short.json")), inspection_issues=issues)
    tris_v, tris_c, mins, maxs, com, rays = _scene_geometry(
        world, stowed=args.stowed, include_wires=not args.no_wires
    )
    if args.no_rays:
        rays = []

    fit_min, fit_max = world.inspected_bounds["blue"]
    fit_center = (fit_min[:2] + fit_max[:2]) / 2
    length_mm, width_mm, height_mm = (round(float(m) * 1000.0, 1) for m in fit_max - fit_min)
    span_m = max(0.36, float(max(maxs[0] - mins[0], maxs[1] - mins[1], maxs[2] - mins[2])) * 1.28)

    header_h = 44
    canvas = np.empty((args.height, args.width, 3), dtype=np.uint8)
    canvas[:] = (18, 22, 28)

    body_h = args.height - header_h
    if args.view == "quad":
        pw, ph = args.width // 2, body_h // 2
        views = [("top", 0, 0), ("iso", 1, 0), ("side", 0, 1), ("front", 1, 1)]
        for vname, col_i, row_i in views:
            panel = render_panel(tris_v, tris_c, rays, vname, pw, ph, span_m=span_m, fit_center=fit_center)
            y0 = header_h + row_i * ph
            x0 = col_i * pw
            canvas[y0:y0 + ph, x0:x0 + pw] = panel
        # Subtle panel dividers
        canvas[header_h + ph - 1:header_h + ph + 1, :] = (54, 64, 78)
        canvas[header_h:, pw - 1:pw + 1] = (54, 64, 78)
    else:
        panel = render_panel(tris_v, tris_c, rays, args.view, args.width, body_h, span_m=span_m, fit_center=fit_center)
        canvas[header_h:header_h + body_h, :args.width] = panel

    # Header bar text (ASCII safe)
    safe_tag = "".join(ch if ch.upper() in _FONT else " " for ch in stem).strip() or "ROBOT"
    n_cables = len(robot.hardware.cables) if robot.hardware else len(robot.cables)
    def _count_sensor(s):
        try:
            return len(sensor_housings(s, robot.design)) or 1
        except (AttributeError, KeyError, TypeError, ValueError):
            return 1
    n_sensors = sum(_count_sensor(s) for s in robot.sensors)
    header = (
        f"{safe_tag} | {robot.mass:.3f}KG | {length_mm:g}X{width_mm:g}X{height_mm:g}MM "
        f"| COM({com[0]*1000:+.0f}, {com[1]*1000:+.0f}, {com[2]*1000:.0f})MM | S:{n_sensors} W:{n_cables}"
    )
    if args.stowed:
        header += " | STOWED"
    _draw_text(canvas, 14, 15, header, (236, 242, 250), scale=2)
    canvas[header_h - 1:header_h, :] = (66, 78, 96)

    out = args.out or (ROOT / "output" / f"{stem}-preview.png")
    write_png(out, canvas)
    print(f"Saved snapshot: {out.resolve()} ({args.width}x{args.height}, {robot.mass:.4f} kg, "
          f"footprint {length_mm}x{width_mm}x{height_mm} mm)")
    if issues:
        print(f"Note: {len(issues)} inspection warning(s) present while rendering.", file=sys.stderr)


if __name__ == "__main__":
    main()
