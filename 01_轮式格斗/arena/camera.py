"""Optical calibration and physical tag geometry used in match observations."""

from functools import cache
import math
from pathlib import Path
from typing import NamedTuple
import xml.etree.ElementTree as ET

import numpy as np

from .hardware import camera_axes

WIDTH, HEIGHT = 320, 240
DEFAULT_FPS = 60
TAG_FOVY = math.degrees(2 * math.acos(.79))
# The viewer prints a 104/128-wide marker on a 150 mm face. Its black
# border occupies the central 96/120 of the tag36h11 texture.
TAG_SIZE = .150 * (104 / 128) * (96 / 120)
BLOCK_HALF = .075
# BoxGeometry texture orientation. Each pair is printed right and up,
# expressed in block axes, for the +X, -X, +Y, -Y, +Z and -Z faces.
FACE_AXES = (((0,0,-1),(0,1,0)), ((0,0,1),(0,1,0)),
             ((1,0,0),(0,0,-1)), ((1,0,0),(0,0,1)),
             ((1,0,0),(0,1,0)), ((-1,0,0),(0,1,0)))


class TagFace(NamedTuple):
    normal: np.ndarray
    center: np.ndarray
    corners: np.ndarray
    witness_points: np.ndarray
    code_grid: np.ndarray


# tag36h11 has six data cells and one black border cell on each side.
TAG_CELLS = 8
cell_edges = np.linspace(-TAG_SIZE/2, TAG_SIZE/2, TAG_CELLS + 1)
TAG_FACES = []
for right, up in FACE_AXES:
    right, up = np.asarray(right), np.asarray(up)
    normal = np.cross(right, up)
    face = BLOCK_HALF * normal
    r, u = BLOCK_HALF * right, BLOCK_HALF * up
    corners = np.array([face-r+u, face+r+u, face+r-u, face-r-u])
    # Nudge edge rays 75 nm onto the surface to avoid a miss at a shared vertex.
    perimeter = face + (corners - face) * (1 - 1e-6)
    witnesses = np.vstack((perimeter, (perimeter + np.roll(perimeter, 1, axis=0))/2, face))
    grid = face + cell_edges[None,:,None]*right - cell_edges[:,None,None]*up
    TAG_FACES.append(TagFace(normal, face, corners, witnesses, grid))


def resolved_tag_cells(grid):
    """Every printed cell must span a sensor pixel in both grid directions."""
    corners = (grid[:-1,:-1], grid[:-1,1:], grid[1:,1:], grid[1:,:-1])
    for i, corner in enumerate(corners):
        edge = corners[(i+1) % 4] - corner
        length = np.hypot(edge[:,:,0], edge[:,:,1])
        if np.any(length == 0):
            return False
        for opposite in (corners[(i+2) % 4], corners[(i+3) % 4]):
            delta = opposite - corner
            height_times_length = edge[:,:,0]*delta[:,:,1] - edge[:,:,1]*delta[:,:,0]
            if np.any(height_times_length < length):
                return False
    return True


def visible_face_boundary(corners, support):
    """Remove only the contact solver overlap with the surface supporting the cube."""
    if support is None:
        return corners
    height, penetration = support
    lowest = corners[:,2].min()
    if lowest >= height or lowest < height - penetration - 1e-6:
        return corners
    vertices = []
    for start, end in zip(corners, np.roll(corners, -1, axis=0)):
        dz0, dz1 = start[2] - height, end[2] - height
        if dz0 > 0:
            vertices.append(start)
        if (dz0 > 0) != (dz1 > 0):
            vertices.append(start + (end-start) * (dz0/(dz0-dz1)))
    return np.asarray(vertices).reshape(-1,3)


def face_pixels(quad):
    """Integer sensor-pixel centres inside the projected physical face."""
    x0, y0 = np.ceil(quad.min(axis=0)).astype(int)
    x1, y1 = np.floor(quad.max(axis=0)).astype(int)
    yy, xx = np.ogrid[y0:y1+1, x0:x1+1]
    inside = np.ones((len(yy), xx.size), dtype=bool)
    for start, end in zip(quad, np.roll(quad, -1, axis=0)):
        dx, dy = end - start
        inside &= dx*(yy-start[1]) - dy*(xx-start[0]) > 1e-9
    row, col = np.nonzero(inside)
    return col + x0, row + y0

TAG_IDS = {"neutral": 0, "blue": 1, "yellow": 2}
TEXTURES = Path(__file__).resolve().parents[1] / "viewer/textures"


def frame_due(now, fps):
    return now == 0 or now * fps // 1000 != (now - 1) * fps // 1000


def camera_ids(robot):
    return tuple(s["id"] for s in robot.sensors if s["kind"] == "camera")


def tag_texture(tag):
    return f"tag36h11-{TAG_IDS[tag]}.png"


@cache
def tag_assets():
    return {tag_texture(tag): (TEXTURES / tag_texture(tag)).read_bytes() for tag in TAG_IDS}


def add_tag_materials(assets):
    for team in TAG_IDS:
        name = f"tag_{team}"
        ET.SubElement(assets, "texture", name=name, type="cube", file=tag_texture(team))
        ET.SubElement(assets, "material", name=name, texture=name, specular="0", emission=".30")


def camera_name(team, device):
    return f"{team}_{device}"


def add_cameras(body, team, robot):
    for sensor in robot.sensors:
        if sensor["kind"] != "camera":
            continue
        link = body.find(f"body[@name='{team}_lift']") if sensor["mount"] == "shovel" else body
        if link is None:
            link = body
        ray = sensor["rays"][0]
        side, up, _ = camera_axes(ray["dir"])
        right = tuple(-v for v in side)
        ET.SubElement(link, "camera", name=camera_name(team, sensor["id"]),
                      pos=" ".join(map(str, ray["pos"])), xyaxes=" ".join(map(str, (*right, *up))),
                      fovy=str(sensor["fovy_deg"]))
