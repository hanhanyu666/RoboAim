"""Geometric inspection of mounting slots and closed nylon fastening loops."""

import math

import numpy as np

from .structural_joints import section_axes, section_contact


# Band thickness (m) and minimum loop tensile load (N) for T18R/T30R/T50R.
TIE_SIZES = {2.5: (.0011, 80.), 3.6: (.0011, 135.), 4.6: (.0012, 225.)}
FIT_CLEARANCE = .00025
RIM_OFFSET = .00005
EPS = 1e-9


def rectangle(center, half):
    x, y = center
    a, b = half
    return np.array([(x-a, y-b), (x+a, y-b), (x+a, y+b), (x-a, y+b)])


def section(part):
    """The CCW footprint of an existing horizontal plate tile."""
    corners = np.asarray(part.vertices()[::2])[:, :2]
    following = np.roll(corners, -1, axis=0)
    area = corners[:, 0] @ following[:, 1] - corners[:, 1] @ following[:, 0]
    return corners if area > 0. else corners[::-1]


def covered_segment(start, end, tiles):
    """Check continuous material along a rim, allowing seams between tiles."""
    spans = []
    for tile in tiles:
        if np.any(tile.max(axis=0) < np.minimum(start, end) - EPS) or np.any(
                tile.min(axis=0) > np.maximum(start, end) + EPS):
            continue
        edges = np.roll(tile, -1, axis=0) - tile
        normal = np.column_stack((-edges[:, 1], edges[:, 0]))
        first = np.einsum("ij,ij->i", start-tile, normal) + EPS**2
        last = np.einsum("ij,ij->i", end-tile, normal) + EPS**2
        if np.any((first < 0.) & (last < 0.)):
            continue
        enter = first < 0.
        leave = last < 0.
        low = max(0., np.max(first[enter] / (first[enter] - last[enter]), initial=0.))
        high = min(1., np.min(first[leave] / (first[leave] - last[leave]), initial=1.))
        if low <= high:
            spans.append((low, high))
    reached = 0.
    tolerance = EPS / np.linalg.norm(end-start)
    for low, high in sorted(spans):
        if low > reached + tolerance:
            return False
        reached = max(reached, high)
    return reached >= 1. - tolerance


def fit_slot(center, size, gauge, tiles):
    if np.any(size/2 < gauge - EPS):
        raise ValueError("slot is narrower than the selected cable tie with fitting clearance")
    band = rectangle(center, gauge)
    for tile in tiles:
        if np.any(tile.max(axis=0) < band.min(axis=0) - EPS) or np.any(
                tile.min(axis=0) > band.max(axis=0) + EPS):
            continue
        if section_contact(band, tile, np.vstack((np.eye(2), section_axes(tile)))) == "overlap":
            raise ValueError("the cable tie does not fit through the actual plate opening")
    rim = rectangle(center, size/2 + RIM_OFFSET)
    if not all(covered_segment(a, b, tiles) for a, b in zip(rim, np.roll(rim, -1, axis=0))):
        raise ValueError("the cable tie needs a closed through-slot surrounded by plate material")


def fit_loop(loop, parts, housing, *, layer=0.):
    """Check two separate slots and return the band centreline in link coordinates."""
    points = np.array([hole["pos"] for hole in loop["holes"]])
    difference = points[1]-points[0]
    span = math.hypot(*difference)
    if span <= EPS:
        raise ValueError("the two cable tie slots must be distinct")
    axis = difference / span
    across = np.array([-axis[1], axis[0]])
    projection = np.column_stack((axis, across))
    holes = points @ projection
    widths = np.array([hole["size_mm"][0] for hole in loop["holes"]]) / 1000
    if span <= widths.sum()/2 + 2*RIM_OFFSET:
        raise ValueError("the two cable tie slots need intervening plate material")
    width = loop["width_mm"]/1000
    thickness, strength = TIE_SIZES[loop["width_mm"]]
    gauge = np.array([thickness/2 + FIT_CLEARANCE, width/2 + FIT_CLEARANCE])
    tiles = [section(part) @ projection for part in parts]
    for hole, center in zip(loop["holes"], holes):
        fit_slot(center, np.asarray(hole["size_mm"])/1000, gauge, tiles)

    along, sideways = (housing[:, :2] @ projection).T
    low, high = along.min(), along.max()
    z_low, z_high = housing[:, 2].min(), housing[:, 2].max()
    near, far = holes[:, 0]
    line = holes[0, 1]
    half = thickness/2 + RIM_OFFSET
    if near > low-half or far < high+half or line-width/2 < sideways.min()-EPS or line+width/2 > sideways.max()+EPS:
        raise ValueError("the cable tie must pass through opposite slots and wrap over the device")
    plate = parts[0]
    plate_bottom, plate_top = plate.pos[2] + np.array([-1., 1.])*plate.size[0]/2
    if z_low < plate_top - .001:
        raise ValueError("the cable tie plate must be on the seating side of the wrapped device")
    top = z_high + half + layer
    bottom = plate_bottom - half - layer
    planar = ((near, bottom), (near, plate_top+half), (low-half, top),
              (high+half, top), (far, plate_top+half), (far, bottom))
    path = np.array([(*(x*axis + line*across), z) for x,z in planar])
    return path, np.r_[axis, 0.], np.r_[across, 0.], width, thickness, strength
