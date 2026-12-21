"""Directional limit loads of a mounted device, expressed in housing coordinates."""
from itertools import product

import numpy as np


# Effective joint pressures (kPa): pull-off, shear, bearing. These are arena
# calibration parameters for an installed assembly, not bulk material strengths.
PROBE = (70., 105., 450.)
BOARD = (16., 24., 160.)
POWER_CASE = (22., 34., 240.)
MOUNT_PRESSURE = {
    **dict.fromkeys(("edge", "gray", "adc", "laser"), PROBE),
    # The cylindrical yellow switch uses a smaller end-face seating footprint.
    "edge_yellow": (350., 520., 850.),
    **dict.fromkeys(("stm32f1", "stm32f103", "stm32h7", "imu", "power", "pdb", "pdb-dual", "3v3", "luckfox-board"), BOARD),
    **dict.fromkeys(("5v", "24v", "motor_driver"), POWER_CASE),
    "battery": (12., 20., 180.),
    "tag": (110., 150., 380.), "camera": (110., 150., 380.), "lidar": (40., 60., 260.),
}
# Room-temperature reference products and installation assumptions are in README.
TIE_LOOP_N = 80.                 # HellermannTyton T18R minimum loop tensile load
TIE_SIDE_FRACTION = .30          # assumed resistance to sliding under one loop
HOOK_SHEAR_PA, HOOK_PULL_PA = 152000., 76000.
HOOK_PEEL_N_M = 2.2 * 4.44822 / .0254  # 3M 90-degree peel, lbf/in -> N/m
GLUE_SHEAR_PA, GLUE_PEEL_N_M = 1.7e6, 2300.
GLUE_BEAD_WIDTH = .003

DIRECTIONS = np.array([v for v in product((-1., 0., 1.), repeat=3) if any(v)])
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1)[:, None]


def material_factor(material_name, thickness):
    material = {"aluminum": 1.10, "steel": 1.20, "carbon_fiber": 1.,
                "pa6_cf": .90, "petg": .75, "pla": .70, "polymer": .75, "acrylic": .65, "nylon": .80}
    return material[material_name] * min(1., (thickness/.004)**.5)


def support_factor(part):
    thickness = min(part.size)
    if part.shape == "profile" and not part.plate:
        outline = np.asarray(part.outline)
        edges = np.roll(outline, -1, axis=0) - outline
        normals = np.column_stack((-edges[:, 1], edges[:, 0]))
        lengths = np.linalg.norm(normals, axis=1)
        normals = normals[lengths > 0.] / lengths[lengths > 0., None]
        thickness = min(thickness, min(np.ptp(outline @ normals.T, axis=0)))
    elif part.shape == "cylinder":
        thickness = min(2*part.size[0], part.size[1])
    return material_factor(part.material, thickness)


RIGID_MOUNTS = {"screws", "nylon_standoffs", "locknuts", "clamp"}
MIN_CAPTURE_WIDTH = .00025


def narrow_contact_axes(points, tangents):
    """Find the missing tangential span of positive-area face samples."""
    projected = points[:, tangents]
    if len(projected) == 1:
        return tangents
    if np.all(np.ptp(projected, axis=0) <= 1e-9):
        return tangents
    _, spread, axes = np.linalg.svd(projected - projected[0], full_matrices=False)
    if spread[1] <= 1e-9:
        return [tangents[int(np.argmax(abs(axes[1])))]]
    return []


def seating_faces(patches):
    """Representative normals of actual contact faces, weighted by sampled area."""
    if not patches:
        return np.empty((0, 3))
    normals = np.vstack([patch[1] for patch in patches.values()])
    areas = np.concatenate([patch[2] for patch in patches.values()])
    axis = np.argmax(np.abs(normals), axis=1)
    groups = (axis+1) * np.sign(normals[np.arange(len(axis)), axis])
    faces = []
    for group in np.unique(groups):
        mask = groups == group
        # Disregard isolated samples on a bevel when deciding whether two
        # opposing jaws grip the part. All samples still carry bearing load.
        area = areas[mask].sum()
        if area >= .01 * areas.sum():
            normal = areas[mask] @ normals[mask]
            faces.append((area, normal / np.linalg.norm(normal)))
    return np.array([n for area,n in sorted(faces,key=lambda item:-item[0])])


def projected_hull(points):
    points = sorted(set(map(tuple, points)))
    if len(points) < 3:
        return np.asarray(points)

    def chain(ordered):
        boundary = []
        for x, y in ordered:
            while len(boundary) >= 2:
                (ax, ay), (bx, by) = boundary[-2:]
                if (bx-ax)*(y-ay) - (by-ay)*(x-ax) > 1e-14:
                    break
                boundary.pop()
            boundary.append((x, y))
        return boundary[:-1]

    return np.asarray(chain(points) + chain(reversed(points)))


def contact_faces_overlap(first, second):
    polygon, boundary = projected_hull(first), projected_hull(second)
    if min(len(polygon), len(boundary)) < 3:
        return False
    for a, b in zip(boundary, np.roll(boundary, -1, axis=0)):
        edge = b - a
        signed = (polygon - a) @ np.array([-edge[1], edge[0]])
        clipped = []
        for i, point in enumerate(polygon):
            d, last = signed[i], signed[i - 1]
            if (d >= 0.) != (last >= 0.):
                clipped.append((last * point - d * polygon[i - 1]) / (last - d))
            if d >= 0.:
                clipped.append(point)
        if len(clipped) < 3:
            return False
        polygon = np.asarray(clipped)
    edges = np.roll(polygon, -1, axis=0) - polygon
    length = np.linalg.norm(edges, axis=1)
    edges = edges[length > 1e-9] / length[length > 1e-9, None]
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    return len(edges) >= 3 and float(np.ptp(polygon @ normals.T, axis=0).min()) >= MIN_CAPTURE_WIDTH


def captive_rectangular_mount(patches):
    """Opposing face patches with overlapping area block all rigid motion."""
    if not patches:
        return False
    points, normals, _ = (np.concatenate(items) for items in zip(*patches.values()))
    for axis in range(3):
        tangents = [other for other in range(3) if other != axis]
        front = points[normals[:, axis] > 1. - 1e-8][:, tangents]
        back = points[normals[:, axis] < -1. + 1e-8][:, tangents]
        # In the shared projection, the velocity toward a stop must be zero
        # from both sides. A two-dimensional area also forbids rocking.
        if not contact_faces_overlap(front, back):
            return False
    return True


class Fixture:
    """Sample the virtual work to slide, pull, or rotate a device out of its seat."""

    def __init__(self, kind, patches, primary, support_factors=None, method=None, *, shared_seats=(), ties=()):
        # patches maps a physical support name to housing-local sample positions
        # (m), outward normals and tributary areas (m²). Each sample belongs
        # to only one support, even when overlapping parts cover the same face.
        if primary is None and patches:
            primary = max(patches, key=lambda name: np.sum(patches[name][2]))
        self.method = method
        self.locked = method in RIGID_MOUNTS
        self.rest_normal = None
        self.primary = primary
        primary_names = next((set(seat) for seat in shared_seats if primary in seat), {primary})
        seats = [patch for name, patch in patches.items() if name in primary_names]
        contact_area = sum(np.sum(area) for _, _, area in seats)
        if method is None and patches:
            faces = seating_faces(patches)
            if not np.any(faces @ faces.T < -.9):
                self.rest_normal = faces[0]
        pivots = [np.zeros(3)]
        if seats:
            points, _, area = (np.concatenate(items) for items in zip(*seats))
            center = np.average(points, axis=0, weights=area)
            pivots.append(center)
            # Rocking about either edge of a seat can pry the opposite edge up.
            for axis in range(3):
                for edge in (min, max):
                    pivot = center.copy()
                    pivot[axis] = edge(points[:, axis])
                    pivots.append(pivot)
        pivots = np.unique(np.round(pivots, 9), axis=0)
        rotations = np.vstack((np.eye(3), -np.eye(3)))
        self.modes = np.vstack([np.column_stack((DIRECTIONS, np.zeros_like(DIRECTIONS)))] + [
            np.column_stack((-np.cross(rotations, pivot), rotations)) for pivot in pivots])
        self.supports = {}
        self.rest_slip = np.zeros(len(self.modes)) if self.rest_normal is not None else None
        rest_area = 0.
        pull, shear, bearing = np.array(MOUNT_PRESSURE[kind]) * 1000.
        self.bearing = bearing
        for name, (points, normals, area) in patches.items():
            motion = (self.modes[:, None, :3]
                      + np.cross(self.modes[:, None, 3:], points[None, :, :]))
            normal = np.einsum("mij,ij->mi", motion, normals)
            resistance = bearing * np.maximum(0., normal)
            if self.rest_normal is not None:
                # Dry bearing: unilateral support, no bond. Sliding resistance
                # scales with the current compressive load on the seating face.
                seat = (normals @ self.rest_normal) > .9
                if seat.any():
                    tangent = motion[:,seat] - normal[:,seat,None] * normals[seat]
                    self.rest_slip += np.linalg.norm(tangent,axis=2) @ area[seat]
                    rest_area += area[seat].sum()
            elif name in primary_names and not self.locked:
                tangent = motion - normal[:, :, None] * normals
                # Equivalent square of the measured contact patch. A glue bead
                # covers one strip. A hook-and-loop patch covers the full seat.
                span = np.sqrt(contact_area)
                joint_pull, joint_shear = pull, shear
                if method == "cable_tie" and not ties:
                    joint_pull = TIE_LOOP_N / contact_area
                    joint_shear = TIE_SIDE_FRACTION * joint_pull
                elif method == "cable_tie":
                    joint_pull = joint_shear = 0.
                elif method in ("hot_glue", "hook_loop"):
                    if method == "hot_glue":
                        bead = min(GLUE_BEAD_WIDTH, span)
                        joint_shear = GLUE_SHEAR_PA * bead / span
                        # Peel initiation is used conservatively for normal pull.
                        joint_pull = GLUE_PEEL_N_M * bead / contact_area
                        peel = joint_pull
                    else:
                        joint_shear, joint_pull = HOOK_SHEAR_PA, HOOK_PULL_PA
                        peel = min(joint_pull, HOOK_PEEL_N_M / span)
                    joint_pull = np.where(self.modes[:, 3:].any(axis=1), peel, joint_pull)[:, None]
                resistance += (joint_pull * np.maximum(0., -normal)
                               + joint_shear * np.linalg.norm(tangent, axis=2))
            # Additional touching stops bear compression only. A cover with a
            # clearance still blocks external collisions, but is not a clamp.
            factor = support_factors.get(name, 1.) if support_factors is not None else 1.
            self.supports[name] = np.sum(resistance * area, axis=1) * factor
        self.tie_pulls = {}
        self.tie_slips = {}
        for i, (points, axis, across, upward, strength) in enumerate(ties, 1):
            # A motion in the plane of a band stretches it. Motion along the
            # width of the band only has frictional resistance. Use its contact
            # area so a pivot through the centre does not erase edge loading.
            motion = self.modes[:, None, :3] + np.cross(self.modes[:, None, 3:], points)
            stretch = strength * np.mean(np.hypot(motion @ axis, np.maximum(0., motion @ upward)), axis=1)
            slip = strength * TIE_SIDE_FRACTION * np.mean(abs(motion @ across), axis=1)
            name = f"cable_tie/{i}"
            self.tie_pulls[name] = stretch
            self.tie_slips[name] = slip
            self.supports[name] = stretch + slip
        if rest_area:
            self.rest_slip /= rest_area
        self.refresh()

    def refresh(self):
        self.capacity = sum(self.supports.values(), np.zeros(len(self.modes)))
        self.ratios = (np.zeros_like(self.modes) if self.locked else
                       self.modes / np.maximum(self.capacity[:, None], 1.e-10))
        self.bound = np.max(np.abs(self.ratios), axis=0)

    def load_ratios(self, wrench, friction):
        if self.rest_normal is None:
            return self.ratios @ wrench
        normal_load = max(0., wrench[:3] @ self.rest_normal)
        capacity = self.capacity + friction * normal_load * self.rest_slip
        return (self.modes @ wrench) / np.maximum(capacity, 1.e-9)

    def tie_failure_mode(self, mode):
        if not self.tie_pulls:
            return None
        stretch = sum(load[mode] for load in self.tie_pulls.values())
        slip = sum(load[mode] for load in self.tie_slips.values())
        return "cable_tie_break" if stretch > slip else "cable_tie_slip"

    def add_stop(self, support, points, normals, areas, factor):
        motion = self.modes[:, None, :3] + np.cross(self.modes[:, None, 3:], points)
        approach = np.maximum(0., np.einsum("mij,ij->mi", motion, normals))
        self.supports[support] = self.supports.get(support, 0.) + self.bearing * factor * (approach @ areas)
        self.refresh()

