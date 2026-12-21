"""Planar structural joints in a shared link frame."""

from dataclasses import dataclass

import numpy as np

from .inspection import report


MIN_SPAN = .0008
MIN_AREA = 1e-6
PLATE_ASPECT = 4.
EPSILON = 1e-9
PRINTED = {"polymer", "nylon", "pla", "petg", "pa6_cf"}


@dataclass(frozen=True)
class Face:
    points: np.ndarray
    normal: np.ndarray
    offset: float


class ConvexHull:
    def __init__(self, vertices, triangles):
        self.vertices = vertices
        self.low = self.vertices.min(axis=0)
        self.high = self.vertices.max(axis=0)
        center = self.vertices.mean(axis=0)
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        normals[np.einsum("ij,ij->i", triangles[:, 0] - center, normals) < 0.] *= -1.
        self.normals = normals
        self.offsets = np.einsum("ij,ij->i", triangles[:, 0], normals)


class Solid(ConvexHull):
    def __init__(self, part):
        self.part = part
        vertices = np.asarray(part.vertices())
        if part.shape == "box":
            polygons = list(vertices[[[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1],
                                      [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]])
            cap_count = 0
        else:
            first, second = vertices[::2], vertices[1::2]
            rim = np.stack((first, np.roll(first, -1, axis=0), np.roll(second, -1, axis=0), second), axis=1)
            polygons = [first, second, *rim]
            cap_count = 2

        triples = np.stack([polygon[:3] for polygon in polygons])
        super().__init__(vertices, triples)
        # A round side can bear against a shaped cradle or overlap another solid,
        # but the facets of its inscribed approximation are not landing faces.
        count = 2 if part.shape == "cylinder" else len(polygons)
        self.faces = [Face(points, normal, float(offset)) for points, normal, offset in
                      zip(polygons[:count], self.normals[:count], self.offsets[:count])]
        rectangle_edges = np.diff(triples[cap_count:count], axis=1)
        caps = [minimum_width(face.points, face.normal) for face in self.faces[:cap_count]]
        widths = np.concatenate((caps, np.min(np.linalg.norm(rectangle_edges, axis=2), axis=1)))
        projections = np.einsum("ik,jk->ij", self.vertices, self.normals[:count])
        self.major_faces = [face for face, width, thickness in zip(self.faces, widths, np.ptp(projections, axis=0))
                            if width >= PLATE_ASPECT * thickness - EPSILON]
        if part.plate:
            # A narrow section can be part of a much wider sheet. The stock
            # faces are its two horizontal caps, including near cutouts.
            self.major_faces = self.faces[:2]
        self.face_low = np.stack([face.points.min(axis=0) for face in self.faces])
        self.face_high = np.stack([face.points.max(axis=0) for face in self.faces])

    def nearby_faces(self, other, gap):
        overlaps = np.all((self.face_low <= other.high + gap + EPSILON)
                          & (self.face_high >= other.low - gap - EPSILON), axis=1)
        return (self.faces[i] for i in np.flatnonzero(overlaps))


def minimum_width(points, normal):
    edges = np.roll(points, -1, axis=0) - points
    across = np.cross(edges, normal)
    lengths = np.linalg.norm(across, axis=1)
    nonzero = lengths > EPSILON
    if not np.any(nonzero):
        return 0.
    axes = across[nonzero] / lengths[nonzero, None]
    return float(np.min(np.ptp(np.einsum("ik,jk->ij", points, axes), axis=0)))


def face_area(points, normal):
    centered = points - points[0]
    return abs(float(np.sum(np.cross(centered, np.roll(centered, -1, axis=0)), axis=0) @ normal)) / 2


def contact_patch(face, other, gap, *, bearing=False):
    span = other.vertices @ face.normal - face.offset
    separation = float(span.min())
    if separation > gap + EPSILON or span.max() < (EPSILON if bearing else -EPSILON):
        return None
    points = face.points
    if separation > EPSILON:
        # Apply the fit tolerance only between opposing planes. Expanding an
        # angled solid would turn a corner or edge into an artificial contact.
        if not np.any(other.normals @ face.normal < -1. + 1e-8):
            return None
        points = points + separation * face.normal

    distances = points @ other.normals.T - other.offsets
    if np.any(np.all(distances > EPSILON, axis=0)):
        return None
    for index in np.flatnonzero(np.any(distances > EPSILON, axis=0)):
        signed = points @ other.normals[index] - other.offsets[index] - EPSILON
        clipped = []
        for i, (current, distance) in enumerate(zip(points, signed)):
            previous = signed[i - 1]
            if (previous > 0.) != (distance > 0.):
                clipped.append(points[i - 1] + previous / (previous - distance) * (current - points[i - 1]))
            if distance <= 0.:
                clipped.append(current)
        if len(clipped) < 3:
            return None
        points = np.asarray(clipped)
    if face_area(points, face.normal) + EPSILON**2 < MIN_AREA:
        return None
    if minimum_width(points, face.normal) + EPSILON < MIN_SPAN:
        return None
    return points


def has_bearing_face(solid, other, gap):
    return any(contact_patch(face, other, gap, bearing=True) is not None for face in solid.major_faces)


def has_planar_joint(first, second, gap):
    return any(contact_patch(face, other, gap) is not None
               for solid, other in ((first, second), (second, first))
               for face in solid.nearby_faces(other, gap))


def supported_printed_end(solid, other, gap):
    """A molded upright's foot can seat against an opposing horizontal face."""
    return (solid.part.material in PRINTED
            and all(abs(face.normal[2]) < EPSILON for face in solid.major_faces)
            and any(abs(face.normal[2]) > 1. - EPSILON
                    and np.any(other.normals @ face.normal < -1. + 1e-8)
                    and contact_patch(face, other, gap, bearing=True) is not None
                    for face in solid.faces))


def joined(first, second, gap):
    material = first.part.material
    if (not (first.part.plate or second.part.plate) and material == second.part.material
            and material in PRINTED and has_planar_joint(first, second, 0.)):
        return True

    first_bears = has_bearing_face(first, second, gap)
    second_bears = has_bearing_face(second, first, gap)
    if first.major_faces and not first_bears and not supported_printed_end(first, second, gap):
        return False
    if second.major_faces and not second_bears and not supported_printed_end(second, first, gap):
        return False
    return first_bears or second_bears or has_planar_joint(first, second, gap)


def seats_on_housing(solid, hull, gap):
    if np.any(solid.low > hull.high + gap + EPSILON) or np.any(solid.high < hull.low - gap - EPSILON):
        return False
    for face in solid.major_faces or solid.faces:
        separation = (hull.vertices @ face.normal).min() - face.offset
        if (abs(separation) <= gap + EPSILON and np.any(hull.normals @ face.normal < -1. + 1e-8)
                and contact_patch(face, hull, gap, bearing=True) is not None):
            return True
    return False


def contact_graph(parts, gap, housings=(), seams=()):
    """Return accepted structural connections between parts."""
    solids = {index: Solid(part) for index, part in parts.items()}
    indices = np.array(list(solids), dtype=int)
    graph = {index: set() for index in solids}
    if not solids:
        return graph
    low = np.stack([solids[i].low for i in indices])
    high = np.stack([solids[i].high for i in indices])
    for row, index in enumerate(indices):
        first = solids[index]
        possible = np.all((low[row+1:] <= first.high + gap + EPSILON)
                          & (high[row+1:] >= first.low - gap - EPSILON), axis=1)
        for neighbor in indices[row+1:][possible]:
            second = solids[neighbor]
            if first.part.plate and first.part.plate == second.part.plate:
                continue
            if joined(first, second, gap):
                graph[index].add(neighbor)
                graph[neighbor].add(index)
    for first, second in seams:
        if first in graph and second in graph:
            graph[first].add(second)
            graph[second].add(first)
    for housing in housings:
        mounted = [index for index, solid in solids.items()
                   if any(seats_on_housing(solid, hull, gap) for hull in housing)]
        if mounted:
            root, *others = mounted
            graph[root].update(others)
            for index in others:
                graph[index].add(root)
    return graph


def reachable(graph, roots):
    connected = set(roots)
    frontier = list(roots)
    while frontier:
        current = frontier.pop()
        for index in graph[current] - connected:
            connected.add(index)
            frontier.append(index)
    return connected


def section_axes(points):
    edges = np.roll(points, -1, axis=0) - points
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    return normals / np.linalg.norm(normals, axis=1)[:, None]


def section_contact(first, second, axes):
    """Distinguish overlap, a shared edge segment, and mere point contact."""
    a, b = first @ axes.T, second @ axes.T
    mins_a, maxs_a = a.min(axis=0), a.max(axis=0)
    mins_b, maxs_b = b.min(axis=0), b.max(axis=0)
    gaps = np.maximum(mins_b - maxs_a, mins_a - maxs_b)
    index = int(gaps.argmax())
    if gaps[index] > EPSILON:
        return None
    if gaps[index] < -EPSILON:
        return "overlap"
    if mins_b[index] - maxs_a[index] >= mins_a[index] - maxs_b[index]:
        face_a, face_b = maxs_a[index], mins_b[index]
    else:
        face_a, face_b = mins_a[index], maxs_b[index]
    x, y = axes[index]
    across = np.array([-y, x])
    side_a = first[np.abs(a[:, index] - face_a) <= EPSILON] @ across
    side_b = second[np.abs(b[:, index] - face_b) <= EPSILON] @ across
    if min(side_a.max(), side_b.max()) - max(side_a.min(), side_b.min()) > EPSILON:
        return "seam"
    return None


def check_plate_seams(parts, issues):
    """Check that a plate ID describes connected, nonoverlapping sections of one sheet."""
    plates = {}
    for index, part in enumerate(parts):
        if part.plate:
            plates.setdefault(part.plate, []).append(index)
    seams = []
    for name, indices in plates.items():
        first = parts[indices[0]]
        sections = []
        for index in indices:
            part = parts[index]
            if (part.frame != first.frame or part.material != first.material
                    or abs(part.pos[2] - first.pos[2]) > EPSILON or abs(part.size[0] - first.size[0]) > EPSILON):
                report(issues, f"plate {name}: design.parts[{index}] must share frame, material, plane and thickness")
                continue
            points = np.asarray(part.vertices()[::2])[:, :2]
            sections.append((index, points, section_axes(points), points.min(axis=0), points.max(axis=0)))
        if len(sections) != len(indices):
            continue
        sections.sort(key=lambda item: item[3][0])
        graph = {index: set() for index in indices}
        for row, (i, a, axes_a, low_a, high_a) in enumerate(sections):
            for j, b, axes_b, low_b, high_b in sections[row+1:]:
                if low_b[0] > high_a[0] + EPSILON:
                    break
                if low_b[1] > high_a[1] + EPSILON or high_b[1] < low_a[1] - EPSILON:
                    continue
                kind = section_contact(a, b, np.concatenate((axes_a, axes_b)))
                if kind == "overlap":
                    report(issues, f"plate {name}: design.parts[{i}] and design.parts[{j}] overlap")
                elif kind == "seam":
                    graph[i].add(j)
                    graph[j].add(i)
                    seams.append((i, j))
        disconnected = set(indices) - reachable(graph, indices[:1])
        if disconnected:
            index = min(disconnected)
            report(issues, f"plate {name}: design.parts[{index}] needs a continuous shared edge with the plate")
    return tuple(seams)
