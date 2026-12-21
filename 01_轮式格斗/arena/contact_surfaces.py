"""Keep contact constraints on the exterior surfaces of the vehicles."""

from itertools import combinations
import math

import numpy as np

from .structural_joints import Solid
from .referee_native import native_backend


POINT_TOLERANCE_SQUARED = .0006**2
NORMAL_ALIGNMENT = math.cos(math.radians(5))
SURFACE_JOIN_TOLERANCE = .00005
COPLANAR_ALIGNMENT = math.cos(math.radians(.25))
ENTRY_ALIGNMENT = math.cos(math.radians(60))
# A face change at shallow overlap can be a real transition around an edge.
ENTRY_OVERLAP = .0005


def cross_2d(a, b):
    return a[0] * b[1] - a[1] * b[0]


def geom_ray(engine, model, data, geom, point, direction):
    shape = model.geom_type[geom]
    if shape == engine.mjtGeom.mjGEOM_MESH:
        return engine.mj_rayMesh(model, data, geom, point, direction)
    return engine.mju_rayGeom(data.geom_xpos[geom], data.geom_xmat[geom],
                              model.geom_size[geom], point, direction, shape)


class ContactPatch:
    """A planar support polygon reported for one pair of solids."""

    def __init__(self, origin, axes, normal, separation, points):
        self.origin = origin
        self.axes = axes
        self.normal = normal
        self.separation = separation
        self.points = points

    @classmethod
    def from_contacts(cls, positions, frames, distances, entries):
        indices = [i for i, _ in entries]
        first, sign = entries[0]
        origin = positions[first]
        local = positions[indices] - origin
        normal = frames[first, :3] * sign
        if (np.any(frames[indices, :3] @ frames[first, :3] < COPLANAR_ALIGNMENT)
                or np.any(np.abs(local @ normal) > SURFACE_JOIN_TOLERANCE)
                or np.ptp(distances[indices]) > SURFACE_JOIN_TOLERANCE):
            return None
        axes = frames[first, 3:].reshape(2, 3)
        return cls(origin, axes, normal, distances[first], local @ axes.T)

    def covers(self, position, normal, separation):
        local = position - self.origin
        if (normal @ self.normal < COPLANAR_ALIGNMENT
                or abs(local @ self.normal) > SURFACE_JOIN_TOLERANCE
                or abs(separation - self.separation) > SURFACE_JOIN_TOLERANCE):
            return False
        point = self.axes @ local
        delta = self.points - point
        # A matching vertex is compared by depth in the point filter. Only
        # remove extra samples within a face or along an already supported edge.
        if np.any(np.einsum("ij,ij->i", delta, delta) <= POINT_TOLERANCE_SQUARED):
            return False
        for a, b, c in combinations(self.points, 3):
            ab, ac = b - a, c - a
            area = cross_2d(ab, ac)
            if abs(area) <= SURFACE_JOIN_TOLERANCE**2:
                continue
            u, v = cross_2d(point - a, ac) / area, cross_2d(ab, point - a) / area
            if min(u, v, 1 - u - v) >= -1.e-6:
                return True
        return False


class ContactSurfaces:
    def __init__(self, engine, model, rigid_parts=(), opponents=()):
        self.engine = engine
        self.model = model
        self.links = model.body_weldid[model.geom_bodyid].tolist()
        self.overlaps = {}
        self.opponents = frozenset(opponents)
        self.native = native_backend()
        if self.native is not None:
            self.native_links = np.asarray(self.links, dtype=np.int32)
            self.vehicle_links = np.isin(model.body_rootid, tuple(self.opponents)).astype(np.uint8)
            self.surface_scratch = np.empty(64, dtype=np.int32)
        self.entry_faces = {}
        self.rigid_shapes = {engine.mjtGeom.mjGEOM_BOX, engine.mjtGeom.mjGEOM_MESH}
        self.internal_faces = {}
        for link in rigid_parts:
            solids = [(gid, Solid(part), np.asarray(offset)) for gid, part, offset in link]
            low = np.array([solid.low for _, solid, _ in solids])
            high = np.array([solid.high for _, solid, _ in solids])
            for gid, solid, offset in solids:
                near = np.all((low <= solid.high + SURFACE_JOIN_TOLERANCE)
                              & (high >= solid.low - SURFACE_JOIN_TOLERANCE), axis=1)
                neighbors = tuple(other for use, (index, other, _) in zip(near, solids) if use and gid != index)
                if neighbors:
                    self.internal_faces[gid] = solid, offset, neighbors

    def reset(self):
        self.entry_faces.clear()

    def internal(self, data, geom, surface_point, normal):
        """Test whether the contact leaves one piece directly into the next."""
        if geom not in self.internal_faces:
            return False
        solid, offset, neighbors = self.internal_faces[geom]
        link = self.model.geom_bodyid[geom]
        axes = data.xmat[link].reshape(3, 3)
        point = (surface_point - data.xpos[link]) @ axes + offset
        if np.any(solid.normals @ point > solid.offsets + 2*SURFACE_JOIN_TOLERANCE):
            return False
        inside = point + .00030 * (normal @ axes)
        for neighbor in neighbors:
            if (np.all(point >= neighbor.low-SURFACE_JOIN_TOLERANCE)
                    and np.all(point <= neighbor.high+SURFACE_JOIN_TOLERANCE)
                    and np.all(neighbor.normals @ point <= neighbor.offsets + SURFACE_JOIN_TOLERANCE)
                    and np.all(neighbor.normals @ inside < neighbor.offsets - 1.e-5)):
                return True
        return False

    def same_surface(self, data, first, second):
        if first == second:
            return True
        key = (min(first, second), max(first, second))
        if key not in self.overlaps:
            # Callers compare geoms on the same rigid link, so their relative
            # shapes and positions stay fixed even as the cars move.
            separation = self.engine.mj_geomDistance(
                self.model, data, first, second, 2 * SURFACE_JOIN_TOLERANCE, None,
            )
            model = self.model
            self.overlaps[key] = separation <= SURFACE_JOIN_TOLERANCE or (
                model.geom_bodyid[first] == model.geom_bodyid[second]
                and model.geom_type[first] == model.geom_type[second]
                and model.geom_dataid[first] == model.geom_dataid[second]
                and np.array_equal(model.geom_pos[first], model.geom_pos[second])
                and np.array_equal(model.geom_quat[first], model.geom_quat[second])
                and np.array_equal(model.geom_size[first], model.geom_size[second])
            )
        return self.overlaps[key]

    def entry_witness(self, data, first, second, point, normal):
        """Intersect both solids on the same line through the original face."""
        extents = []
        for geom, side in ((first, 1), (second, -1)):
            radius = self.model.geom_rbound[geom] + SURFACE_JOIN_TOLERANCE
            center = float((data.geom_xpos[geom] - point) @ normal)
            near = center + side * radius
            far = center - side * radius
            near_hit = geom_ray(self.engine, self.model, data, geom, point + near * normal, -side * normal)
            if near_hit < 0.:
                return None
            far_hit = geom_ray(self.engine, self.model, data, geom, point + far * normal, side * normal)
            if far_hit < 0.:
                return None
            extents.append((near - side * near_hit, far + side * far_hit))
        (first_face, first_back), (second_face, second_back) = extents
        separation = second_face - first_face
        if (separation >= -ENTRY_OVERLAP or second_back <= first_back
                or self.internal(data, first, point + first_face * normal, normal)
                or self.internal(data, second, point + second_face * normal, -normal)):
            return None
        return point + ((first_face + second_face) / 2) * normal, separation

    def keep_entry_face(self, data, pair, samples, previous):
        """Resolve entry-side overlap if a nearest-exit normal changes faces."""
        first, second = pair
        if any(self.model.geom_type[geom] not in self.rigid_shapes for geom in pair):
            return False
        first_axes = data.geom_xmat[first].reshape(3, 3)
        second_axes = data.geom_xmat[second].reshape(3, 3)
        contacts = data.contact
        primary = min(samples, key=lambda item: contacts.dist[item[0]])
        changed = False
        if previous is not None:
            (first_normal, first_point), (second_normal, second_point) = previous
            first_normal = first_axes @ first_normal
            second_normal = second_axes @ second_normal
            direction = first_normal + second_normal
            if first_normal @ second_normal > ENTRY_ALIGNMENT:
                direction /= np.linalg.norm(direction)
                former_first = data.geom_xpos[first] + first_axes @ first_point
                former_second = data.geom_xpos[second] + second_axes @ second_point
                for sample, orientation in samples:
                    frame = contacts.frame[sample].reshape(3, 3)
                    normal = frame[0] * orientation
                    if normal @ direction >= ENTRY_ALIGNMENT or contacts.dist[sample] >= -ENTRY_OVERLAP:
                        continue
                    point = contacts.pos[sample]
                    distance = float(contacts.dist[sample])
                    offset = distance * normal / 2
                    for witness in (point, point - offset, point + offset, former_first, former_second):
                        hit = self.entry_witness(data, first, second, witness, direction)
                        if hit is None:
                            continue
                        contacts.pos[sample], contacts.dist[sample] = hit
                        adjusted = direction * orientation
                        tangent = frame[1] - adjusted * (frame[1] @ adjusted)
                        if np.linalg.norm(tangent) < ENTRY_ALIGNMENT:
                            tangent = frame[2] - adjusted * (frame[2] @ adjusted)
                        tangent /= np.linalg.norm(tangent)
                        frame[:] = adjusted, tangent, np.cross(adjusted, tangent)
                        primary = sample, orientation
                        changed = True
                        break
        index, sign = primary
        normal = contacts.frame[index, :3] * sign
        point = contacts.pos[index]
        offset = contacts.dist[index] * normal / 2
        self.entry_faces[pair] = (
            (normal @ first_axes, (point - offset - data.geom_xpos[first]) @ first_axes),
            (normal @ second_axes, (point + offset - data.geom_xpos[second]) @ second_axes),
        )
        return changed

    def suppress(self, data):
        selected = None
        if self.native is not None:
            if data.ncon > len(self.surface_scratch):
                self.surface_scratch = np.empty(2 * data.ncon, dtype=np.int32)
            selected = self.native.relevant_surfaces(data, self.native_links, self.vehicle_links, self.surface_scratch)
            if selected is not None and not len(selected):
                self.entry_faces = {}
                return False
        contacts = data.contact
        excluded, addresses = contacts.exclude, contacts.efc_address
        groups = {}
        changed = False
        entries = (enumerate(contacts.geom.tolist()) if selected is None
                   else zip(selected.tolist(), contacts.geom[selected].tolist()))
        for index, (first, second) in entries:
            if excluded[index] or first < 0 or second < 0:
                continue
            a, b = self.links[first], self.links[second]
            if a != b and self.model.body_rootid[a] in self.opponents and self.model.body_rootid[b] in self.opponents:
                normal = contacts.frame[index, :3]
                point = contacts.pos[index]
                delta = contacts.dist[index] * normal / 2
                if self.internal(data, first, point-delta, normal) or self.internal(data, second, point+delta, -normal):
                    excluded[index] = 1
                    addresses[index] = -1
                    changed = True
                    continue
            if a <= b:
                groups.setdefault((a, b), {}).setdefault((first, second), []).append((index, 1))
            else:
                groups.setdefault((b, a), {}).setdefault((second, first), []).append((index, -1))

        previous, self.entry_faces = self.entry_faces, {}
        positions, frames, distances = contacts.pos, contacts.frame, contacts.dist
        for (first_link, second_link), pairs in groups.items():
            if (first_link != second_link and self.model.body_rootid[first_link] in self.opponents
                    and self.model.body_rootid[second_link] in self.opponents):
                for pair, samples in pairs.items():
                    changed |= self.keep_entry_face(data, pair, samples, previous.get(pair))
            if len(pairs) < 2:
                continue
            candidates = [(index, sign, pair) for pair, entries in pairs.items() for index, sign in entries]
            candidates.sort(key=lambda entry: (distances[entry[0]], entry[0]))
            patches = {}
            for pair, entries in pairs.items():
                if len(entries) < 3:
                    continue
                peers = [other for other in pairs if pair != other
                         and (pair[0] == other[0] or pair[1] == other[1])
                         and all(self.same_surface(data, a, b) for a, b in zip(pair, other))]
                if peers and (patch := ContactPatch.from_contacts(positions, frames, distances, entries)) is not None:
                    for other in peers:
                        patches.setdefault(other, []).append(patch)
            retained = []
            for index, sign, pair in candidates:
                normal = frames[index, :3] * sign
                if any(patch.covers(positions[index], normal, distances[index]) for patch in patches.get(pair, ())):
                    excluded[index] = 1
                    addresses[index] = -1
                    changed = True
                    continue
                for other, other_normal, other_pair in retained:
                    # Preserve distinct contact normals and the remaining
                    # points of a single geom pair's manifold.
                    if pair == other_pair or normal @ other_normal < NORMAL_ALIGNMENT:
                        continue
                    delta = positions[index] - positions[other]
                    if delta @ delta > POINT_TOLERANCE_SQUARED:
                        continue
                    if all(self.same_surface(data, a, b) for a, b in zip(pair, other_pair)):
                        excluded[index] = 1  # Gap contact, without a solver constraint.
                        addresses[index] = -1
                        changed = True
                        break
                else:
                    retained.append((index, normal, pair))
        return changed
