"""Swept limits for hard contacts between the two vehicles."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .contact_surfaces import geom_ray
from .referee_native import native_backend


RIGID_CONTACT_TIME = .006
SWEEP_TOLERANCE = .00002
MAX_COMPRESSION = .0005
MAX_CORRECTIONS = 4


def rebuild_constraints(mj, model, data):
    mj.mj_makeConstraint(model, data)
    mj.mj_island(model, data)
    mj.mj_projectConstraint(model, data)
    mj.mj_referenceConstraint(model, data)


@dataclass(frozen=True)
class SurfaceLimit:
    pair: tuple
    point: np.ndarray
    normal: np.ndarray
    gap: float
    allowed: float
    safe_fraction: float
    time_tolerance: float


class ContactGuard:
    def __init__(self, mj, model, roots, compliant=()):
        self.mj = mj
        self.model = model
        self.native = native_backend()
        self.roots = tuple(roots)
        root_joints = [model.body_jntadr[root] for root in self.roots]
        self.root_translations = np.array([model.jnt_qposadr[j] + np.arange(3) for j in root_joints])
        self.root_velocities = np.array([model.jnt_dofadr[j] + np.arange(6) for j in root_joints])
        shapes = mj.mjtGeom
        convex = np.isin(model.geom_type, [shapes.mjGEOM_BOX, shapes.mjGEOM_MESH, shapes.mjGEOM_CYLINDER,
                                           shapes.mjGEOM_SPHERE, shapes.mjGEOM_CAPSULE, shapes.mjGEOM_ELLIPSOID])
        convex[list(compliant)] = False
        root_ids = model.body_rootid[model.geom_bodyid]
        self.side = np.zeros(model.ngeom, dtype=np.int8)
        self.groups = []
        self.rotation_levers = np.zeros(model.ngeom)
        self.hinges = {}
        self.radii = []
        for side, root in zip((1, -1), self.roots):
            geoms = np.flatnonzero(convex & (root_ids == root) & (model.geom_contype != 0))
            self.side[geoms] = side
            self.groups.append(geoms)
            for geom in geoms:
                radius = np.linalg.norm(model.geom_pos[geom]) + model.geom_rbound[geom]
                body = model.geom_bodyid[geom]
                while body != root:
                    first = model.body_jntadr[body]
                    for joint in range(first, first + model.body_jntnum[body]):
                        # Rigid entrant geometry uses a free chassis and a hinged shovel.
                        if model.jnt_type[joint] == mj.mjtJoint.mjJNT_HINGE:
                            arm = radius + np.linalg.norm(model.jnt_pos[joint])
                            self.hinges.setdefault(model.jnt_dofadr[joint], []).append((geom, arm))
                    radius += np.linalg.norm(model.body_pos[body])
                    body = model.body_parentid[body]
                self.rotation_levers[geom] = radius
            self.radii.append(self.rotation_levers[geoms].max(initial=0.))
        self.hinges = {dof: (np.array([g for g, _ in entries]), np.array([arm for _, arm in entries]))
                       for dof, entries in self.hinges.items()}
        self.swept_joints = root_joints + [joint for joint in range(model.njnt)
                                          if model.jnt_dofadr[joint] in self.hinges]
        # Swept solid membership excludes routing capsules. These local boxes
        # never move relative to their link, including a separately hinged blade.
        self.local_boxes = [model.geom_aabb[geoms].copy() for geoms in self.groups]
        self.link_boxes = [self.vehicle_link_boxes(geoms, local)
                           for geoms, local in zip(self.groups, self.local_boxes)]
        self.vertices = {}
        for geom in np.flatnonzero((self.side != 0) & (model.geom_type == shapes.mjGEOM_MESH)):
            mesh = model.geom_dataid[geom]
            first = model.mesh_vertadr[mesh]
            self.vertices[geom] = model.mesh_vert[first:first + model.mesh_vertnum[mesh]].astype(float)
        self.shadow = None
        self.end = None
        self.backoffs = 0
        self.guarded_steps = 0
        self.max_overlap = 0.
        self.peak_force = 0.
        self.over_one_kn = 0
        self.current_streak = 0
        self.longest_streak = 0

    def tune(self, data):
        if self.native is not None:
            overlap, changed = self.native.tune_contacts(data, self.side, RIGID_CONTACT_TIME)
            self.max_overlap = max(self.max_overlap, overlap)
            return changed
        contacts = data.contact
        if not len(contacts):
            return False
        geoms = contacts.geom
        opposing = (self.side[geoms[:, 0]] * self.side[geoms[:, 1]] == -1) & (contacts.exclude == 0)
        self.max_overlap = max(self.max_overlap, float(-contacts.dist[opposing].min(initial=0.)))
        mask = opposing & (contacts.solref[:, 0] > RIGID_CONTACT_TIME)
        contacts.solref[mask, 0] = RIGID_CONTACT_TIME
        return bool(mask.any())

    def record_force(self, force):
        self.peak_force = max(self.peak_force, force)
        if force > 1000.:
            self.over_one_kn += 1
            self.current_streak += 1
            self.longest_streak = max(self.longest_streak, self.current_streak)
        else:
            self.current_streak = 0

    def diagnostics(self):
        return {
            "max_rigid_overlap_mm": round(self.max_overlap * 1000, 3),
            "peak_vehicle_contact_n": round(self.peak_force, 2),
            "over_1kn_ms": self.over_one_kn,
            "longest_over_1kn_ms": self.longest_streak,
            "guarded_steps": self.guarded_steps,
            "limited_motion_steps": self.backoffs,
        }

    def possible(self, start, step):
        first, second = start[self.root_translations]
        relative = second - first
        change = step[self.root_velocities[1, :3]] - step[self.root_velocities[0, :3]]
        length = change @ change
        fraction = np.clip(-(relative @ change) / length, 0., 1.) if length else 0.
        nearest = relative + fraction * change
        return nearest @ nearest <= (sum(self.radii) + SWEEP_TOLERANCE)**2

    def vehicle_link_boxes(self, geoms, local):
        model = self.model
        links = model.geom_bodyid[geoms]
        bodies = np.unique(links)
        axes = np.empty((len(geoms), 9))
        for geom, matrix in zip(geoms, axes):
            self.mj.mju_quat2Mat(matrix, model.geom_quat[geom])
        axes = axes.reshape(-1, 3, 3)
        centers = model.geom_pos[geoms] + np.einsum("nij,nj->ni", axes, local[:, :3])
        half = np.einsum("nij,nj->ni", np.abs(axes), local[:, 3:])
        low = np.array([(centers-half)[links == body].min(axis=0) for body in bodies])
        high = np.array([(centers+half)[links == body].max(axis=0) for body in bodies])
        return bodies, (low+high) * .5, (high-low) * .5

    def separated_vehicles(self, before, end, curvature):
        swept = []
        for geoms, (bodies, center, half) in zip(self.groups, self.link_boxes):
            if not len(bodies):
                return True
            # A link box contains every local geometry box. Projecting at both
            # endpoints and expanding by the largest existing curvature bound
            # encloses all the boxes the per-geom candidate test would see.
            padding = curvature[geoms].max(initial=0.) + SWEEP_TOLERANCE + 1e-9
            lows, highs = [], []
            for data in (before, end):
                axes = data.xmat[bodies].reshape(-1, 3, 3)
                origins = data.xpos[bodies] + np.einsum("nij,nj->ni", axes, center)
                extents = np.einsum("nij,nj->ni", np.abs(axes), half)
                lows.append((origins-extents).min(axis=0))
                highs.append((origins+extents).max(axis=0))
            swept.append((np.minimum(*lows) - padding, np.maximum(*highs) + padding))
        (alo, ahi), (blo, bhi) = swept
        return np.any((ahi < blo) | (bhi < alo))

    def bounds(self, data, geoms, aabb):
        matrices = data.geom_xmat[geoms].reshape(-1, 3, 3)
        centers = data.geom_xpos[geoms] + np.einsum("ijk,ik->ij", matrices, aabb[:, :3])
        half_sizes = np.einsum("ijk,ik->ij", np.abs(matrices), aabb[:, 3:])
        return centers - half_sizes, centers + half_sizes

    def candidates(self, before, end, curvature):
        if self.separated_vehicles(before, end, curvature):
            return None
        model = self.model
        bounds = []
        swept = []
        for group, local in zip(self.groups, self.local_boxes):
            enabled = model.geom_contype[group] != 0
            geoms, aabb = (group, local) if enabled.all() else (group[enabled], local[enabled])
            if not len(geoms):
                return None
            low, high = self.bounds(before, geoms, aabb)
            next_low, next_high = self.bounds(end, geoms, aabb)
            padding = curvature[geoms, None] + SWEEP_TOLERANCE
            bounds.append((geoms, low, high, next_low, next_high))
            swept.append((np.minimum(low, next_low) - padding, np.maximum(high, next_high) + padding))
        if self.native is not None:
            selected = self.native.swept_pairs(model, bounds, swept, curvature, SWEEP_TOLERANCE)
            if selected is not None:
                return selected
        (alo, ahi), (blo, bhi) = swept
        near_a = np.flatnonzero(np.all((alo <= bhi.max(axis=0)) & (ahi >= blo.min(axis=0)), axis=1))
        near_b = np.flatnonzero(np.all((blo <= ahi.max(axis=0)) & (bhi >= alo.min(axis=0)), axis=1))
        alo, ahi = alo[near_a], ahi[near_a]
        blo, bhi = blo[near_b], bhi[near_b]
        touching = (alo[:, None, 0] <= bhi[:, 0]) & (ahi[:, None, 0] >= blo[:, 0])
        for axis in (1, 2):
            touching &= (alo[:, None, axis] <= bhi[:, axis]) & (ahi[:, None, axis] >= blo[:, axis])
        i, j = np.nonzero(touching)
        if not len(i):
            return None
        i, j = near_a[i], near_b[j]
        (a, alo, ahi, anlo, anhi), (b, blo, bhi, bnlo, bnhi) = bounds
        # The union of each part's boxes can overlap even when the parts
        # stay apart at equal times. A shared separating axis at both
        # endpoints certifies the motion after allowing for angular curvature.
        padding = (curvature[a[i]] + curvature[b[j]])[:, None] + SWEEP_TOLERANCE
        separated = np.any((np.minimum(blo[j] - ahi[i], bnlo[j] - anhi[i]) > padding) |
                           (np.minimum(alo[i] - bhi[j], anlo[i] - bnhi[j]) > padding), axis=1)
        i, j = i[~separated], j[~separated]
        a, b = a[i], b[j]
        enabled = ((model.geom_contype[a] & model.geom_conaffinity[b]) |
                   (model.geom_contype[b] & model.geom_conaffinity[a])) != 0
        return a[enabled], b[enabled]

    def separated_at_start(self, data, first, second, travel):
        # Every point is inside the geom-local bounding box. If one of the
        # first box's axes separates the two boxes by more than their entire
        # relative travel, the exact shape distance cannot reach contact.
        aabb = self.model.geom_aabb
        axes = data.geom_xmat[first].reshape(-1, 3, 3).transpose(0, 2, 1)
        other = axes @ data.geom_xmat[second].reshape(-1, 3, 3)
        origins = data.geom_xpos[second] - data.geom_xpos[first]
        centers = ((axes @ origins[:, :, None])[:, :, 0] +
                   (other @ aabb[second, :3, None])[:, :, 0] - aabb[first, :3])
        extent = (np.abs(other) @ aabb[second, 3:, None])[:, :, 0] + aabb[first, 3:]
        return np.any(np.abs(centers) - extent > travel[:, None] + SWEEP_TOLERANCE, axis=1)

    def support(self, data, geom, normal):
        axis = normal @ data.geom_xmat[geom].reshape(3, 3)
        if geom in self.vertices:
            return (self.vertices[geom] @ axis).max()
        size = self.model.geom_size[geom]
        kind, shapes = self.model.geom_type[geom], self.mj.mjtGeom
        if kind == shapes.mjGEOM_BOX:
            return np.abs(axis) @ size
        if kind == shapes.mjGEOM_CYLINDER:
            return abs(axis[2]) * size[1] + np.linalg.norm(axis[:2]) * size[0]
        if kind == shapes.mjGEOM_CAPSULE:
            return abs(axis[2]) * size[1] + size[0]
        if kind == shapes.mjGEOM_ELLIPSOID:
            return np.linalg.norm(axis * size)
        return size[0]

    def plane_gap(self, data, pair, normal):
        first, second = pair
        return ((data.geom_xpos[second] - data.geom_xpos[first]) @ normal
                - self.support(data, first, normal) - self.support(data, second, -normal))

    def certified_gap(self, data, pair, witness):
        # A zero from the convex distance query can be degenerate even when
        # the shapes are disjoint. A supporting plane gives a lower bound
        # with the correct sign, without inventing penetration.
        first, second = pair
        center_first, center_second = data.geom_xpos[list(pair)]
        delta = center_second - center_first
        best, direction = 0., None
        for geom in pair:
            for axis in data.geom_xmat[geom].reshape(3, 3).T:
                normal = axis if delta @ axis >= 0. else -axis
                gap = self.plane_gap(data, pair, normal)
                if gap > best:
                    best, direction = gap, normal
        if witness is not None and direction is not None:
            midpoint = .5 * (center_first + center_second)
            offset = self.support(data, first, direction) - .5 * (delta @ direction)
            witness[:3] = midpoint + offset * direction
            witness[3:] = witness[:3] + best * direction
        return best

    def first_below(self, sample, start, end, travel, threshold):
        """Bound the minimum gap over intervals, even when both endpoints are clear."""
        pending = [(0., start, 1., end)]
        while pending:
            lo, before, hi, after = pending.pop()
            if (.5 * (before + after - travel * (hi - lo))) > threshold:
                continue
            if before <= threshold:
                return lo
            if travel * (hi - lo) <= SWEEP_TOLERANCE:
                if after <= threshold:
                    return lo
                continue
            middle = (lo + hi) * .5
            gap = sample(middle)
            pending.append((middle, gap, hi, after))
            pending.append((lo, before, middle, gap))
        return None

    def chords(self, data, pair, point, normal):
        result = []
        for geom in pair:
            radius = self.model.geom_rbound[geom] + SWEEP_TOLERANCE
            offset = (data.geom_xpos[geom] - point) @ normal
            low, high = offset - radius, offset + radius
            enter = geom_ray(self.mj, self.model, data, geom, point + low * normal, normal)
            leave = geom_ray(self.mj, self.model, data, geom, point + high * normal, -normal)
            if min(enter, leave) < 0:
                return None
            result.append((low + enter, high - leave))
        return result

    def manifold(self, data):
        contacts = {}
        for contact in data.contact:
            a, b = contact.geom1, contact.geom2
            if contact.dist >= 0. or min(a, b) < 0 or self.side[a] * self.side[b] != -1:
                continue
            normal = contact.frame[:3]
            if self.side[a] < 0:
                a, b = b, a
                normal = -normal
            old = contacts.get((a, b))
            if old is None or contact.dist < old[0]:
                extent = .5 * contact.dist * normal
                contacts[a, b] = (contact.dist, np.concatenate((contact.pos - extent, contact.pos + extent)))
        return contacts

    def limit(self, before, pair, travel, curvature, at, manifold_at, start_contacts, end_contacts, surfaces):
        mj, model = self.mj, self.model
        witness = np.empty(6)
        cutoff = travel + 2 * MAX_COMPRESSION
        first, second = pair

        def distance(data, contacts, point=None):
            gap = mj.mj_geomDistance(model, data, first, second, cutoff, point)
            # Coincident support vertices can produce a zero-distance witness
            # from the convex distance query. Read the narrow-phase manifold.
            if abs(gap) > 1.e-9:
                return gap
            native = contacts().get(pair)
            if native is None:
                return self.certified_gap(data, pair, point)
            gap, segment = native
            corners = segment.reshape(2, 3)
            normal = (corners[1] - corners[0]) / gap
            center = corners.mean(axis=0)
            if spans := self.chords(data, pair, center, normal):
                gap = spans[1][0] - spans[0][1]
                segment = np.concatenate((center + spans[0][1] * normal, center + spans[1][0] * normal))
            if point is not None:
                point[:] = segment
            return gap

        gap0 = distance(before, start_contacts, witness)
        if gap0 > travel + SWEEP_TOLERANCE:
            return None
        if abs(gap0) > 1.e-9:
            initial_axis = (witness[3:] - witness[:3]) / gap0
            axis_length = np.linalg.norm(initial_axis)
            if .5 < axis_length < 2.:
                initial_axis /= axis_length
                # A separating axis can certify the full step without sampling
                # it, especially when two surfaces slide past each other.
                minimum_gap = min(self.plane_gap(before, pair, initial_axis),
                                  self.plane_gap(self.end, pair, initial_axis)) - curvature
                if minimum_gap > min(gap0, -2 * SWEEP_TOLERANCE) - SWEEP_TOLERANCE:
                    return None
        initial_witness = witness.copy()
        gap1 = distance(self.end, end_contacts)
        if .5 * (gap0 + gap1 - travel) > SWEEP_TOLERANCE:
            return None

        gaps = {0.: gap0, 1.: gap1}
        def sample(fraction):
            if fraction not in gaps:
                gaps[fraction] = distance(at(fraction), lambda: manifold_at(fraction))
            return gaps[fraction]

        # Far-side proximity can look clear again after a thin object tunnels.
        entrance = self.first_below(sample, gap0, gap1, travel, SWEEP_TOLERANCE)
        if entrance is None:
            return None
        surface = before
        gap = gap0
        witness[:] = initial_witness
        if entrance:
            surface = at(entrance)
            gap = distance(surface, lambda: manifold_at(entrance), witness)
        points = witness.reshape(2, 3)
        normal = (points[1] - points[0]) / gap if abs(gap) > 1e-9 else np.zeros(3)
        length = np.linalg.norm(normal)
        if not .5 < length < 2.:
            # Exact touching can have coincident witnesses. Find the
            # approach-side witness a few micrometres earlier on the same path.
            for fraction in (entrance - 2 * SWEEP_TOLERANCE / travel, 0.):
                surface = at(fraction) if fraction else before
                contacts = (lambda: manifold_at(fraction)) if fraction else start_contacts
                gap = distance(surface, contacts, witness)
                if gap <= 1.e-9:
                    continue
                normal = (points[1] - points[0]) / gap
                length = np.linalg.norm(normal)
                if .5 < length < 2.:
                    entrance = fraction
                    break
            else:
                return None
        normal /= length
        point = points.mean(axis=0)
        mid = surface.geom_xpos[list(pair)].mean(axis=0)
        centered = mid - ((mid - point) @ normal) * normal
        chords = self.chords(surface, pair, point, normal)
        centered_chords = self.chords(surface, pair, centered, normal)
        chord_gap = chords[1][0] - chords[0][1] if chords else gap
        # Prefer the middle of a face patch to a coincident corner witness.
        if centered_chords and abs((centered_chords[1][0] - centered_chords[0][1]) - chord_gap) <= 2 * SWEEP_TOLERANCE:
            point, chords = centered, centered_chords
        width = min((hi - lo for lo, hi in chords), default=0.) if chords else 0.
        allowed = max(2 * SWEEP_TOLERANCE, min(MAX_COMPRESSION, .25 * width))
        # If an externally restored pose already overlaps, forbid further entry.
        threshold = min(gap0, -allowed) - SWEEP_TOLERANCE
        unsafe = self.first_below(sample, gap0, gap1, travel, threshold)
        if unsafe is None:
            return None
        if surface is self.shadow:
            at(entrance)
        if chords:
            points = [point + chords[0][1] * normal, point + chords[1][0] * normal]
        if (surfaces.internal(surface, first, points[0], normal)
                or surfaces.internal(surface, second, points[1], -normal)):
            return None
        start_points = []
        for geom, position in zip(pair, points):
            local = (position - surface.geom_xpos[geom]) @ surface.geom_xmat[geom].reshape(3, 3)
            start_points.append(before.geom_xpos[geom] + before.geom_xmat[geom].reshape(3, 3) @ local)
        separation = (start_points[1] - start_points[0]) @ normal
        if gap0 >= 0.:
            separation = max(separation, 0.)
        return SurfaceLimit(pair, np.mean(start_points, axis=0), normal,
                            float(separation), allowed, unsafe, SWEEP_TOLERANCE / travel)

    def limits(self, data, start, surfaces):
        step = data.qvel * self.model.opt.timestep
        if not self.possible(start, step):
            return []
        if self.end is None:
            self.end = self.mj.MjData(self.model)
        self.end.qpos[:] = data.qpos
        self.mj.mj_kinematics(self.model, self.end)
        offsets = step[self.root_velocities]
        relative = np.linalg.norm(offsets[1, :3] - offsets[0, :3])
        angular = np.zeros(self.model.ngeom)
        turns = np.zeros_like(angular)
        for amount, geoms in zip(offsets[:, 3:], self.groups):
            turns[geoms] = np.linalg.norm(amount)
            angular[geoms] = turns[geoms] * self.rotation_levers[geoms]
        for dof, (geoms, arms) in self.hinges.items():
            turn = abs(step[dof])
            turns[geoms] += turn
            angular[geoms] += turn * arms
        # A point's deviation from its endpoint chord is bounded by a
        # second derivative (angular speed times angular travel) divided by 8.
        curvature = np.minimum(angular * .5, angular * turns / 8)
        start_manifold = end_manifold = None
        at_fraction = None

        def at(fraction):
            nonlocal at_fraction
            if fraction != at_fraction:
                self.shadow.qpos[:] = start
                self.mj.mj_integratePos(self.model, self.shadow.qpos, step, fraction)
                self.mj.mj_kinematics(self.model, self.shadow)
                at_fraction = fraction
            return self.shadow

        @lru_cache(maxsize=16)
        def manifold_at(fraction):
            state = at(fraction)
            self.mj.mj_collision(self.model, state)
            return self.manifold(state)

        def start_contacts():
            nonlocal start_manifold
            if start_manifold is None:
                start_manifold = self.manifold(data)
            return start_manifold

        def end_contacts():
            nonlocal end_manifold
            if end_manifold is None:
                self.mj.mj_collision(self.model, self.end)
                end_manifold = self.manifold(self.end)
            return end_manifold

        candidates = self.candidates(data, self.end, curvature)
        if candidates is None:
            return []
        first, second = candidates
        travel = relative + angular[first] + angular[second]
        possible = (travel > SWEEP_TOLERANCE) & ~self.separated_at_start(data, first, second, travel)
        if self.shadow is None and possible.any():
            self.shadow = self.mj.MjData(self.model)
        limits = []
        for a, b, distance in zip(first[possible].tolist(), second[possible].tolist(), travel[possible].tolist()):
            if (limit := self.limit(
                    data, (a, b), distance, curvature[a] + curvature[b], at, manifold_at,
                    start_contacts, end_contacts, surfaces)) is not None:
                limits.append(limit)
        return limits

    def add_limits(self, data, limits):
        indices = []
        for limit, reserve in limits:
            contact = self.mj.MjContact()
            contact.geom[:] = limit.pair
            contact.geom1, contact.geom2 = limit.pair
            contact.flex[:] = contact.elem[:] = contact.vert[:] = -1
            contact.pos[:] = limit.point
            frame = contact.frame.reshape(3, 3)
            normal = limit.normal
            tangent = np.eye(3)[np.argmin(np.abs(normal))]
            tangent -= (tangent @ normal) * normal
            tangent /= np.linalg.norm(tangent)
            frame[:] = normal, tangent, np.cross(normal, tangent)
            contact.dist = limit.gap
            contact.dim = 1
            contact.solref[:] = RIGID_CONTACT_TIME, 1.
            contact.solimp[:] = .9999, .9999, MAX_COMPRESSION, .5, 2.
            index = data.ncon
            if self.mj.mj_addContact(self.model, data, contact) == 0:
                indices.append((index, limit, reserve))
        return indices

    def reference_limits(self, data, indices):
        dt = self.model.opt.timestep
        for index, limit, reserve in indices:
            row = data.contact[index].efc_address
            if row >= 0:
                # Prevent further inward travel without prescribing rebound.
                velocity = min(0., (-limit.allowed + reserve - limit.gap) / dt)
                data.efc_aref[row] = (velocity - data.efc_vel[row]) / dt

    def limited_impact(self, data, limit, unlimited):
        # The final clipping changes velocity outside the solver, so its
        # normal impulse has no mjContactForce row. Recover it for sound only.
        mj, model = self.mj, self.model
        jacobian = np.empty((3, model.nv))
        first, second = model.geom_bodyid[list(limit.pair)]
        mj.mj_jac(model, data, jacobian, None, limit.point, first)
        normal_jacobian = -(limit.normal @ jacobian)
        mj.mj_jac(model, data, jacobian, None, limit.point, second)
        normal_jacobian += limit.normal @ jacobian
        closing = -float(normal_jacobian @ unlimited)
        speed_change = float(normal_jacobian @ (data.qvel - unlimited))
        if closing <= 0. or speed_change <= 0.:
            return None
        response = np.empty((1, model.nv))
        mj.mj_solveM(model, data, response, normal_jacobian.reshape(1, -1))
        inverse_mass = float(normal_jacobian @ response[0])
        if inverse_mass > 0.:
            return speed_change / (inverse_mass * model.opt.timestep), closing, tuple(limit.point[:2])
        return None

    def step(self, data, surfaces, entry_faces, prepare, *, record_impact=False):
        """Solve one 1 ms step, retrying from the same state if a sweep needs a stop."""
        mj, model = self.mj, self.model
        start, velocity = data.qpos.copy(), data.qvel.copy()
        activation, warmstart, time = data.act.copy(), data.qacc_warmstart.copy(), data.time
        stops = {}
        for attempt in range(MAX_CORRECTIONS + 1):
            if attempt:
                data.qpos[:], data.qvel[:], data.act[:] = start, velocity, activation
                data.qacc_warmstart[:], data.time = warmstart, time
                surfaces.entry_faces = entry_faces
                mj.mj_step1(model, data)
                prepare()
                indices = self.add_limits(data, stops.values())
                rebuild_constraints(mj, model, data)
                self.reference_limits(data, indices)
            mj.mj_step2(model, data)
            limits = self.limits(data, start, surfaces)
            if not limits:
                return
            if not attempt:
                self.guarded_steps += 1
            first = min(limits, key=lambda limit: limit.safe_fraction)
            for limit in limits:
                # A later face in the failed path might be behind the first
                # surface. Recheck it against the corrected motion before use.
                if limit.safe_fraction > first.safe_fraction + max(first.time_tolerance, limit.time_tolerance):
                    continue
                _, reserve = stops.get(limit.pair, (limit, limit.allowed))
                stops[limit.pair] = limit, reserve + 2 * SWEEP_TOLERANCE
        # The sweep certifies relative motion. Keep the common translation
        # so a sustained push can still move the pair toward the stage edge.
        fraction = first.safe_fraction
        unlimited = data.qvel.copy() if record_impact else None
        translations = self.root_velocities[:, :3]
        common = np.average(data.qvel[translations], axis=0, weights=model.body_subtreemass[list(self.roots)])
        for joint in self.swept_joints:
            dof = model.jnt_dofadr[joint]
            velocities = slice(dof, dof + (6 if model.jnt_type[joint] == mj.mjtJoint.mjJNT_FREE else 1))
            data.qvel[velocities] *= fraction
            data.qacc_warmstart[velocities] = 0.
        data.qvel[translations] += (1. - fraction) * common
        fallback = start.copy()
        mj.mj_integratePos(model, fallback, data.qvel, model.opt.timestep)
        for joint in self.swept_joints:
            qpos = model.jnt_qposadr[joint]
            size = 7 if model.jnt_type[joint] == mj.mjtJoint.mjJNT_FREE else 1
            data.qpos[qpos:qpos + size] = fallback[qpos:qpos + size]
        self.backoffs += 1
        if unlimited is not None:
            return self.limited_impact(data, first, unlimited)
