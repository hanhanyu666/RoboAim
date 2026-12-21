"""Loads on routed, flexible leads. Distances are metres and forces are newtons."""

from dataclasses import dataclass
import math

import numpy as np


# Nominal copper area per conductor and representative crimp pull strength.
# TE 108-160822 lists 17.8 N for 26 AWG. TE 108-143081 lists 135/200 N
# for 16/14 AWG. The arena uses their midpoint for its 15 AWG power lead.
WIRE_PROPERTIES = {"dupont": (.13e-6, 17.8), "awg15": (1.65e-6, 167.5), "ffc": (.05e-6, 8.)}
COPPER_MODULUS = 117e9  # C11000, Copper Development Association
# Effective single-shear stress for a pinched core, a competition estimate.
# This is not a tested pressure rating for a particular insulated harness.
PINCH_STRESS = 150e6
SAME_CONTACT_FACE = math.sqrt(.5)


@dataclass(frozen=True)
class ContactStroke:
    direction: np.ndarray
    depth: float
    unloaded_depth: float


class WireContactHistory:
    """Keep overlap from a previous contact face out of the current stroke."""

    def __init__(self):
        self.previous = {}
        self.current = {}

    def next_step(self):
        self.previous, self.current = self.current, {}

    def unloaded_depth(self, pair, direction, depth, *, exposed):
        old = self.previous.get(pair)
        if not exposed:
            unloaded = depth
        elif old is None:
            unloaded = 0.
        elif old.direction @ direction < SAME_CONTACT_FACE:
            # A different face may become the shortest exit from overlap without
            # moving the original contact point in the new direction at all.
            unloaded = min(depth, old.depth)
        else:
            direction = old.direction
            unloaded = min(depth, old.unloaded_depth)
        deepest = self.current.get(pair)
        if deepest is None or depth > deepest.depth:
            self.current[pair] = ContactStroke(direction.copy(), depth, unloaded)
        return unloaded


@dataclass(frozen=True)
class WireLoad:
    tension: float
    pull_limit: float
    pinch: float
    pinch_limit: float
    penetration: float
    compression: float
    extension: float

    @property
    def pinch_dominates(self):
        return self.pinch / self.pinch_limit > self.tension / self.pull_limit

    @property
    def ratio(self):
        return max(self.tension / self.pull_limit, self.pinch / self.pinch_limit)

    def report(self):
        pinch = self.pinch_dominates
        # The linear elastic tension applies up to the connector breaking. The
        # extrapolated force at the end of the simulation step is not sustained.
        force = self.pinch if pinch else min(self.tension, self.pull_limit)
        return {
            "failure_mode": "backed_pinch" if pinch else "tension",
            "force_n": round(force, 3),
            "limit_n": round(self.pinch_limit if pinch else self.pull_limit, 3),
            "penetration_mm": round(1000 * self.penetration, 4),
            "compression_mm": round(1000 * self.compression, 4),
            "route_extension_mm": round(1000 * self.extension, 4),
        }


def jacket_closure(cable):
    if cable.ribbon_width:
        return cable.diameter * .45
    area, _ = WIRE_PROPERTIES[cable.gauge]
    if cable.jacket_diameter:
        return cable.jacket_diameter - math.sqrt(4 * area * cable.strands / math.pi)
    return cable.diameter - math.sqrt(4 * area / math.pi)


def _segment_lengths(runs):
    return np.sqrt(np.add.reduce(runs * runs, axis=1))


@dataclass(frozen=True)
class WireRouteGeometry:
    points: np.ndarray
    runs: np.ndarray
    squared_spans: tuple[float, ...]
    lengths: np.ndarray

    @classmethod
    def from_points(cls, points):
        points = np.array(points, dtype=float, order="C", copy=True)
        points.setflags(write=False)
        runs = np.diff(points, axis=0)
        return cls(points, runs, tuple(float(run @ run) for run in runs), _segment_lengths(runs))


def route_load(cable, points, segment, position, displacement, rest_length, pinch=0., compression=0.):
    """Displace the contacted run while allowing its bends to move.

    The displacement tapers with distance along the wire to its two physical
    terminals. A via point describes routing, not a third rigid termination.
    Straight-line subdivisions consequently do not change the estimated load.
    An unchanged route can pass its precomputed WireRouteGeometry as points.
    """
    geometry = points if isinstance(points, WireRouteGeometry) else None
    if geometry is None:
        points = np.asarray(points, dtype=float)
        start, end = points[segment:segment + 2]
        run = end - start
        span2 = float(run @ run)
    else:
        points = geometry.points
        start = points[segment]
        run = geometry.runs[segment]
        span2 = geometry.squared_spans[segment]
    fraction = min(max((position - start) @ run / span2, 0.), 1.) if span2 else 0.
    point_index = segment + 1
    route = np.empty((len(points) + 1, points.shape[1]), dtype=float)
    route[:point_index] = points[:point_index]
    route[point_index] = start + fraction * run
    route[point_index + 1:] = points[point_index:]
    if geometry is None:
        lengths = _segment_lengths(np.diff(route, axis=0))
    else:
        # Inserting the contact replaces just one run with two shorter runs.
        lengths = np.empty(len(points), dtype=float)
        lengths[:segment] = geometry.lengths[:segment]
        lengths[segment:segment + 2] = _segment_lengths(np.diff(route[segment:segment + 3], axis=0))
        lengths[segment + 2:] = geometry.lengths[segment + 1:]
    distances = np.empty(len(route))
    distances[0] = 0.
    np.cumsum(lengths, out=distances[1:])
    station = distances[point_index]
    total = distances[-1]
    # Only charge additional extension to the impact. Do not let a tiny
    # pre-existing articulation tolerance turn first contact into a failure.
    free_length = max(float(total), rest_length)
    if 0. < station < total:
        if displacement[0] == 0. and displacement[1] == 0. and displacement[2] == 0.:
            # Preserve the separate sum even when the route did not move.
            total = float(lengths.sum())
        else:
            weights = np.minimum(distances / station, (total - distances) / (total - station))
            deformed = route + weights[:, None] * displacement
            total = float(_segment_lengths(np.diff(deformed, axis=0)).sum())
    # Slack belongs to the whole cable and is consumed by articulation as well
    # as by the impact. A bend pushed toward its terminals can give length back.
    extension = float(total - free_length)
    copper, crimp = WIRE_PROPERTIES[cable.gauge]
    area = copper * cable.strands
    tension = COPPER_MODULUS * area * max(0., extension) / max(rest_length, cable.diameter)
    return WireLoad(tension, crimp * cable.strands, pinch, PINCH_STRESS * area,
                    float(np.linalg.norm(displacement)) + compression, compression, extension)
