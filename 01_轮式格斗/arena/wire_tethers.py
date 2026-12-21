"""Slack and tensile load on leads with a released terminal."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .hardware import route_points
from .wire_load import COPPER_MODULUS, PINCH_STRESS, WIRE_PROPERTIES, WireLoad


@dataclass(frozen=True)
class ReleasedWire:
    points: np.ndarray
    bodies: tuple


class WireTethers:
    def __init__(self, model, data, damage, bodies, hinges, rest):
        self.model, self.data, self.damage = model, data, damage
        self.bodies, self.hinges, self.rest = bodies, hinges, rest
        self.routes = {team: {} for team in bodies}

    def route(self, team, index, angle):
        cable, _ = self.damage.cables[team][index]
        chassis = self.bodies[team]
        data = self.data
        rotation = data.xmat[chassis].reshape(3, 3)
        origin = data.xpos[chassis]
        points = np.asarray(route_points(cable, self.hinges[team], angle))
        start, end = points[[0, -1]] @ rotation.T + origin
        installed = np.array([start, end])
        moved = installed.copy()
        bodies = []
        for i, (point, part) in enumerate(zip((cable.points[0], cable.points[-1]),
                                              self.damage.tethered_wires[team][index], strict=True)):
            if part is not None:
                axes, offset = self.damage.loose_transform(part)
                moved[i] = axes @ installed[i] + offset
                bodies.append(part.body)
            else:
                bodies.append(self.model.body(f"{team}_lift").id if point.frame == "shovel" else chassis)
        offsets = (moved - installed) @ rotation
        spans = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        position = spans[:, None] / spans[-1] if spans[-1] else np.linspace(0., 1., len(points))[:, None]
        deformed = points + (1 - position) * offsets[0] + position * offsets[1]
        # Via points describe routing, not an extra tie to the chassis. The
        # cable can straighten and spend the length that had been in its bends.
        rest = self.rest[team, index][1]
        chord = (1 - position) * deformed[0] + position * deformed[-1]
        maximum = max(rest, float(np.linalg.norm(moved[1] - moved[0])))
        if np.linalg.norm(np.diff(deformed, axis=0), axis=1).sum() > maximum + 1e-6:
            curve = deformed - chord
            lo, hi = 0., 1.
            for _ in range(8):
                fraction = (lo + hi) / 2
                if np.linalg.norm(np.diff(chord + fraction * curve, axis=0), axis=1).sum() <= maximum:
                    lo = fraction
                else:
                    hi = fraction
            deformed = chord + lo * curve
        return ReleasedWire(deformed, tuple(bodies))

    def loads(self):
        """Return cable reactions and leads whose existing tensile limit was exceeded."""
        if not any(self.routes.values()):
            return None, {}
        model, data = self.model, self.data
        dt = model.opt.timestep
        applied = np.zeros(model.nv)
        jacobian = np.empty((3, model.nv))
        inertia_response = np.empty((1, model.nv))
        cuts = {}
        for team, routes in self.routes.items():
            chassis = self.bodies[team]
            rotation = data.xmat[chassis].reshape(3, 3)
            for index, route in routes.items():
                cable, geoms = self.damage.cables[team][index]
                start, end = route.points[[0, -1]] @ rotation.T + data.xpos[chassis]
                delta = end - start
                span = float(np.linalg.norm(delta))
                if span < 1e-9:
                    continue
                axis = delta / span
                mj.mj_jac(model, data, jacobian, None, start, route.bodies[0])
                gradient = -(axis @ jacobian)
                mj.mj_jac(model, data, jacobian, None, end, route.bodies[1])
                gradient += axis @ jacobian
                rest = self.rest[team, index][1]
                extension = span - rest + dt * (gradient @ data.qvel)
                if extension <= 0.:
                    continue
                mj.mj_solveM(model, data, inertia_response, gradient.reshape(1, -1))
                response = inertia_response[0]
                # Implicit spring at the end of the step. The reaction is
                # equal and opposite at the terminals even when one is a hinge.
                copper, crimp = WIRE_PROPERTIES[cable.gauge]
                area = copper * cable.strands
                stiffness = COPPER_MODULUS * area / max(rest, cable.diameter)
                extension += dt * dt * (response @ applied)
                tension = max(0., stiffness * extension / (1 + stiffness * dt * dt * (gradient @ response)))
                limit = crimp * cable.strands
                applied -= min(tension, limit) * gradient
                if tension > limit:
                    first, last = self.damage.tethered_wires[team][index]
                    segment = geoms[-1] if last is not None else geoms[0]
                    load = WireLoad(tension, limit, 0., PINCH_STRESS * area, 0., 0., tension / stiffness)
                    cuts[team, index] = segment, (last or first).debris_geom, load
        return applied, cuts
