import math

from .physics import DT, TEAMS


# Minimum force rise, force rise at full volume, and closing speed (m/s).
LIMITS = {"metal": (59, 320, .22), "block": (18, 100, .16), "wall": (82, 360, .24),
          "edge": (100, 360, .27), "landing": (174, 580, .56)}


class ImpactAudio:
    """Convert contact-load transients to sparse spectator audio cues."""

    def __init__(self, world):
        self.world = world
        self.walls = {world.model.geom(f"wall{i}").id for i in range(4)}
        self.wheels = set().union(*world.wheel_geom.values())
        self.loads = {}
        self.last_played = {}
        self.events = []
        self.reset_serial = dict(world.reset_serial)
        self.vehicle_contact_peaks = {}

    def classify(self, a, b, contact):
        world = self.world
        ea, eb = world.geom_entity[a], world.geom_entity[b]
        if ea is None or eb in TEAMS and ea not in TEAMS:
            a, b, ea, eb = b, a, eb, ea
        if ea in TEAMS and eb in TEAMS:
            return "metal", "cars"
        if eb and eb.startswith("block:"):
            return "block", eb
        if b in self.walls:
            return "wall", ea
        if b == world.stage_geom and (a not in self.wheels or abs(contact.frame[2]) < .86):
            if max(abs(contact.pos[0]), abs(contact.pos[1])) >= 1.16:
                return "edge", ea
        if b in (world.floor_geom, world.stage_geom):
            return "landing", ea
        return None

    def add_contact(self, loads, a, b, contact, normal_force):
        key = self.classify(a, b, contact)
        if key is None:
            return
        if key == ("metal", "cars") and self.world.geom_entity[a] != self.world.geom_entity[b]:
            self.record_vehicle_contact(a, b, contact, normal_force)
        closing = -float(self.world.data.efc_vel[contact.efc_address])
        self.add_load(loads, key, normal_force, closing, tuple(contact.pos[:2]))

    @staticmethod
    def add_load(loads, key, normal_force, closing, point):
        total, peak, speed, position = loads.get(key, (0., 0., 0., None))
        weight = normal_force * max(0., closing)
        loads[key] = (total + normal_force, max(peak, weight), max(speed, closing),
                      point if weight > peak else position)

    def record_vehicle_contact(self, first, second, contact, normal_force):
        world = self.world
        if first in world.damage.by_debris or second in world.damage.by_debris:
            return
        blue_first = world.geom_entity[first] == "blue"
        pair = (first, second) if blue_first else (second, first)
        peak = self.vehicle_contact_peaks.get(pair)
        if peak is not None and peak[0] >= normal_force:
            return
        # MuJoCo's contact normal points from geom1 toward geom2.
        sign = 1 if blue_first else -1
        normal = tuple(sign * float(value) for value in contact.frame[:3])
        self.vehicle_contact_peaks[pair] = (normal_force, world.tick, tuple(contact.pos), normal)

    def take_vehicle_contacts(self):
        """Return the largest contact-point force for each pair since the previous frame."""
        strongest = sorted(self.vehicle_contact_peaks.items(), key=lambda item: -item[1][0])[:4]
        self.vehicle_contact_peaks.clear()
        return [
            {
                "ms": round(tick * DT * 1000),
                "blue": self.world.model.geom(blue).name,
                "yellow": self.world.model.geom(yellow).name,
                "normal_force_n": round(force, 2),
                "point_m": [round(float(value), 4) for value in point],
                "normal_toward_yellow": [round(value, 4) for value in normal],
            }
            for (blue, yellow), (force, tick, point, normal) in strongest
        ]

    def finish_tick(self, loads):
        now = round(self.world.tick * DT * 1000)
        for team, serial in self.world.reset_serial.items():
            if serial != self.reset_serial[team]:
                self.last_played["landing", team] = now
                self.reset_serial[team] = serial
        for key, (force, _, closing, pos) in loads.items():
            kind, _ = key
            onset, loud, speed = LIMITS[kind]
            previous = self.loads.get(key, 0.)
            spike = force - previous
            if closing < speed or spike < onset or now - self.last_played.get(key, -1000) < 235:
                continue
            self.last_played[key] = now
            strength = min(1., .28 + .72 * math.log(max(1., spike/onset)) / math.log(loud/onset))
            self.events.append([now, kind, round(strength, 3), [round(float(v), 3) for v in pos]])
        self.loads = {key: filtered for key in self.loads.keys() | loads.keys()
                      if (filtered := .93 * self.loads.get(key, 0.) + .07 * loads.get(key, (0.,))[0]) > .5}
