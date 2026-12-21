"""Sensor-only driving assistance for the simulator's firmware reference bot."""

import math
from statistics import median

from .bots import values
from .physics import Action, WALL


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def wall_position(scan, yaw):
    """Estimate LiDAR position against the four known arena walls.

    A nearer obstruction only reduces the observed distance. Use several of the
    longest returns in each wall's sector, then cross-check opposite sides.
    """
    bands = [[], [], [], []]
    for i, distance in enumerate(scan):
        if distance < 0:
            continue
        angle = yaw + i * math.tau / len(scan)
        sector = round(angle / (math.pi / 2))
        delta = angle - sector * math.pi / 2
        if abs(delta) < .19:
            bands[sector % 4].append(distance * .001 * math.cos(delta))
    if not all(len(b) >= 5 for b in bands):
        return None
    east, north, west, south = (median(sorted(b)[-5:]) for b in bands)
    pairs = ((east, west), (north, south))
    if any(abs(a + b - 2 * WALL) > .09 for a, b in pairs):
        return None
    return tuple((b - a) / 2 for a, b in pairs)


class FirmwareGuard:
    def __init__(self, native):
        self.native = native

    @property
    def error(self):
        return self.native.error

    def poll_error(self):
        return self.native.poll_error() if hasattr(self.native, "poll_error") else self.error

    def set_block(self, block):
        self.native.set_block(block)

    def reset(self, team, now):
        self.native.reset(team, now)
        self.started = now
        self.stamp = -1
        self.position = None
        self.last_fix = -1000
        self.mode = "native"
        self.side = None
        self.phase_since = now

    def close(self):
        self.native.close()

    def step(self, now, obs):
        self.raw_action = raw = self.native.step(now, obs)
        imu = values(obs, "imu/body")
        history = obs.get("lidar/body")
        if not imu or not history or self.error:
            return raw
        yaw = math.radians(imu[2] / 100)
        stamp, scan = history[-1]
        if stamp != self.stamp:
            self.stamp = stamp
            if fix := wall_position(scan, yaw):
                self.position = fix
                self.last_fix = now
        # Let the real boot and reverse approach run first.
        # The horizontal scan tilts off the walls as the rear wheels climb.
        # Finish the current approach only while the IMU confirms that pitch.
        on_ramp = self.mode == "climb" and abs(imu[1]) > 500 and now - self.phase_since < 1500
        if now - self.started < 3350 or self.position is None or (now - self.last_fix > 400 and not on_ramp):
            return raw

        xy = self.position
        axis = max(range(2), key=lambda i: abs(xy[i]))
        radius = abs(xy[axis])
        forward = (math.cos(yaw), math.sin(yaw))
        if radius > 1.19 and self.mode not in ("align", "climb"):
            self.mode = "align"
            self.side = (axis, math.copysign(1., xy[axis]))
            self.phase_since = now
        if self.mode in ("align", "climb"):
            axis, side = self.side
            outward = math.atan2(side if axis == 1 else 0., side if axis == 0 else 0.)
            angle = wrap(outward - yaw)
            if radius < .85:
                self.mode = "native"
            elif self.mode == "climb" and now - self.phase_since > 1900:
                self.mode = "align"
                self.phase_since = now
            if self.mode == "align":
                # Give the fixed front blade room to pivot clear of the bevel.
                if abs(xy[axis]) < 1.43 and abs(forward[axis]) > .54 and abs(angle) > .55:
                    return self.drive(raw, .58 * math.copysign(1., side * forward[axis]))
                if abs(angle) > .14:
                    return self.drive(raw, 0., max(-.62, min(.62, angle * .85)))
                self.mode = "climb"
                self.phase_since = now
            if self.mode == "climb":
                return self.drive(raw, -.89, max(-.20, min(.20, angle * .7)))

        speed = (raw.left + raw.right) / 2
        projected = max(abs(p + speed * f * .38) for p, f in zip(xy, forward))
        if self.mode == "edge":
            if radius < .85:
                self.mode = "native"
        elif (radius > .90 and projected > 1.06) or radius > 1.08:
            self.mode = "edge"
        if self.mode == "edge":
            angle = wrap(math.atan2(-xy[1], -xy[0]) - yaw)
            direction = 1 if abs(angle) <= math.pi / 2 else -1
            if direction == -1:
                angle = wrap(angle + math.pi)
            drive = direction * (.56 if abs(angle) < .80 else 0.)
            return self.drive(raw, drive, max(-.54, min(.54, angle * .85)))
        return raw

    @staticmethod
    def drive(raw, speed, turn=0.):
        return Action(max(-1., min(1., speed - turn)), max(-1., min(1., speed + turn)), raw.lift)
