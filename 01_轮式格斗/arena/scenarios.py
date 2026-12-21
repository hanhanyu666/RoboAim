import math
import mujoco as mj

from .physics import Action, STOW


class Script:
    def __init__(self, fn):
        self.fn = fn

    def reset(self, team, now):
        pass

    def step(self, now, obs):
        return self.fn(now, obs)

    def close(self):
        pass


def showcase(world):
    # A shallow crossing angle puts the fixed blade under one side of the passive blade.
    world.free_pose("blue_joint", (-.40, 0., .1203), .24)
    world.free_pose("yellow_joint", (.24, .12, .1203), math.pi)
    world.data.joint("yellow_lift").qpos[:] = .06 * STOW
    world.place_block("blue", -.68, .57)
    world.place_block("yellow", .62, .58)
    mj.mj_forward(world.model, world.data)


def showcase_bots():
    def blue(now, _):
        if now < 1650:
            return Action(1, 1)
        if now < 2450:
            return Action(.28, .64)
        return Action(.36, .36)

    def yellow(now, obs):
        samples = obs.get("edge/shovel")
        if 400 <= now < 1070 and samples and not all(samples[-1][1]):
            return Action(-.36, -.36)
        if now < 1950:
            return Action(.45, .45)
        return Action(.26, .51)

    return Script(blue), Script(yellow)


def front_lip_start(world, team):
    """Place a raised passive practice blade just before its first lip contact."""
    side = 1 if team == "yellow" else -1
    start_x = 1.338 if team == "yellow" else -1.342
    world.free_pose(f"{team}_joint", (start_x, -side*.75, .074), math.pi if side > 0 else 0.)
    mj.mj_forward(world.model, world.data)


def stall(world):
    world.free_pose("blue_joint", (1.745, .35, .0602))
    mj.mj_forward(world.model, world.data)


def stall_bots():
    return (Script(lambda now, _: Action(1, 1) if now < 10000 else Action()),
            Script(lambda *_: Action()))
