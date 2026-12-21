"""Optional native kernels for the installed MuJoCo referee."""

import ctypes as c
from functools import cache
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np


SOURCE = Path(__file__).with_suffix(".cpp")
ROOT = SOURCE.parents[1]


def library_path():
    revision = sha256(SOURCE.read_bytes()).hexdigest()[:16]
    return ROOT / "build" / f"referee-native-{revision}.dll"


class Bounds(c.Structure):
    _fields_ = [("count", c.c_size_t)] + [(name, c.c_void_p) for name in (
        "geoms", "low", "high", "end_low", "end_high", "swept_low", "swept_high",
    )]


def pointer(array):
    return array.ctypes.data


class RefereeNative:
    def __init__(self, path, mujoco):
        self.dll = c.CDLL(str(path))
        self.engine = c.CDLL(str(Path(mujoco.__file__).with_name("mujoco.dll")))
        ptr, count, number = c.c_void_p, c.c_size_t, c.c_double

        def function(name, result, *args):
            method = getattr(self.dll, "arena_" + name)
            method.argtypes = args
            method.restype = result
            return method

        if function("mujoco_abi", c.c_int)() != mujoco.mj_version():
            raise RuntimeError("Native referee was built for a different MuJoCo ABI")
        bind = function("bind", None, ptr, ptr, ptr, ptr, ptr, ptr)
        bind(*(c.cast(getattr(self.engine, name), ptr) for name in (
            "mj_ray", "mj_rayMesh", "mju_rayGeom", "mj_rnePostConstraint", "mj_objectAcceleration", "mj_objectVelocity",
        )))
        self.scan = function("scan", None, ptr, ptr, ptr, ptr, ptr, count, number, ptr, ptr)
        self.face = function("face_visible", c.c_int, ptr, ptr, ptr, ptr, ptr, count, c.c_int, ptr)
        self.adc = function("adc", c.c_int, ptr, ptr, ptr, ptr, ptr, ptr, ptr, count, number, ptr, ptr)
        self.seats = function("mount_owners", None, ptr, ptr, ptr, count, ptr, ptr, ptr, count, number, ptr, ptr)
        self.motion = function("mount_motion", None, ptr, ptr, ptr, ptr, count, ptr, ptr)
        self.tune = function("tune", c.c_int, ptr, ptr, number, c.POINTER(c.c_double))
        self.prepare = function("prepare_tires", c.c_int, ptr, ptr, ptr, c.c_int, number, number, ptr,
                                c.POINTER(c.c_int))
        self.surface_indices = function("surface_indices", c.c_int, ptr, ptr, ptr, ptr)
        self.pairs = function("pairs", c.c_ssize_t, ptr, c.POINTER(Bounds), c.POINTER(Bounds), ptr,
                              number, c.POINTER(c.POINTER(c.c_int)))

    def tune_contacts(self, data, teams, limit):
        depth = c.c_double()
        changed = self.tune(data._address, pointer(teams), limit, c.byref(depth))
        return depth.value, bool(changed)

    def prepare_tires(self, data, tires, entities, off_field, friction, alignment, scratch):
        changed = c.c_int()
        count = self.prepare(data._address, pointer(tires), pointer(entities), off_field, friction, alignment,
                             pointer(scratch), c.byref(changed))
        return scratch[:count], bool(changed.value)

    def relevant_surfaces(self, data, links, vehicle_links, scratch):
        count = self.surface_indices(data._address, pointer(links), pointer(vehicle_links), pointer(scratch))
        return scratch[:count] if count >= 0 else None

    def scan_distances(self, model, data, origin, directions, groups, limit, hit, distances):
        origin, directions = np.ascontiguousarray(origin), np.ascontiguousarray(directions)
        self.scan(model._address, data._address, pointer(origin), pointer(directions), pointer(groups),
                  len(directions), limit, pointer(hit), pointer(distances))

    def face_visible(self, model, data, origin, directions, groups, geom, hit):
        origin, directions = map(np.ascontiguousarray, (origin, directions))
        return bool(self.face(model._address, data._address, pointer(origin), pointer(directions),
                              pointer(groups), len(directions), geom, pointer(hit)))

    def adc_best(self, model, data, origin, aim, side, groups, pattern, limit, hit, value):
        origin, aim, side = map(np.ascontiguousarray, (origin, aim, side))
        return self.adc(model._address, data._address, pointer(origin), pointer(aim), pointer(side),
                        pointer(groups), pointer(pattern), len(pattern), limit, pointer(hit), pointer(value))

    def mount_owners(self, model, data, nearby, starts, directions, possible, length):
        nearby = np.ascontiguousarray(nearby, dtype=np.int32)
        starts, directions, possible = map(np.ascontiguousarray, (starts, directions, possible))
        owners = np.empty(len(starts), dtype=np.int32)
        distances = np.empty(len(starts))
        self.seats(model._address, data._address, pointer(nearby), len(nearby), pointer(starts), pointer(directions),
                   pointer(possible), len(starts), length, pointer(owners), pointer(distances))
        return owners, distances

    def mount_motion(self, model, data, geoms, rows, acceleration, velocity):
        self.motion(model._address, data._address, pointer(geoms), pointer(rows), len(rows),
                    pointer(acceleration), pointer(velocity))

    def swept_pairs(self, model, bounds, swept, curvature, tolerance):
        arrays = [tuple(np.ascontiguousarray(item) for item in (*side, *box))
                  for side, box in zip(bounds, swept)]
        a, b = [Bounds(len(side[0]), *(pointer(item) for item in side)) for side in arrays]
        result = c.POINTER(c.c_int)()
        size = self.pairs(model._address, c.byref(a), c.byref(b), pointer(curvature), tolerance, c.byref(result))
        if size < 0:
            return None  # Python can use the original selector if the scratch allocation failed.
        if not size:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        pairs = np.ctypeslib.as_array(result, shape=(size, 2)).copy()
        return pairs[:, 0], pairs[:, 1]


@cache
def native_backend():
    if sys.platform != "win32" or os.environ.get("ARENA_REFEREE_NATIVE") == "0":
        return None
    path = library_path()
    if not path.is_file():
        return None
    import mujoco

    return RefereeNative(path, mujoco)
