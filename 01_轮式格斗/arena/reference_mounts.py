"""Installed devices of the two official CAD assemblies, in chassis or hinge coordinates."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .hardware import CAMERA_MODELS, PRO_CAMERA
from .retention import Fixture, material_factor
from .reference_2025 import REAR_DEVICES, REAR_GUIDE, SHOVEL_SWITCHES


@lru_cache(maxsize=1)
def _assemblies():
    return json.loads(Path(__file__).with_name("assets").joinpath("reference-mounts.json").read_text("utf-8"))


def assembly(robot):
    if robot.passive_shovel and not robot.hardware:
        if "national" not in _assemblies():
            raise ValueError("公开版不含 2025 国赛基准车装配数据。请用回放查看历史比赛，或选择其他战车。")
        profile = _assemblies()["national"]
        if robot.preview_reference_mounts:
            return profile
        return {"sha256": profile["sha256"], "guards": {REAR_GUIDE: profile["guards"][REAR_GUIDE]},
                "devices": [row for row in profile["devices"]
                            if row["kind"] in ("adc", "gray", "laser") or row["id"] in REAR_DEVICES + SHOVEL_SWITCHES]}
    if robot.deke_drive and robot.design is None:
        return _starship_assembly()
    return {}


@lru_cache(maxsize=1)
def _starship_assembly():
    profile = _assemblies()["starship"]
    # The retained frame and the battery-equipped camera share one device mount.
    camera_and_frame_mass = CAMERA_MODELS[PRO_CAMERA].mass + .010
    return profile | {"devices": [row | {"mass": camera_and_frame_mass} if row["id"] == "tag/body" else row
                                   for row in profile["devices"]]}


def starship_plates():
    return _assemblies()["starship"]["plates"]


def public_devices(profile):
    return [{k: v for k, v in device.items() if k not in ("patches", "bearing_patches", "mass", "contact_vertices")}
            for device in profile["devices"]]


def fixture(device, surfaces):
    fasteners = device.get("fasteners", ())
    if fasteners and fasteners[0]["kind"] in ("probe_locknuts", "screws", "nylon_standoffs"):
        method = fasteners[0]["kind"]
        return Fixture(device["kind"], {}, None, method="locknuts" if method == "probe_locknuts" else method)
    points = np.vstack([p for p, _, _ in surfaces])
    normals = np.vstack([np.broadcast_to(n, p.shape) for p, n, _ in surfaces])
    areas = np.concatenate([np.full(len(p), a) for p, _, a in surfaces])
    patches = {}
    for name, packed in device["patches"].items():
        mask = np.unpackbits(np.frombuffer(bytes.fromhex(packed).ljust((len(points)+7)//8, b'\0'),
                                            dtype=np.uint8))[:len(points)].astype(bool)
        patches[name] = points[mask], normals[mask], areas[mask]
    primary = fasteners[0]["support"] if fasteners else None
    method = next((f["kind"] for f in fasteners if f["kind"] in ("cable_tie","hot_glue","hook_loop")), None)
    # Same seat material and thickness scaling as contestant parts. Use
    # measured deck thickness and the published printing materials elsewhere.
    decks = {plate["cad_node"]: (plate["material"], 2*plate["half_size"][2]) for plate in starship_plates()}
    names = set(patches) | set(device.get("bearing_patches", {})) | {f["support"] for f in fasteners}
    factors = {}
    for name in names:
        material, thickness = decks.get(name, ("pa6_cf" if "铲子" in name else "pla", .004))
        factors[name] = material_factor(material, thickness)
    joint = Fixture(device["kind"], patches, primary, factors, method=method)
    for name, packed in device.get("bearing_patches", {}).items():
        mask = np.unpackbits(np.frombuffer(bytes.fromhex(packed).ljust((len(points)+7)//8, b'\0'),
                                           dtype=np.uint8))[:len(points)].astype(bool)
        joint.add_stop(name, points[mask], normals[mask], areas[mask], factors[name])
    return joint
