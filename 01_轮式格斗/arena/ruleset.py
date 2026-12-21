"""Identify the installed referee and the assets that affect a match."""

from functools import cache
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path

from .reference_2026 import MODEL_DIR, WIRING_VERSION


ROOT = Path(__file__).resolve().parents[1]
REPLAY_FORMAT = "wheel-arena-replay"


@cache
def ruleset_id(camera_catalog="full"):
    sources = [p for p in (ROOT / "arena").glob("*.py") if p.name not in {"build.py", "legacy_build.py"}]
    assets = [p for p in (ROOT / "arena/assets").rglob("*") if p.is_file()]
    assets.extend((ROOT / "viewer/textures").glob("tag36h11-*.png"))
    vehicles = list((ROOT / "robots").glob("*.json"))
    files = [ROOT / "run.py", ROOT / "arena/referee_native.cpp",
             ROOT / "designs/low-profile/robot.json", ROOT / "designs/starship/robot.json",
             MODEL_DIR / "starship-lidar-cad.json", MODEL_DIR / f"starship-wiring-{WIRING_VERSION}.json"]
    digest = sha256()
    digest.update(f"camera_catalog={camera_catalog}\0".encode("ascii"))
    for dependency in ("mujoco", "numpy"):
        digest.update(f"{dependency}={version(dependency)}\0".encode("ascii"))
    for path in sorted(sources + assets + vehicles + files):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8") + b"\0")
        with path.open("rb") as source:
            digest.update(file_digest(source, "sha256").digest())
    return digest.hexdigest()
