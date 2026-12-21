"""Mass calibration for the 2025 national competition reference car."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .power_supply import DriveFeed, PowerStep


# Provisional race weight recalled by the team. Component masses are estimates.
TOTAL_MASS = 3.99
WHEEL_MASS = .150
REAR_GUIDE = '屁股_光电_装配体-2'
REAR_GUIDE_PART = 3  # Simplified rear profile in robots/firmware-2025.json.
REAR_DEVICES = ('edge_yellow/rear/1', 'edge_yellow/rear/2', 'adc/ring/5')
SHOVEL_SWITCHES = ('edge/shovel/1', 'edge/shovel/2')
# The exported left PCB marks the original seat and sightline. The organizer
# specifies the same 6012M module as the other three channels.
OLD_LEFT_RANGEFINDER = 'TOF050F_激光测距-6'
RANGEFINDER_SEATS = {
    'laser/fore_aft/1': 'shared 6012M module registered to matching front CAD cover',
    'laser/fore_aft/2': 'shared 6012M module registered to rear narrow CAD cover',
    'laser/sides/1': 'inferred PCB seat on existing three-way bracket and original left sightline',
    'laser/sides/2': 'inferred vertical PCB fit between existing two-way bracket and right 6012M cover',
}
DRIVE_MASS = .688
REGULATOR_MASS = .260
REGULATOR_SIZE = (.077, .074, .031)
REGULATOR_POS = (-.0128, -.0015, -.0105)
# The reference rail is rated 24 V / 30 A. Its individual leads were not measured.
DRIVE_FEED = DriveFeed((PowerStep(0., 0., 10., regulator_voltage=24., regulator_amps=30., efficiency=.95),
                       PowerStep(0., 0., 8.5)))
# Passive hinge damping used by the 2025 reference.
SHOVEL_HINGE_DAMPING = .065
# Lower the estimated chassis mass centre, independent of the CAD collision hull.
CHASSIS_COM_DROP = .010

# SolidWorks mass properties of 一体前铲.SLDPRT in the hinge frame.
ONE_PIECE_VOLUME = .00040620789234876336
ONE_PIECE_COM = (.133146993, .000009860, -.050224637)
ONE_PIECE_UNIT_INERTIA = (
    (2.09959950e-6, -4.38245387e-10, -4.03364758e-7),
    (-4.38245387e-10, 1.06898791e-6, 3.69390813e-10),
    (-4.03364758e-7, 3.69390813e-10, 2.46437496e-6),
)


@lru_cache(maxsize=1)
def one_piece_geometry():
    path = Path(__file__).with_name("assets") / "2025-one-piece.npz"
    if not path.is_file():
        raise ValueError("公开版不含 2025 国赛基准车的碰撞网格。请用回放查看历史比赛，或选择其他战车。")
    with np.load(path) as geometry:
        vertices, faces = geometry["vertices"], geometry["faces"]
        hulls = tuple(geometry[name] for name in geometry.files if name.startswith("hull_"))
    return vertices, faces, hulls


def one_piece_inertial_box():
    # A contact-free box with the CAD's centroid and principal inertias allows
    # the blade and separately mounted sensors to contribute to the same link.
    moments, axes = np.linalg.eigh(ONE_PIECE_UNIT_INERTIA)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    half_sizes = np.sqrt(1.5 * (sum(moments) - 2 * moments) / ONE_PIECE_VOLUME)
    return half_sizes, axes
