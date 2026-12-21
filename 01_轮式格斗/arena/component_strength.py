"""Calibrated impulse and filtered contact-load thresholds for installed components."""

from dataclasses import dataclass


RESPONSE_S = .020
IMPULSE_GAP_S = .025
IMPULSE_MIN_FORCE = 15.
MIN_CONTACT_DURATION_S = .005
MAX_CONTACT_FORCE = 450.
DAMAGE_EPISODES_REQUIRED = 2
IMPACT_WINDOW_S = .012
MIN_CLOSING_SPEED = .45
MIN_IMPACT_FORCE = 20.


@dataclass(frozen=True)
class Strength:
    force_limit: float
    impulse_limit: float
    board: bool = False


# Each damaging episode requires 5 ms of uninterrupted load at the component's
# force limit, plus the filtered force (N, 20 ms response) and impulse (N·s) limits.
# This rejects 1–4 ms solver spikes even during light contact.
# Bare boards (board=True) count opposing crush forces; external hard-cased sensors
# count net unbalanced force so zero-momentum CAD-gap wedging cancels cleanly.
STRENGTH = {
    # Exposed bare PCBs (protected inside armor -> 0 hits; direct metal shovel hit -> fragile).
    "imu":            Strength( 50.,  1.20, board=True),
    "gray":           Strength( 65.,  1.60, board=True),
    "power":          Strength( 65.,  1.60, board=True),
    "stm32h7":        Strength( 75.,  1.80, board=True),
    "stm32f103":      Strength( 75.,  1.80, board=True),
    "3v3":            Strength( 75.,  1.80, board=True),
    "luckfox-board":  Strength( 75.,  1.80, board=True),
    "motor_driver":   Strength( 95.,  2.40, board=True),
    "pdb":            Strength(100.,  2.60, board=True),
    "pdb-dual":       Strength(100.,  2.60, board=True),
    # Potted converters & LiPo battery pack.
    "5v":             Strength(180.,  6.00, board=True),
    "battery":        Strength(240.,  9.00, board=True),
    "24v":            Strength(320., 16.00, board=True),
    # External optical & mechanical assemblies (hollow plastic < glass-lens < solid-potted switch).
    "laser":          Strength(120.,  5.50),
    "adc":            Strength(180.,  9.00),
    "lidar":          Strength(190.,  9.50),
    "maixcam":        Strength(200., 10.50),
    "edge":           Strength(260., 14.00),
    # Rugged threaded M18 yellow switch barrel and steel motor gearbox housings.
    "edge_yellow":    Strength(360., 32.00),
    "motor":          Strength(380., 22.00),
}


def strength_for(kind):
    return STRENGTH["maixcam" if kind in ("tag", "camera") else kind]
