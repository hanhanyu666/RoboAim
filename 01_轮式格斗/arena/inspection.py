"""Shared inspection reporting. Match setup still stops at the first failure."""

BODY_AXES = (("-X (rear)", "+X (front)"), ("-Y (right)", "+Y (left)"), ("-Z (down)", "+Z (up)"))
STOWED_SIZE = .300


def report(issues, message, *, key=None):
    if issues is None:
        raise ValueError(message)
    issues.setdefault(message if key is None else key, message)


def check_envelope(issues, name, bounds, limits, rule, *, tolerance=0., axes=BODY_AXES, pose=""):
    for (lo, hi), (minimum, maximum), (negative, positive) in zip(bounds, limits, axes):
        for outside, direction, excess in (
            (lo < minimum-tolerance, negative, minimum-lo),
            (hi > maximum+tolerance, positive, hi-maximum),
        ):
            if outside:
                report(issues, f"{name}: exceeds {rule} toward {direction} by {excess*1000:.3f} mm{pose}",
                       key=(name, rule, direction))
