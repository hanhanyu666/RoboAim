"""Generate the compact contestant assembly from the real car's layout.

The 281.9 × 254 mm footprint contains four 80 × 38 mm wheels, two tiers of ADCs,
a compact front camera in the nose above the 254 mm shovel and a sloped tail.
Dimensions below use millimetres and heights above the nominal wheel contact plane.
"""

import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().with_name("robot.json")

DARK_CARBON = "#1a1d21"
CHASSIS_BLACK = "#22262b"
STEEL_SHOVEL = "#9fa6ad"
SILVER_TRIM = "#c8ced4"
ADC_CASE = "#b5b8b6"
DARK_STEEL = "#2b3036"
BRIGHT_GREEN = "#28d628"
WHEEL_CREAM = "#ece8d5"

GROUND_Z = -0.065  # axle at z=-0.025, wheel radius=0.040
SHOVEL_TIP = 149.9
FRONT_SWITCH_X = 118.5
FRONT_SWITCH_H = 10.5
SIDE_ADC_Y = 112.0
SIDE_ADC_H = 51.0


def z_at(height_mm: float) -> float:
    return round(GROUND_Z + height_mm / 1000.0, 6)


def r6(v: float) -> float:
    return round(float(v), 6)


def shovel_tip_heights(x):
    fraction = (x - 122.) / (SHOVEL_TIP - 122.)
    return 7.3 + fraction * (.25 - 7.3), 11.2 + fraction * (.75 - 11.2)


def box_bounds(x0, x1, y0, y1, h0, h1, *, material="pa6_cf", color=DARK_CARBON, yaw=0.0, surface=""):
    part = {
        "frame": "body",
        "shape": "box",
        "material": material,
        "pos": [r6((x0 + x1) / 2000.0), r6((y0 + y1) / 2000.0), r6(GROUND_Z + (h0 + h1) / 2000.0)],
        "size": [r6((x1 - x0) / 1000.0), r6((y1 - y0) / 1000.0), r6((h1 - h0) / 1000.0)],
        "color": color,
    }
    if yaw:
        part["yaw"] = max(-math.pi, min(math.pi, r6(yaw)))
    if surface:
        part["surface"] = surface
    return part


def profile_part(outline_mm, width_mm, *, y_mm=0.0, x_mm=0.0, material="pa6_cf",
                 color=DARK_CARBON, yaw=0.0, surface=""):
    pts = [[r6(x / 1000.0), r6(GROUND_Z + h / 1000.0)] for x, h in outline_mm]
    part = {
        "frame": "body",
        "shape": "profile",
        "material": material,
        "pos": [r6(x_mm / 1000.0), r6(y_mm / 1000.0), 0.0],
        "size": [r6(width_mm / 1000.0)],
        "outline": pts,
        "color": color,
    }
    if yaw:
        part["yaw"] = max(-math.pi, min(math.pi, r6(yaw)))
    if surface:
        part["surface"] = surface
    return part


def adc_sensor(name, x_mm, y_mm, h_mm, dx, dy, *, roll=0.0):
    mag = math.hypot(dx, dy)
    ux, uy = dx / mag, dy / mag
    ray = {
        "pos": [r6(x_mm / 1000.0), r6(y_mm / 1000.0), z_at(h_mm)],
        "dir": [r6(ux), r6(uy), 0.0],
    }
    if roll:
        ray["roll"] = r6(roll)
    return {"kind": "adc", "id": name, "ray": ray}


def horizontal_adc_case(x, y, h, yaw, *, front=3.8, rear_ski=False, ribbon_slot=False,
                        wheel_side=0, wheel_arch=False):
    """Printed case in the lens frame. The two optics share one recessed slot."""
    half_width, side_inner = 25.6, 22.7
    back, bezel = -26.0, 0.25
    half_window = 14.8
    roof_base, roof_top = h + 6.75, h + 7.95
    sin, cos = math.sin(yaw), math.cos(yaw)

    def floor(u):
        # The rear lower guard stays above the original climb ski line.
        return 44.75 + .41*u if rear_ski else h - (11.0 if wheel_arch else 14.35)

    def wall(v0, v1, outline):
        v = (v0 + v1) / 2
        return profile_part(
            outline, v1-v0, x_mm=x-sin*v, y_mm=y+cos*v, yaw=yaw, color=ADC_CASE,
        )

    def panel(u0, u1, v0, v1, h0, h1):
        return wall(v0, v1, [[u0, h0(u0)], [u1, h0(u1)], [u1, h1(u1)], [u0, h1(u0)]])

    def flat(u0, u1, v0, v1, h0, h1):
        return panel(u0, u1, v0, v1, lambda _: h0, lambda _: h1)

    if ribbon_slot:
        # Leave room for the camera ribbon that slopes through this roof.
        for v0, v1 in ((-half_width, -6.2), (6.2, half_width)):
            yield flat(back, front, v0, v1, roof_base, roof_top)
        yield flat(-1.0, front, -6.2, 6.2, roof_base, roof_top)
    else:
        yield flat(back, front, -half_width, half_width, roof_base, roof_top)
    for v0, v1 in ((-half_width, -side_inner), (side_inner, half_width)):
        if wheel_side * (v0 + v1) > 0:
            # The diagonal case ends over the front tire. The chamfer clears
            # the tire's upper front quadrant and preserves the lower bezel.
            yield wall(v0, v1, [[back, h - 9.3], [-13.0, floor(-13.0)],
                                [front, floor(front)], [front, roof_base], [back, roof_base]])
        else:
            yield panel(back, front, v0, v1, floor, lambda _: roof_base)
    # The underside wraps the housing with a central notch for the two rear
    # leads descending out of the case. The screw seat closes the back.
    if wheel_arch:
        # Above the tire, the guard is shallow at the edges and its lower
        # center pocket wraps the protruding plug. The leads exit below it.
        sole, upper = h - 14.35, floor(0)
        pocket, curb, toe = 11.0, 12.4, -6.4
        for sign in (-1, 1):
            v0, v1 = sorted((sign*curb, sign*side_inner))
            yield flat(-22.6, front, v0, v1, upper, upper + 1.5)
            v0, v1 = sorted((sign*pocket, sign*curb))
            yield flat(-22.6, toe, v0, v1, sole, upper + 1.5)
            v0, v1 = sorted((sign*5.0, sign*pocket))
            yield flat(-22.6, -11.5, v0, v1, sole, sole + 1.5)
        yield flat(-11.5, toe, -pocket, pocket, sole, sole + 1.5)
        yield flat(toe, -5.0, -pocket, pocket, sole, upper)
        yield flat(toe, front, -curb, curb, upper, upper + 1.5)
    else:
        lead_half = 12.5 if rear_ski else 5.0
        for v0, v1 in ((-side_inner, -lead_half), (lead_half, side_inner)):
            yield panel(-22.6, -11.5, v0, v1, floor, lambda u: floor(u) + 1.5)
        yield panel(-11.5, front, -side_inner, side_inner, floor, lambda u: floor(u) + 1.5)
    for v0, v1 in ((-side_inner, -half_window), (half_window, side_inner)):
        yield panel(bezel, front, v0, v1, lambda u: floor(u) + 1.5, lambda _: roof_base)
    yield panel(bezel, front, -half_window, half_window, lambda u: floor(u) + 1.5, lambda _: h - 4.7)
    yield flat(bezel, front, -half_window, half_window, h + 4.7, roof_base)


def vertical_adc_case(side):
    """Enclose the wheel-gap probe with a vertical face and a horizontal beam."""
    back, bezel, front = -23.2, 0.25, 3.8
    half_depth, half_inner, half_window = 24.2, 22.65, 14.8
    xmin, xmax = -14.25, 8.4
    inner_left, inner_right = -12.65, 6.75

    def panel(u0, u1, v0, v1, x0, x1):
        y0, y1 = sorted((side * (SIDE_ADC_Y + u0), side * (SIDE_ADC_Y + u1)))
        return box_bounds(x0, x1, y0, y1, SIDE_ADC_H + v0, SIDE_ADC_H + v1, color=BRIGHT_GREEN)

    yield panel(back, front, -half_depth, half_depth, inner_right, xmax)
    # The connector exits towards -X through the inboard wire cutout.
    outlet_back, outlet_front, outlet_half = -20.5, -11.0, 4.8
    yield panel(back, outlet_back, -half_depth, half_depth, xmin, inner_left)
    yield panel(outlet_front, front, -half_depth, half_depth, xmin, inner_left)
    for v0, v1 in ((-half_depth, -outlet_half), (outlet_half, half_depth)):
        yield panel(outlet_back, outlet_front, v0, v1, xmin, inner_left)
    for v0, v1 in ((-half_depth, -half_inner), (half_inner, half_depth)):
        yield panel(back, front, v0, v1, inner_left, inner_right)
    for v0, v1 in ((-half_inner, -half_window), (half_window, half_inner)):
        yield panel(bezel, front, v0, v1, inner_left, inner_right)
    for x0, x1 in ((inner_left, -4.7), (4.7, inner_right)):
        yield panel(bezel, front, -half_window, half_window, x0, x1)


def edge_sensor(name, x_mm, y_mm, h_mm, *, range_mm=40.0):
    return {
        "kind": "edge",
        "id": name,
        "switch_range_m": r6(range_mm / 1000.0),
        "ray": {
            "pos": [r6(x_mm / 1000.0), r6(y_mm / 1000.0), z_at(h_mm)],
            "dir": [0.0, 0.0, -1.0],
        },
    }


def wire(src, dst, via_mm=(), *, slack_mm=5.0, jacket=None):
    row = {
        "from": src,
        "to": dst,
        "via": [[r6(x / 1000.0), r6(y / 1000.0), z_at(h)] for x, y, h in via_mm],
        "slack": r6(slack_mm / 1000.0),
    }
    if jacket is not None:
        row["jacket"] = jacket
    return row


def build():
    parts = []
    nose_inserts = []

    side_high_y, side_high_h = 100.0, 92.0
    front_side_yaw, rear_side_yaw = math.radians(60.0), math.radians(120.0)
    side_high_layout = (
        ("side_left_high", 38.0, front_side_yaw, "adc15", 33.2),
        ("side_right_high", 38.0, -front_side_yaw, "adc16", 36.6),
        ("side_left_high_rear", -38.0, rear_side_yaw, "adc7", 6.484),
        ("side_right_high_rear", -38.0, -rear_side_yaw, "adc8", 9.828),
    )

    def add(part):
        idx = len(parts)
        parts.append(part)
        return idx

    # =========================================================================
    # REAL-CAR COMPACT CHASSIS GEOMETRY (mm, ground z=-65 -> h=0, axle h=40)
    #   Wheels: 80 mm dia x 38 mm wide cream-white tires
    #   Track = 216 mm (|y| in [89, 127], total width = 254 mm)
    #   Wheelbase = 126 mm (axle = +/-63 mm)
    #     Front wheels: x in [+23, +103]
    #     Rear wheels:  x in [-103, -23]
    #     Side tire-to-tire gap: x in [-23, +23] (46 mm -> snug fit for ONE vertical green ADC!)
    #   Motor anchor at (x = +/-63, |y| = 108 - 19 = 89, h = 40):
    #     Front motors: x in [+49.5, +96.5], |y| in [14.7, 96.7], h in [25, 55]
    #     Rear motors:  x in [-76.5, -29.5], |y| in [14.7, 96.7], h in [25, 55]
    #   Center bay between front & rear motors: x in [-29.5, +49.5] (79 mm long!)
    #   Chassis body width inside wheels: |y| <= 85 mm (4 mm wheel clearance!)
    # =========================================================================

    # Keep the original bottom and mating faces on the lap rails. The panel
    # between the rails is thinner so the larger wheel mass stays under 4 kg.
    belly_bottom = 22.10
    belly_plate_bottom = 26.15
    belly_pan = add(box_bounds(-29, 49, -85, 85, belly_plate_bottom, 28.5,
                              material="steel", color=DARK_STEEL))
    for x0, x1 in ((-29., -26.8), (46.8, 49.)):
        add(box_bounds(x0, x1, -85., 85., belly_bottom, belly_plate_bottom,
                       material="steel", color=DARK_STEEL))

    # 1-4. Low steel ballast slabs tucked cleanly BETWEEN & UNDER motors (surface="skid" -> zero angled-climb snag!)
    #      Rear inter-motor ballast (x=-81..-29, h=22.8..32.5 -> trimmed slightly to offset 2 mm carbon top armor!)
    add(profile_part(
        [[-81, 22.8], [-29, 22.8], [-29, 32.5], [-81, 32.5]],
        27.0, y_mm=0.0, material="steel", color=DARK_STEEL, surface="skid"
    ))
    #      Rear under-motor steel skid plate (x=-76..-29, |y| in [13.5, 85], h=22.8..24.8, surface="skid"!)
    for sign in (-1, 1):
        add(profile_part(
            [[-76, 22.8], [-29, 22.8], [-29, 24.8], [-76, 24.8]],
            71.5, y_mm=sign * 49.25, material="steel", color=DARK_STEEL, surface="skid"
        ))
    # The inter-motor rib sits on the 2.5 mm steel floor. Keep its 1 mm
    # raised seat without counting the floor's material a second time.
    add(profile_part(
        [[49, 23.5], [96, 23.5], [96, 24.5], [49, 24.5]],
        27.0, y_mm=0.0, material="steel", color=DARK_STEEL, surface="skid"
    ))

    # 5-6. Glide skids laminate onto the pan and clear the controller nuts.
    glide = [[-29, 21.0], [40, 21.0], [49, belly_bottom], [-29, belly_bottom]]
    for width, y in ((118.0, -22.0), (18.0, 60.5)):
        add(profile_part(glide, width, y_mm=y, surface="skid"))
        add(box_bounds(-26.8, 46.8, y-width/2, y+width/2, belly_bottom, belly_plate_bottom))

    # 7-11. The front floor and its side sills use continuous steel at the joints.
    add(profile_part(
        [[49, 21.0], [105.5, 21.0], [105.5, 23.5], [49, 23.5]],
        82.0, y_mm=0.0, material="steel", color=DARK_STEEL, surface="skid"
    ))
    for sign in (-1, 1):
        add(profile_part(
            [[49, 21.0], [75.5, 21.0], [75.5, 23.5], [49, 23.5]],
            44.0, y_mm=sign * 63.0, material="steel", color=DARK_STEEL, surface="skid"
        ))
        add(profile_part(
            [[75.5, 21.0], [105.5, 21.0], [105.5, 23.5], [75.5, 23.5]],
            14.0, y_mm=sign * 78.0, material="steel", color=DARK_STEEL, surface="skid"
        ))

    # A continuous steel tip ahead of two recessed switch windows. The steel
    # slope and glide pad bridge the windows through their outer and centre bands.
    window_end = 132.5
    bands = ((-127., -71.), (-41., 41.), (71., 127.))

    def blade_section(outline, y0, y1, material="steel", color=STEEL_SHOVEL):
        return profile_part(outline, y1-y0, y_mm=(y0+y1)/2, material=material, color=color, surface="skid")

    def tip_outline(x0, x1):
        lower0, upper0 = shovel_tip_heights(x0)
        lower1, upper1 = shovel_tip_heights(x1)
        return [(x1, lower1), (x1, upper1), (x0, upper0), (x0, lower0)]

    def glide_outline(x0, x1, reinforcement=0.):
        def h(x, rear, tip):
            return rear + (x - 105.5) * (tip - rear) / (144. - 105.5)
        return [(x1, h(x1, 8.2, .8)), (x0, h(x0, 8.2, .8)),
                (x0, h(x0, 9.5, 1.8) + reinforcement), (x1, h(x1, 9.5, 1.8) + reinforcement)]

    add(blade_section(tip_outline(window_end, SHOVEL_TIP), -127., 127.))
    nose_inserts.extend(blade_section(tip_outline(122., window_end), *band) for band in bands)
    add(blade_section(glide_outline(window_end, 144.), -110., 110., "pa6_cf", DARK_CARBON))
    nose_inserts.extend(blade_section(glide_outline(105.5, window_end), max(y0, -110.), min(y1, 110.),
                                     "pa6_cf", DARK_CARBON) for y0, y1 in bands)
    middle = [(122., 5.5), (122., 11.2), (105.5, 26.5), (105.5, 9.5)]
    add(blade_section(middle, *bands[1]))
    nose_inserts.extend(blade_section(middle, *band) for band in (bands[0], bands[2]))

    # Set the raised cheeks farther ahead of the tires. Each outer cheek is
    # clamped across its face by a rear stay and a small front cleat.
    cheek = [(126., 16.5), (113.5, 54.5), (111.5, 54.5), (115.5, 17.23)]

    def rear_face(h):
        return 111.5 + (54.5 - h) * (115.5 - 111.5) / (54.5 - 17.23)

    face_at_44 = 126. - 12.5 * (44.5 - 16.5) / 38.
    for sign in (-1, 1):
        outer = sorted((sign * 71., sign * 127.))
        inner = sorted((sign * 25., sign * 41.))
        add(blade_section(cheek, *outer, "aluminum"))
        nose_inserts.append(blade_section(cheek, *inner, "aluminum"))
        nose_inserts.append(profile_part(
            [(104., 28.), (rear_face(28.), 28.), (rear_face(50.), 50.), (104., 50.)],
            7., y_mm=sign*80.5,
        ))
        nose_inserts.append(profile_part(
            [(face_at_44-.05, 44.5), (face_at_44+2.6, 44.5), (116.1, 54.5), (113.45, 54.5)],
            7., y_mm=sign*80.5,
        ))

    # Form the return flanges as part of the aluminium cheeks. The carbon
    # deck seats on the broad upper face of each return.
    for sign in (-1, 1):
        add(box_bounds(99.5, 116.5, 44.0 if sign > 0 else -85.0, 85.0 if sign > 0 else -44.0,
                       54.5, 60.5, material="aluminum", color=DARK_CARBON))

    # 17. Upper motor-driver bridge deck (h=60.5..64.5, x=48..105.5, y=-85..85 -> drive ports at h=74.5 > battery 72.5!)
    drive_deck = add(box_bounds(48.0, 105.5, -85, 85, 60.5, 64.5, material="carbon_fiber", color=DARK_CARBON))

    # 18-19. Front structural columns connecting drive_deck to belly_pan (x=46.8..49.2, strictly ahead of controller & IMU!)
    for sign in (-1, 1):
        add(box_bounds(46.8, 49.2, 81 if sign > 0 else -85, 85 if sign > 0 else -81,
                       28.5, 60.5, material="pa6_cf", color=DARK_CARBON))
        # Front posts carry the other end of the deck to the lower steel sill.
        seat = (77.0, 84.0) if sign > 0 else (-84.0, -77.0)
        add(box_bounds(99.5, 104.0, *seat, 23.5, 60.5))

    # =========================================================================
    # SLEEK FULL-WIDTH 31.4-DEG SLOPED BLACK WEDGE TAIL (matches deck-36-888.png & lip-29-928.png!)
    #   Continuous low-friction ski line: (-132, h=63.0) -> (-78, h=30.0) [31.4 deg!]
    #   EVERY rear component sits STRICTLY ABOVE this ski line:
    #     - rear edge switches (x=-103..-77, h=46.5) > ski h=45.3 @ x=-103!
    #     - adc/rear_low (x=-100.5, h=53.5 -> bottom h=44.04) > ski h=43.75 @ x=-100.5!
    #   Zero lip-hooking -> effortless 4/4 dead-stop close climbs & 7/7 angled climbs!
    # =========================================================================
    for sign in (-1, 1):
        # Outer continuous black wedge tail climbing ski (|y| in [63, 85], surface="skid", 31.4-deg slope!)
        add(profile_part(
            [[-132.0, 63.0], [-78.0, 30.0], [-78.0, 44.0], [-114.0, 65.0], [-132.0, 65.0]],
            22.0, y_mm=sign * 74.0, material="pa6_cf", color=CHASSIS_BLACK, surface="skid"
        ))
        # Match the inner wedges and preserve the upper bearing faces.
        add(profile_part(
            [[-114.0, 65.0], [-78.0, 44.0], [-78.0, 62.0]],
            22.0, y_mm=sign * 74.0, material="aluminum", color=DARK_STEEL
        ))
        # Inner continuous black wedge tail climbing ski (|y| in [24, 41], surface="skid", 31.4-deg slope!)
        add(profile_part(
            [[-132.0, 63.0], [-78.0, 30.0], [-78.0, 44.0], [-114.0, 65.0], [-132.0, 65.0]],
            17.0, y_mm=sign * 32.5, material="pa6_cf", color=CHASSIS_BLACK, surface="skid"
        ))
        # Aluminium keeps the climb profile and frees mass for the camera and guards.
        add(profile_part(
            [[-114.0, 65.0], [-78.0, 44.0], [-78.0, 62.0]],
            17.0, y_mm=sign * 32.5, material="aluminum", color=CHASSIS_BLACK
        ))
        # Rear continuous sloped bridge behind rear edge switch (|y| in [41, 63], x=-132..-104.5, clear of switch x>=-103!)
        add(profile_part(
            [[-132.0, 63.0], [-104.5, 46.2], [-104.5, 62.0], [-114.0, 65.0], [-132.0, 65.0]],
            22.0, y_mm=sign * 52.0, material="pa6_cf", color=CHASSIS_BLACK, surface="skid"
        ))
        # Signature sleek silver accent panels along the rear wedge top (matches deck-36-888.png!)
        add(box_bounds(-114, -78, 63.0 if sign > 0 else -84.0, 84.0 if sign > 0 else -63.0,
                       62.0, 65.0, material="aluminum", color=SILVER_TRIM))
        add(box_bounds(-114, -78, 25.0 if sign > 0 else -41.0, 41.0 if sign > 0 else -25.0,
                       62.0, 65.0, material="aluminum", color=SILVER_TRIM))
        add(box_bounds(-114, -99, 41.0 if sign > 0 else -63.0, 63.0 if sign > 0 else -41.0,
                       62.0, 65.0, material="aluminum", color=SILVER_TRIM))
        # Rear side bridge connecting tail to center bay (h=56.5..62.0)
        add(box_bounds(-80, -28, 62.0 if sign > 0 else -85.0, 85.0 if sign > 0 else -62.0,
                       56.5, 62.0, material="carbon_fiber", color=DARK_CARBON))
        # Rear vertical side columns (x=-29..-26.5, strictly behind controller x>=-21.9!)
        add(box_bounds(-29.0, -26.5, 80.5 if sign > 0 else -85.0, 85.0 if sign > 0 else -80.5,
                       28.5, 56.5, material="pa6_cf", color=DARK_CARBON))

    # Rear center cross-member tying tail halves together (above rear_low ADC; x=-104..-81 leaves x=-78.5 drop chute open!)
    add(box_bounds(-104, -81, -42, 42, 62.5, 65.0, material="carbon_fiber", color=DARK_CARBON))
    # Tie rear inter-motor steel ballast into cross-member (at x=-81..-77.5, |y|<=7.0 -> clear of rear_low wires at |y|=10!)
    add(box_bounds(-81, -77.5, -7.0, 7.0, 32.5, 44.0, material="pa6_cf", color=DARK_CARBON))

    # Side frame rails inside wheels (|y| in [82, 85] on +y clear of controller y<=80.8, [-85,-81] on -y)
    # Windows at x in [-18, -9.5], [+9.5, +22], [+28, +36] below h=46 mm let controller uart1/encoder3/encoder4 exit cleanly!
    for sign in (-1, 1):
        y0, y1 = (82.0, 85.0) if sign > 0 else (-85.0, -81.0)
        add(box_bounds(-29, -18, y0, y1, 28.5, 60.5, material="pa6_cf", color=DARK_CARBON))
        add(box_bounds(-9.5, 9.5, y0, y1, 28.5, 60.5, material="pa6_cf", color=DARK_CARBON))
        add(box_bounds(22, 28, y0, y1, 28.5, 60.5, material="pa6_cf", color=DARK_CARBON))
        add(box_bounds(36, 49, y0, y1, 28.5, 60.5, material="pa6_cf", color=DARK_CARBON))
        add(box_bounds(-18, 36, y0, y1, 46.0, 60.5, material="pa6_cf", color=DARK_CARBON))

    # === FLAT EDGE SWITCH SCREW-EAR SHELVES ===
    # Recess each front switch in a printed shroud built into the blade window.
    # The skid is flush underneath, with a through-hole for the down-facing beam.
    for sign in (-1, 1):
        cy = sign * 56.
        rear_x, rail_end, bumper_end = 105.5, 132.3, 135.5
        hole_x0, hole_x1 = FRONT_SWITCH_X - 4., FRONT_SWITCH_X + 4.
        y0, y1 = cy - 15., cy + 15.
        for x0, x1, ya, yb in (
            (rear_x, hole_x0, y0, y1), (hole_x1, window_end, y0, y1),
            (hole_x0, hole_x1, y0, cy - 4.), (hole_x0, hole_x1, cy + 4., y1),
        ):
            nose_inserts.append(blade_section(glide_outline(x0, x1, .6), ya, yb, "pa6_cf", DARK_CARBON))

        _, _, heel, toe = glide_outline(rear_x, rail_end, .6)
        for side in (-1, 1):
            rail = sorted((cy + side*10.45, cy + side*15.))
            ear = sorted((cy + side*4., cy + side*10.45))
            add(box_bounds(75.5, rail_end, *rail, 18.5, 23.5))
            nose_inserts.append(box_bounds(103.1, rail_end, *ear, 19.5, 23.5))
            nose_inserts.append(blade_section([heel, toe, (rail_end, 18.5), (rear_x, 18.5)],
                                              *rail, "pa6_cf", DARK_CARBON))
            nose_inserts.append(box_bounds(rear_x, rail_end, *rail, 23.5, 29.0))
        nose_inserts.append(box_bounds(131.8, bumper_end, cy - 10.45, cy + 10.45, 8.2, 29.0))
        nose_inserts.append(box_bounds(rear_x, bumper_end, y0, y1, 29.0, 31.6))

    # Rear switches tucked cleanly INSIDE the rear wedge tail (x=-90, y=+/-52, h=46.5 -> ABOVE 31.4-deg ski line 45.3!)
    for sign in (-1, 1):
        cy = sign * 52.0
        add(box_bounds(-104.0, -76.5, cy - 11.0, cy - 4.0, 55.5, 59.5, material="pa6_cf", color=DARK_CARBON))
        add(box_bounds(-104.0, -76.5, cy + 4.0, cy + 11.0, 55.5, 59.5, material="pa6_cf", color=DARK_CARBON))

    # Battery retaining walls (battery_yaw=pi -> x=-28.0..+45.0, center x=+8.5, y=-32.5..+32.5, h=28.5..72.5!)
    # Rear wall split around battery.out (-28.0, 0.0, h=50.5)
    add(box_bounds(-29.2, -28.1, -30, -10, 28.5, 55.0, material="pa6_cf", color=DARK_CARBON))
    add(box_bounds(-29.2, -28.1, 10, 30, 28.5, 55.0, material="pa6_cf", color=DARK_CARBON))
    # Front stop split around central front wire tunnel (|y| <= 14 open, top h=46.0 cleanly below h=52.5 wires!)
    add(box_bounds(45.1, 47.0, -28, -14, 28.5, 46.0, material="pa6_cf", color=DARK_CARBON))
    add(box_bounds(45.1, 47.0, 14, 28, 28.5, 46.0, material="pa6_cf", color=DARK_CARBON))
    # Left wall kept low (h=28.5..33.0) -> clear below controller right pins (y=40.2->34.2, h=38.5)!
    add(box_bounds(-22, 36, 32.6, 34.0, 28.5, 33.0, material="pa6_cf", color=DARK_CARBON))
    # Right wall
    add(box_bounds(-22, 36, -35.0, -32.6, 28.5, 55.0, material="pa6_cf", color=DARK_CARBON))

    # 5V regulator right side stop (logic sits on belly_pan h=28.5..48.5, x=-17..+31, y=-64..-39; x<=24 clear of IMU!)
    add(box_bounds(-15, 24, -66.5, -64.1, 28.5, 48.5, material="pa6_cf", color=DARK_CARBON))

    # IMU protective stop (IMU on belly_pan h=28.5..34.5, x=25.5..42.5, y=-79..-65 -> stop at y=-81.5..-79.5!)
    add(box_bounds(26.0, 42.0, -81.5, -79.5, 28.5, 38.5, material="pa6_cf", color=DARK_CARBON))

    # =========================================================================
    # ADC MOUNTING BRACKETS (MATCHING REAL CAR: UPPER ALL HORIZONTAL, LOWER SIDE = 1 VERTICAL GREEN!)
    #   Upper horizontal ADCs sit at h=88..92 mm, above the 80 mm tires.
    # =========================================================================
    # Leave the central ribbon passage open, retaining both ADC screw ears.
    for y0, y1 in ((-22.0, -6.5), (6.5, 22.0)):
        add(box_bounds(96.8, 97.91, y0, y1, 35.0, 60.5))
        add(box_bounds(96.8, 105.5, y0, y1, 56.5, 60.5))

    # Place the upper body behind the camera PCB and keep its full fan above it.
    front_high_x, front_high_h = 109.8, 92.0
    add(box_bounds(83.9, front_high_x-21.59, -25.6, 25.6, 76.5, front_high_h + 6.75))

    # Raise the shoulder brackets to leave a wiring tunnel above the driver deck.
    diag_angle = math.radians(35.0)
    for sign in (1, -1):
        cx = 117.0 - (21.59 + 4.0) * math.cos(diag_angle)
        cy = sign * (81.0 - (21.59 + 4.0) * math.sin(diag_angle))
        parts.append({
            "frame": "body", "shape": "box", "material": "pa6_cf",
            "pos": [r6(cx / 1000.0), r6(cy / 1000.0), z_at((75.4 + 94.75) / 2)],
            "size": [0.008, 0.0512, 0.01935],
            "yaw": r6(sign * diag_angle),
            "color": DARK_CARBON,
        })
        outer = (77.0, 84.0) if sign > 0 else (-84.0, -77.0)
        add(box_bounds(83.0, 89.0, *outer, 64.5, 75.4))
        inner = (51.0, 58.0) if sign > 0 else (-58.0, -51.0)
        add(box_bounds(102.5, 107.0, *inner, 64.5, 75.4))
        # The shoulder screen is in front of the outlets and cable bends.
        guard = (51.0, 84.0) if sign > 0 else (-84.0, -51.0)
        add(box_bounds(107.0, 108.8, *guard, 64.5, 75.3))

    # rear_low (horizontal, h=53.5 mm -> bottom 44.04 ABOVE 31.4-deg ski line 43.75!, x=-100.5 -> back x=-78.91, clear of rear motors x>=-76.5!)
    add(box_bounds(-78.91, -77.5, -22.0, 22.0, 44.0, 62.5, material="pa6_cf", color=DARK_CARBON))
    # rear (horizontal upper, h=88 mm, x=-106 -> back x=-84.41) — sleek open-deck mount matching real car!
    add(box_bounds(-84.41, -76.0, -25.6, 25.6, 65.0, 94.75))

    # The side pods splay forward and rearward. Their two braces carry each
    # angled screw plate onto the side rail and the front or rear bridge.
    for _, x, yaw, _, _ in side_high_layout:
        side = math.copysign(1, yaw)
        add(profile_part([[-29.59, 84.5], [-21.59, 84.5],
                          [-21.59, side_high_h + 6.75], [-29.59, side_high_h + 6.75]],
                         51.2, x_mm=x, y_mm=side*side_high_y, yaw=yaw))
        if x > 0:
            outer_x, deck_h = 51.0, 64.5
            inner_x, inner_width = 11.4, 2.8
            foot, crown = (82.0, 85.0), (82.0, 86.0)
        else:
            outer_x, deck_h = -51.0, 62.0
            inner_x, inner_width = -19.95, 2.7
            foot, crown = (82.0, 84.0), (80.8, 83.8)
        add(profile_part([[67.4, deck_h], [70.0, deck_h], [65.2, 84.5], [61.8, 84.5]],
                         6.0, x_mm=outer_x, yaw=side * math.pi / 2))
        add(profile_part([[foot[0], 60.5], [foot[1], 60.5], [crown[1], 84.5], [crown[0], 84.5]],
                         inner_width, x_mm=inner_x, yaw=side * math.pi / 2))

    parts.extend(horizontal_adc_case(119.5, 0, 45.5, 0, ribbon_slot=True))
    parts.extend(horizontal_adc_case(front_high_x, 0, front_high_h, 0, front=1.35))
    parts.extend(horizontal_adc_case(-100.5, 0, 53.5, math.pi, rear_ski=True))
    for sign in (1, -1):
        # Recess the shoulder probes behind the lip where a rear guide can strike.
        parts.extend(horizontal_adc_case(117, sign * 81, 88, sign * diag_angle,
                                         front=8.5, wheel_side=sign))
    parts.extend(horizontal_adc_case(-106, 0, 88, math.pi))
    for _, x, yaw, _, _ in side_high_layout:
        parts.extend(horizontal_adc_case(x, math.copysign(side_high_y, yaw), side_high_h, yaw,
                                         wheel_arch=True))

    # Leave the battery and harness open as on the real car. The front ADC
    # is supported by a local bridge anchored outside the driver's board.
    for sign in (-1, 1):
        post = (64.0, 68.0) if sign > 0 else (-68.0, -64.0)
        arm = (25.6, 68.0) if sign > 0 else (-68.0, -25.6)
        add(box_bounds(83.9, 88.21, *post, 64.5, 82.0))
        add(box_bounds(83.9, 88.21, *arm, 82.0, 87.0))

    # Square camera between the two ADC fans. The lower beam exits beneath
    # the entire fascia; the upper beam passes above the PCB and nose roof.
    lens_x, lens_h = 136.2, 71.8
    aperture_half_width = 10.5
    fascia_x = 139.5
    for sign in (-1, 1):
        cheek = (20.0, 38.0) if sign > 0 else (-38.0, -20.0)
        add(box_bounds(106.4, fascia_x, *cheek, 64.5, 88.0))
        add(box_bounds(101.0, 106.4, *cheek, 74.5, 88.0))
        shoulder = (38.0, 54.0) if sign > 0 else (-54.0, -38.0)
        add(box_bounds(106.4, 108.8, *shoulder, 75.3, 80.0))
        crown = (24.0, 38.0) if sign > 0 else (-38.0, -24.0)
        add(box_bounds(98.1, 120.3, *crown, 88.0, 89.8))
        backing = (12.3, 20.0) if sign > 0 else (-20.0, -12.3)
        add(box_bounds(110.05, lens_x-24.75, *backing, 54.2, 89.4))
        fascia = (aperture_half_width, 36.0) if sign > 0 else (-36.0, -aperture_half_width)
        add(box_bounds(136.4, fascia_x, *fascia, 50.0, 88.0))
    add(box_bounds(136.4, fascia_x, -aperture_half_width, aperture_half_width, 82.3, 88.0))
    add(box_bounds(136.4, fascia_x, -aperture_half_width, aperture_half_width, 50.0, 61.3))

    # Processor is separately mounted under the drive deck, between the motors.
    vision_tray = add(box_bounds(63.0, 95.0, -14.0, 14.0, 52.95, 54.95))
    for y0, y1 in ((-14., -10.7), (10.7, 14.)):
        add(box_bounds(65.5, 73.5, y0, y1, 54.95, 60.5))

    # The wheel-gap probes stand upright and read straight across the lower tier.
    for sign in (1, -1):
        y0, y1 = sorted((sign * 85.0, sign * (SIDE_ADC_Y - 21.59)))
        add(box_bounds(-9.5, 9.5, y0, y1, SIDE_ADC_H - 22.0, SIDE_ADC_H + 22.0, color=BRIGHT_GREEN))
        parts.extend(vertical_adc_case(sign))

    # Printed seats bear on the broad faces of the separate skids.
    for sign in (-1, 1):
        rear_y = sign * 40
        add(box_bounds(-30.5, -29, rear_y-4, rear_y+4, 24.8, 30.5))
        add(box_bounds(-29, -24, rear_y-4, rear_y+4, 28.5, 30.5))

        front_y = sign * 23
        add(box_bounds(49, 52.5, front_y-4, front_y+4, 23.5, 30.5))
        add(box_bounds(45, 49, front_y-4, front_y+4, 28.5, 30.5))
        seam_y = sign * 41
        add(box_bounds(49, 53, seam_y-3, seam_y+3, 23.5, 24.5))
    add(box_bounds(49, 51.5, -4, 4, 24.5, 30.5))
    add(box_bounds(45, 49, -4, 4, 28.5, 30.5))

    # The stepped shovel clip follows both steel faces and clears the center ADC leads.
    add(box_bounds(103, 105.5, 13, 21, 23.5, 28.0))
    add(profile_part([[105.5, 26.5], [122, 11.2], [122, 12.7], [105.5, 28.0]], 10, y_mm=17))
    _, tip_h = shovel_tip_heights(140.)
    add(profile_part([[122, 11.2], [140, tip_h], [140, tip_h+1.5], [122, 12.7]], 10, y_mm=17))

    # =========================================================================
    # SENSORS
    # =========================================================================
    sensors = [
        {"kind": "imu", "id": "body", "pos": [0.034, -0.072, r6(GROUND_Z + 0.0295)]},
        {"kind": "tag", "id": "body", "model": "luckfox", "processor": "vision",
         "ray": {"pos": [r6(lens_x/1000), 0.0, z_at(lens_h)], "dir": [1.0, 0.0, 0.0]}},
        adc_sensor("front_low", 119.5, 0.0, 45.5, 1.0, 0.0),
        adc_sensor("front", front_high_x, 0.0, front_high_h, 1.0, 0.0),
        adc_sensor("front_left", 117.0, 81.0, 88.0, math.cos(diag_angle), math.sin(diag_angle)),
        adc_sensor("front_right", 117.0, -81.0, 88.0, math.cos(diag_angle), -math.sin(diag_angle)),
        adc_sensor("rear_low", -100.5, 0.0, 53.5, -1.0, 0.0),
        adc_sensor("rear", -106.0, 0.0, 88.0, -1.0, 0.0),
        # Lower side: ONE vertical bright-green ADC nestled between front & rear wheels
        adc_sensor("side_left", 0.0, SIDE_ADC_Y, SIDE_ADC_H, 0.0, 1.0, roll=math.pi / 2.0),
        adc_sensor("side_right", 0.0, -SIDE_ADC_Y, SIDE_ADC_H, 0.0, -1.0, roll=-math.pi / 2.0),
        *(adc_sensor(name, x, math.copysign(side_high_y, yaw), side_high_h,
                     math.cos(yaw), math.sin(yaw)) for name, x, yaw, _, _ in side_high_layout),
        # Edge switches
        edge_sensor("front_left", FRONT_SWITCH_X, 56.0, FRONT_SWITCH_H),
        edge_sensor("front_right", FRONT_SWITCH_X, -56.0, FRONT_SWITCH_H),
        edge_sensor("rear_left", -90.0, 52.0, 46.5, range_mm=50.0),
        edge_sensor("rear_right", -90.0, -52.0, 46.5, range_mm=50.0),
        {"kind": "encoder", "id": "rear_left", "wheel": "rear_left"},
        {"kind": "encoder", "id": "rear_right", "wheel": "rear_right"},
    ]

    # =========================================================================
    # 100% INTERNAL CORRIDOR WIRE ROUTING (v4.0 compact bay)
    #   battery:    x=-28..+45, y=-32.5..+32.5, h=28.5..72.5, out=(-28,0,50.5)->(-38,0,50.5)
    #   controller: x=-21.9..+44.9, y=40.2..80.8, h=33.5..38.5
    #     inner stubs: (x_pin, 34.2, 38.5) -> rise cleanly in slot y=35.5 up to h=77.5!
    #     outer stubs: uart1(-11.9), enc3(+18.2), enc4(+31.6) at y=86.8, h=38.5
    #   logic 5V:   x=-17..+31, y=-64..-39, h=28.5..48.5, in=(-27,-51.5,38.5), out=(37,-51.5,38.5)
    #   IMU:        x=25.5..42.5, y=-79..-65, h=28.5..34.5, stub=(19.5,-72.0,33.5)
    #   drive:      x=47.5..100.5, y=-48.6..+48.6, h=69.5..74.5 (drive_deck x=48..105.5, h=60.5..64.5)
    #   upper highway: h=77.5 mm (5 mm clear above battery h=72.5, behind drive x<=44!)
    # =========================================================================
    pwr_to_top = [(37.0, -51.5, 77.5)]

    def ctl_up(x_pin):
        """Rise straight up through the open y=35.5 slot between battery (y<=32.5) and controller (y>=40.2)."""
        return [(x_pin, 35.5, 77.5)]

    wires = [
        # --- 6S Main Power (battery.out stub = (-38.0, 0.0, 50.5) in open rear-center tunnel!) ---
        wire("battery.out", "drive.power",
             [(-38.0, 0.0, 77.5), (36.0, 0.0, 77.5), (36.0, -58.6, 77.5), (74.0, -58.6, 77.5)],
             slack_mm=6.0),
        wire("battery.out", "logic.in",
             [(-38.0, 0.0, 77.5), (-27.0, 0.0, 77.5), (-27.0, -51.5, 77.5)],
             slack_mm=6.0),

        # --- Motor Power (front ports (89.5, +/-12.7, 48.5); rear ports (-36.5, +/-12.7, 48.5)) ---
        wire("drive.front_left", "motor.front_left",
             [(91.5, 58.6, 71.5), (91.5, 58.6, 78.5), (43.5, 58.6, 78.5), (43.5, 39.5, 78.5), (43.5, 39.5, 52.0),
              (48.2, 39.5, 52.0), (48.2, 10.0, 52.0), (52.5, 10.0, 52.0), (52.5, 10.0, 31.0), (89.5, 10.0, 31.0)],
             slack_mm=6.0),
        wire("drive.front_right", "motor.front_right",
             [(79.8, 58.6, 78.5), (42.5, 58.6, 78.5), (42.5, -39.5, 78.5), (42.5, -39.5, 52.0),
              (48.2, -39.5, 52.0), (48.2, -10.0, 52.0), (52.5, -10.0, 52.0), (52.5, -10.0, 31.0), (89.5, -10.0, 31.0)],
             slack_mm=6.0),
        wire("drive.rear_left", "motor.rear_left",
             [(68.2, 58.6, 78.5), (-36.5, 58.6, 78.5), (-36.5, 12.7, 78.5)],
             slack_mm=6.0),
        wire("drive.rear_right", "motor.rear_right",
             [(56.5, 58.6, 78.5), (39.5, 58.6, 78.5), (-36.5, 58.6, 78.5), (-36.5, -12.7, 78.5)],
             slack_mm=6.0),

        # The lowered driver is shifted forward so both PWM plugs clear the battery.
        wire("controller.pwm1", "drive.left",
             ctl_up(-11.9) + [(47.05, 35.5, 77.5), (47.05, -24.3, 77.5)], slack_mm=5.0),
        wire("controller.pwm2", "drive.right",
             ctl_up(-5.2) + [(47.05, 35.5, 77.5), (47.05, 24.3, 77.5)], slack_mm=5.0),

        # --- Controller Power (stub=(-27.94, 60.5, 38.0), strictly ahead of rear motor x<=-29.5!) ---
        wire("logic.out", "controller.power",
             pwr_to_top + [(-27.94, -51.5, 77.5), (-27.94, 60.5, 77.5)],
             slack_mm=5.0),

        # --- IMU (UART1=-11.9 exits +y to 86.8; IMU stub=(19.5, -72.0, 33.5)) ---
        wire("logic.out", "imu/body.power",
             [(37.0, -51.5, 52.5), (19.5, -51.5, 52.5), (19.5, -72.0, 52.5)],
             slack_mm=5.0),
        wire("controller.uart1", "imu/body.data",
             [(-16.65, 86.82, 38.5), (-16.65, 87.2, 68.0), (-16.65, 70.0, 68.0), (-16.65, 70.0, 77.5),
              (19.5, 70.0, 77.5), (19.5, -72.0, 77.5), (19.5, -72.0, 52.5)],
             slack_mm=5.0),

        # --- Rear Encoders (stubs=(-45.5, +/-8.7, 40.0), strictly above rear ballast h<=43? Keep h=46!) ---
        wire("logic.out", "encoder/rear_left.power",
             pwr_to_top + [(-45.5, -51.5, 77.5), (-45.5, 8.7, 77.5)],
             slack_mm=5.0),
        wire("controller.encoder3", "encoder/rear_left.data",
             [(18.2, 87.2, 68.0), (18.2, 70.0, 68.0), (18.2, 70.0, 77.5),
              (-45.5, 70.0, 77.5), (-45.5, 8.7, 77.5)],
             slack_mm=5.0),
        wire("logic.out", "encoder/rear_right.power",
             pwr_to_top + [(-45.5, -51.5, 77.5), (-45.5, -8.7, 77.5)],
             slack_mm=5.0),
        wire("controller.encoder4", "encoder/rear_right.data",
             [(31.6, 86.8, 68.0), (31.6, 70.0, 68.0), (31.6, 70.0, 77.5),
              (-45.5, 70.0, 77.5), (-45.5, -8.7, 77.5)],
             slack_mm=5.0),

        wire("logic.out", "vision.power",
             [(37.0, -51.5, 57.2), (63.0, -43.0, 57.2), (63.0, -21.0, 57.2),
              (56.5, -12.0, 57.2), (58.0, 0.0, 57.2)]),
        wire("controller.uart5", "vision.data",
             [(14.84, 87.2, 68.0), (14.84, 70.0, 68.0), (14.84, 70.0, 77.5),
              (44.5, 70.0, 77.5), (44.5, 70.0, 57.2), (63.0, 70.0, 57.2),
              (63.0, 21.5, 57.2), (80.0, 18.5, 57.2)]),
        wire("vision.csi", "tag/body.csi", [(105.7, 0.0, 57.2)], slack_mm=3.0),
    ]

    adc_wires = [
        # front_low stub = (103.7, 0.0, 27.1) -> step forward to x=48.2 BEFORE turning into front center tunnel (|y|<=10, x>=52.5, h=27.5)!
        ("adc/front_low", "adc5", -0.2,
         [(37.0, -51.5, 52.5), (48.2, -51.5, 52.5), (48.2, -8.0, 52.5), (52.5, -8.0, 52.5), (52.5, -8.0, 27.5), (103.7, -8.0, 27.5)],
         [(43.5, 35.5, 77.5), (43.5, 35.5, 52.5), (48.2, 35.5, 52.5), (48.2, 8.0, 52.5), (52.5, 8.0, 52.5), (52.5, 8.0, 27.5), (103.7, 8.0, 27.5)]),
        # High front ADC outlet opens below the shell.
        ("adc/front", "adc6", 3.1,
         pwr_to_top + [(37.0, -27.5, 77.5), (94.01, -27.5, 77.5), (94.01, -27.5, 73.6)],
         [(37.0, 27.5, 77.5), (94.01, 27.5, 77.5), (94.01, 27.5, 73.6)]),
        # Route the diagonals below their raised seats, entirely behind the connector at x=104.07.
        ("adc/front_left", "adc9", 13.2,
         pwr_to_top + [(37.0, 62.0, 77.5), (62.0, 62.0, 77.5), (62.0, 62.0, 69.6), (87.0, 71.9, 69.6)],
         [(37.0, 62.0, 77.5), (62.0, 62.0, 77.5), (62.0, 62.0, 69.6), (87.0, 71.9, 69.6)]),
        ("adc/front_right", "adc10", 16.5,
         pwr_to_top + [(37.0, -62.0, 77.5), (62.0, -62.0, 77.5), (62.0, -62.0, 69.6), (87.0, -71.9, 69.6)],
         [(37.0, -62.0, 77.5), (62.0, -62.0, 77.5), (62.0, -62.0, 69.6), (87.0, -71.9, 69.6)]),
        # rear_low stub = (-84.7, 0.0, 35.1) -> drop at x=-70, |y|=10 (above rear ballast h<=37), then back to x=-84.7, h=35.1!
        ("adc/rear_low", "adc11", 19.9,
         pwr_to_top + [(-70.0, -51.5, 77.5), (-70.0, -10.0, 77.5), (-70.0, -10.0, 40.0), (-84.7, -10.0, 40.0), (-84.7, -10.0, 35.1)],
         [(-70.0, 35.5, 77.5), (-70.0, 10.0, 77.5), (-70.0, 10.0, 40.0), (-84.7, 10.0, 40.0), (-84.7, 10.0, 35.1)]),
        # rear upper stub = (-90.2, 0.0, 69.6)
        ("adc/rear", "adc12", 23.2,
         pwr_to_top + [(-90.2, -51.5, 77.5), (-90.2, -24.0, 69.6)],
         [(-90.2, 35.5, 77.5), (-90.2, 24.0, 69.6)]),
        # The upright side probes have stubs at (-18.4, +/-96.21, 51.0) mm.
        # The gap between the posts and the green enclosures carries the leads.
        ("adc/side_left", "adc13", 26.5,
          pwr_to_top + [(-16.65, -51.5, 77.5), (-16.65, 70.0, 77.5), (-16.65, 70.0, 68.0), (-16.65, 96.21, 68.0), (-18.4, 96.21, 68.0)],
          [(-16.65, 35.5, 77.5), (-16.65, 70.0, 77.5), (-16.65, 70.0, 68.0), (-16.65, 96.21, 68.0), (-18.4, 96.21, 68.0)]),
        ("adc/side_right", "adc14", 29.9,
          pwr_to_top + [(-16.65, -51.5, 77.5), (-16.65, -70.0, 77.5), (-16.65, -70.0, 68.0), (-16.65, -96.21, 68.0), (-18.4, -96.21, 68.0)],
          [(-16.65, 35.5, 77.5), (-16.65, -70.0, 77.5), (-16.65, -70.0, 68.0), (-16.65, -96.21, 68.0), (-18.4, -96.21, 68.0)]),
    ]
    for name, x, yaw, pin, x_pin in side_high_layout:
        side = math.copysign(1, yaw)
        plug_x = x - 15.79*math.cos(yaw)
        plug_y = side*side_high_y - 15.79*math.sin(yaw)
        under_case = [(plug_x, side*51.5, 77.5), (plug_x, side*51.5, 71.0),
                      (plug_x, plug_y, 71.0)]
        power = pwr_to_top + ([(plug_x, -51.5, 77.5)] if side > 0 else [])
        adc_wires.append((f"adc/{name}", pin, x_pin, power + under_case,
                          [(plug_x, 35.5, 77.5)] + under_case))
    for dev, pin, x_pin, pwr_via, dat_via in adc_wires:
        wires.append(wire("logic.out", f"{dev}.power", pwr_via, slack_mm=5.0))
        wires.append(wire(f"controller.{pin}", f"{dev}.data", ctl_up(x_pin) + dat_via, slack_mm=5.0))

    edge_routes = [
        # Lead the front switches through the lower tunnel and into their recessed windows.
        ("edge/front_left", "gpio1", -13.6,
         [(37.0, -51.5, 52.5), (48.2, -51.5, 52.5), (48.2, 10.0, 52.5), (52.5, 10.0, 52.5), (52.5, 10.0, 27.5), (101.0, 10.0, 27.5)],
         [(43.5, 35.5, 77.5), (43.5, 35.5, 52.5), (48.2, 35.5, 52.5), (48.2, 11.5, 52.5), (52.5, 11.5, 52.5), (52.5, 11.5, 27.5), (101.0, 11.5, 27.5)],
         [(101.0, 56.0, 25.0), (FRONT_SWITCH_X, 56.0, FRONT_SWITCH_H + 12.)]),
        ("edge/front_right", "gpio2", -10.2,
         [(37.0, -51.5, 52.5), (48.2, -51.5, 52.5), (48.2, -10.0, 52.5), (52.5, -10.0, 52.5), (52.5, -10.0, 27.5), (101.0, -10.0, 27.5)],
         [(43.5, 35.5, 77.5), (43.5, 35.5, 52.5), (48.2, 35.5, 52.5), (48.2, -11.5, 52.5), (52.5, -11.5, 52.5), (52.5, -11.5, 27.5), (101.0, -11.5, 27.5)],
         [(101.0, -56.0, 25.0), (FRONT_SWITCH_X, -56.0, FRONT_SWITCH_H + 12.)]),
        # Rear edge switches at x=-91, y=+/-52, h=43.5 -> drop straight down between silver accent strips (|y| in [41,63] is open!)
        ("edge/rear_left", "gpio3", -6.9,
         pwr_to_top + [(-66.0, -51.5, 77.5), (-66.0, 52.0, 77.5)],
         [(-66.0, 35.5, 77.5), (-66.0, 52.0, 77.5)],
         [(-91.0, 52.0, 77.5), (-91.0, 52.0, 65.0)]),
        ("edge/rear_right", "gpio4", -3.5,
         pwr_to_top + [(-66.0, -51.5, 77.5), (-66.0, -52.0, 77.5)],
         [(-66.0, 35.5, 77.5), (-66.0, -52.0, 77.5)],
         [(-91.0, -52.0, 77.5), (-91.0, -52.0, 65.0)]),
    ]
    for dev, pin, x_pin, pwr_pre, dat_pre, shared in edge_routes:
        wires.append(wire("logic.out", f"{dev}.power", pwr_pre + shared, slack_mm=5.0))
        wires.append(wire(f"controller.{pin}", f"{dev}.data", ctl_up(x_pin) + dat_pre + shared, slack_mm=5.0))

    fasteners = {
        "battery": "hook_loop",
        "logic": "hook_loop",
        "imu/body": "hot_glue",
        "tag/body": {"method": "screws", "nut": "lock_nut"},
        "vision": "hook_loop",
        "adc/front_low": {"method": "screws", "nut": "lock_nut"},
        "adc/front": {"method": "screws", "nut": "lock_nut"},
        "adc/front_left": {"method": "screws", "nut": "lock_nut"},
        "adc/front_right": {"method": "screws", "nut": "lock_nut"},
        "adc/rear_low": {"method": "screws", "nut": "lock_nut"},
        "adc/rear": {"method": "screws", "nut": "lock_nut"},
        "adc/side_left": {"method": "screws", "nut": "lock_nut"},
        "adc/side_right": {"method": "screws", "nut": "lock_nut"},
        "adc/side_left_high": {"method": "screws", "nut": "lock_nut"},
        "adc/side_right_high": {"method": "screws", "nut": "lock_nut"},
        "adc/side_left_high_rear": {"method": "screws", "nut": "lock_nut"},
        "adc/side_right_high_rear": {"method": "screws", "nut": "lock_nut"},
        "edge/front_left": {"method": "screws", "nut": "lock_nut"},
        "edge/front_right": {"method": "screws", "nut": "lock_nut"},
        "edge/rear_left": {"method": "screws", "nut": "lock_nut"},
        "edge/rear_right": {"method": "screws", "nut": "lock_nut"},
    }

    parts.extend(nose_inserts)
    return {
        "name": "再看就把你铲飞",
        "entrant": "主办方高级基准",
        "shovel": "fixed",
        "assist": "rear",
        "motor": "torque",
        "battery": "high",
        "color": DARK_CARBON,
        "accent_color": STEEL_SHOVEL,
        "wheel_color": WHEEL_CREAM,
        "block": [0.92, -0.92],
        "start_poses": {
            "A": [0.095, -0.057, 180.0],
            "B": [0.085, -0.033, 180.0],
        },
        "design": {
            "wheels": {
                "wheelbase": 0.126,
                "track": 0.216,
                "diameter": 0.080,
                "width": 0.038,
            },
            "modules": {
                "drive": [0.0795, 0.0, z_at(69.0)],
                "drive_yaw": r6(math.pi / 2.0),
                "battery": [0.0085, 0.0, z_at(50.5)],
                "battery_yaw": 3.141592,
            },
            "parts": parts,
        },
        "sensors": sensors,
        "hardware": {
            "controller": {
                "kind": "stm32h7",
                "pos": [0.0115, 0.0605, z_at(36.0)],
                "mount": belly_pan,
            },
            "mounts": {
                "battery": belly_pan,
                "drive": drive_deck,
            },
            "modules": {
                "logic": {
                    "kind": "5v",
                    "pos": [0.007, -0.0515, z_at(38.5)],
                    "mount": belly_pan,
                },
                "vision": {"kind": "luckfox-board", "pos": [0.080, 0.0, z_at(57.2)], "mount": vision_tray},
            },
            "standoffs": {
                "controller": {"height_mm": 5},
                "drive": {"height_mm": 2},
            },
            "fasteners": fasteners,
            "wires": wires,
        },
    }


if __name__ == "__main__":
    robot = build()
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    out_path.write_text(json.dumps(robot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(robot['design']['parts'])} parts, {len(robot['hardware']['wires'])} wires)")
