"""Build the measured Starship layout using public entrant parts and fittings.

Dimensions below are in mm in the axle-midpoint coordinate system. This is a
fixed-blade entry. The CAD presets are used only as measurement inputs here.
"""

import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from arena import reference_2026 as cad
from arena.hardware import PDB_PIN_PITCH, PDB_TAP_COUNT


HERE = Path(__file__).resolve().parent
CARBON = "#2c3032"
BLUE = "#245ba5"
BRACKET = "#4b758a"
TEAL = "#6bdbed"
BLADE = "#7a8f99"
REGULATOR_CASE = "#e3e6e8"
REGULATOR_LIFT = 2.25
BOTTOM_SEAT = -45.
IMU_UNDERSIDE = cad.IMU_POS[2] * 1000 - 1.


def metres(values):
    return [round(float(value) * .001, 11) for value in values]


def hull(points):
    """Return the convex outline of a section, dropping collinear CAD points."""
    points = sorted(set((round(x, 5), round(z, 5)) for x, z in points))

    def half(order):
        result = []
        for x, z in order:
            while len(result) >= 2:
                (ax, az), (bx, bz) = result[-2:]
                if (bx-ax)*(z-az)-(bz-az)*(x-ax) > .00001:
                    break
                result.pop()
            result.append((x, z))
        return result[:-1]

    return half(points) + half(reversed(points))


def clip_x(points, limit, keep_left):
    clipped = []
    for (x, z), (next_x, next_z) in zip(points, points[1:] + points[:1]):
        inside = x <= limit if keep_left else x >= limit
        next_inside = next_x <= limit if keep_left else next_x >= limit
        if inside:
            clipped.append((x, z))
        if inside != next_inside:
            clipped.append((limit, z + (next_z-z)*(limit-x)/(next_x-x)))
    return hull(clipped)


def panel_sections(outside, openings, axis):
    """Split a measured flat profile into convex strips around its through openings."""
    contours = (outside, *openings)
    sections = sorted({point[axis] for loop in contours for point in loop})
    spans = []
    for loop in contours:
        for a, b in zip(loop, (*loop[1:], loop[0])):
            along_a, along_b = a[axis], b[axis]
            if along_a == along_b:
                continue
            across = 1 - axis
            slope = (b[across] - a[across]) / (along_b - along_a)
            spans.append((min(along_a, along_b), max(along_a, along_b),
                          slope, a[across] - along_a * slope))
    for start, end in zip(sections, sections[1:]):
        mid = (start + end) / 2
        edges = [(m, c) for a, b, m, c in spans if a < mid < b]
        edges.sort(key=lambda edge: edge[0]*mid + edge[1])
        for lower, upper in zip(edges[::2], edges[1::2], strict=True):
            points = [(x, m*x+c) for x, (m, c) in ((start, lower), (end, lower), (end, upper), (start, upper))]
            yield [(y, x) for x, y in points] if axis else points


class Chassis:
    def __init__(self):
        self.parts = []
        self.labels = []

    def add(self, label, shape, pos, size, *, material="pa6_cf", color=BLUE, **options):
        self.labels.append(label)
        self.parts.append({"frame": "body", "shape": shape, "material": material,
                           "pos": metres(pos), "size": metres(size), "color": color, **options})
        return len(self.parts) - 1

    def box(self, label, x, y, z, *, material="pa6_cf", color=BLUE):
        spans = (x, y, z)
        return self.add(label, "box", [sum(span)/2 for span in spans],
                        [hi-lo for lo, hi in spans], material=material, color=color)

    def section(self, label, xz, band, *, x=0., y=0., yaw=0., material="pa6_cf", color=BLUE,
                skid=False):
        lateral = sum(band)/2
        options = {"outline": [metres(point) for point in hull(xz)]}
        if yaw:
            options["yaw"] = yaw
        if skid:
            options["surface"] = "skid"
        return self.add(label, "profile", (x-lateral*math.sin(yaw), y+lateral*math.cos(yaw), 0.),
                        [band[1]-band[0]], material=material, color=color, **options)

    def horizontal(self, label, xy, z, *, color=BLUE):
        return self.add(label, "profile", (0., 0., sum(z)/2), (z[1]-z[0],),
                        axis="z", color=color, outline=[metres(point) for point in hull(xy)])



def join_equal_sections(c):
    """Merge touching identical extrusions before referencing their neighbors."""
    groups = {}
    for i, (part, label) in enumerate(zip(c.parts, c.labels)):
        if label not in ("shovel CAD upper", "front guard CAD shell") or "yaw" in part:
            continue
        x, y, z = part["pos"]
        width = part["size"][0]
        key = (label, x, z, part["material"], part["color"], part.get("surface"),
               tuple(map(tuple, part["outline"])))
        groups.setdefault(key, []).append((y-width/2, y+width/2, i))
    removed = set()
    for spans in groups.values():
        (low, high, index), *following = sorted(spans)
        for left, right, other in following:
            if abs(high-left) > 1.e-10:
                low, high, index = left, right, other
                continue
            high = right
            c.parts[index]["pos"][1] = round((low+high)/2, 11)
            c.parts[index]["size"][0] = round(high-low, 11)
            removed.add(other)
    c.parts = [part for i, part in enumerate(c.parts) if i not in removed]
    c.labels = [label for i, label in enumerate(c.labels) if i not in removed]


def deck_parts(c):
    # Partition the measured CAD perimeters and through-openings into convex
    # XY sections. Small fastener bores use the standard mounting check.
    stock = json.loads((HERE / "plate_profiles_mm.json").read_text(encoding="utf-8"))
    starts = {}
    for layer in ("lower", "middle", "upper"):
        plate = stock[layer]
        bottom, top = plate["z_mm"]
        starts[layer] = len(c.parts)
        # The underside of the bottom plate continues the tail skid over the lip.
        underside = {"surface": "skid"} if layer == "lower" else {}
        for outline in plate["parts"]:
            c.add(f"{layer} carbon plate", "profile", (0., 0., (bottom+top)/2), (top-bottom,),
                  material="carbon_fiber", color=CARBON, plate=layer, axis="z",
                  outline=[metres(point) for point in outline], **underside)
    middle_bottom, middle_top = stock["middle"]["z_mm"]
    upper_bottom, upper_top = stock["upper"]["z_mm"]

    for sign in (-1, 1):
        for x, y in ((-68.499, 73.), (85.502, 76.749)):
            c.add("upper deck pillar", "cylinder", (x, sign*y, (middle_top+upper_bottom)/2),
                  (5., upper_bottom-middle_top), material="aluminum", color=TEAL)
        for x in (-76.999, 50.001):
            # Keep a full-width seat over each heel; slim the internal crown
            # to offset the measured battery mass.
            y = tuple(sorted((sign*61.4, sign*71.6)))
            heel = tuple(sorted((sign*62.999, sign*69.999)))
            c.box("motor cradle crown", (x, x+47.), y, (-10., middle_bottom), color="#666666")
            c.horizontal("motor cradle heel", ((x, heel[0]), (x+13.159, heel[0]),
                                                 (x+13.159, heel[1]), (x, heel[1])),
                         (-40.005, -10.), color="#666666")
    return starts["lower"], starts["middle"], starts["upper"], upper_top


def shovel_parts(c):
    stock = json.loads((HERE / "shovel_profiles_mm.json").read_text(encoding="utf-8"))
    nose_bevel, apron_bevel = 127.03, 115.
    # Trace the lower lip's measured outer face and relieve the underside.
    # The continuous tip starts ahead of both optical pockets and meets the
    # tapered shoulders at their measured CAD offsets.
    lip_split = 128.8
    toe_x, ground = 153.469, -58.4
    bevel_start = 139.096
    leading_face = ((lip_split, -53.509), (bevel_start, -53.509), (141.4, -54.946),
                    (144.2, -56.302), (147.2, -57.338), (toe_x, ground))

    def underside(x):
        return -56.71 + (ground + 56.71) * (x - 93.993) / (toe_x - 93.993)

    for (a, za), (b, zb) in zip(leading_face, leading_face[1:]):
        c.section("full-width shovel edge", [(a, underside(a)), (b, underside(b)), (b, zb), (a, za)],
                  (-nose_bevel, nose_bevel), color=BLADE, skid=True)
    lip = [(93.993, -56.71), (lip_split, underside(lip_split)), (lip_split, -53.509),
           (97.002, -53.509), (93.993, -55.8)]
    # The lower scoop is a moulded shell, with a flat flange behind its
    # sloping edge. The CAD collision model uses a solid envelope here.
    lower = [(52.01, -53.5), (lip_split, -53.5), (lip_split, -51.5), (52.01, -51.5)]
    c.section("shovel lower · full curved apron",
              [(lip_split, -53.5), (139.096, -53.5), (137.40, -52.10), (135.20, -50.10),
               (133.60, -48.30), (131.10, -46.077), (129.446, -45.003), (lip_split, -45.003)],
              (-apron_bevel, apron_bevel), color=BLADE)
    for name, section, outer, material in (("shovel nose", lip, nose_bevel, "pa6_cf"),
                                            ("shovel lower", lower, apron_bevel, "pa6_cf")):
        skid = name == "shovel nose"
        central = section if skid else clip_x(section, 65., keep_left=False)
        c.section(name + " · centre", central, (-86., 86.), material=material, color=BLADE, skid=skid)
        if not skid:
            for band in ((-75., -66.), (66., 75.)):
                c.section("shovel lower leading tabs", clip_x(section, 65., keep_left=True), band, color=BLADE)
        for sign in (-1, 1):
            outside = tuple(sorted((sign*113.6, sign*outer)))
            pocket = tuple(sorted((sign*92.5, sign*113.6)))
            outer_section = clip_x(section, 94.0, keep_left=False)
            c.section(name + " · shoulder", outer_section, tuple(sorted((sign*86., sign*92.5))),
                      material=material, color=BLADE, skid=skid)
            wing = outer_section if skid else [(96.99, -53.5), (lip_split, -53.5),
                                              (lip_split, -45.003), (96.99, -45.003)]
            c.section(name + " · wing", wing, outside, material=material, color=BLADE, skid=skid)
            c.section(name + " · pocket rear", clip_x(outer_section, 102.0, keep_left=True), pocket,
                      material=material, color=BLADE, skid=skid)
    for band in ((-75., -61.), (-8., 8.), (61., 75.)):
        c.box("shovel-to-bottom flange", (69., 97.), band, (-51.5, BOTTOM_SEAT), color=BRACKET)
    shovel_upper_curve(c, stock["upper"])
    for side in (-1, 1):
        for left, right in ((32., 35.), (75., 79.)):
            c.box("shovel brace foot", (117., 126.9), tuple(sorted((side*left, side*right))),
                  (-51.5, -45.003), color=BLADE)

        y = side * 103.02
        support = (y-10, y-1.2)
        for x in (105.53, 125.33):
            c.box("black switch screw ear", (x-3, x+3), support, (-47.45, -46.1), color=BRACKET)
        c.box("black switch pocket leg aft", (99., 102.), (y-10., y-5.9),
              (-53.5, -46.1), color=BRACKET)
        for x in (105.53, 125.33):
            c.box("black switch recessed pocket rim", (x-3., x+3.), (y-11.5, y+11.5),
                  (-46.1, -45.003), color=BLADE)
        c.box("wire recess lid", (113.5, lip_split), tuple(sorted((side*70., side*91.52))),
              (-46.1, -45.003), color=BLADE)
    # The side bevels run in YZ. Their forward corners share a bevel plane above
    # the continuous thin leading flange, leaving both switch pockets open.
    for key, sections in (("apron", stock["apron"]), ("nose", stock["nose"][:2])):
        for section in sections:
            lo, hi = section["x_mm"]
            for side in (-1, 1):
                yz = [(side*y, z) for y, z in section["outline"]]
                c.section(f"shovel {key} continuous side bevel", yz, (-hi, -lo), color=BLADE,
                          yaw=math.pi/2, skid=key == "nose")
    shovel_toe_corners(c, bevel_start, toe_x, nose_bevel, ground)


def shovel_toe_corners(c, x, tip, y, bottom):
    outer = 145.
    flange_top, shoulder_top = -58.28, -53.509
    rise = shoulder_top - flange_top
    along_slope, across_slope = rise / 9.5, rise / (outer - y)
    slope = math.hypot(along_slope, across_slope)
    yaw = math.atan2(across_slope, along_slope)
    end = rise / slope
    tangent = math.tan(yaw)
    low, high = -end*tangent, end/tangent
    boundaries = (low, low*2/3, low/3, 0., high/4, high/2, high*3/4, high)
    flange = [(x, bottom), (tip, bottom), (150.7, flange_top), (x, flange_top)]
    for side in (-1, 1):
        c.section("shovel outer leading flange", flange, tuple(sorted((side*y, side*outer))),
                  color=BLADE, skid=True)
        for a, b in zip(boundaries, boundaries[1:]):
            start = -b/tangent if b <= 0. else a*tangent
            outline = [(start, flange_top), (end, flange_top), (start, shoulder_top-slope*start)]
            c.section("shovel mitered corner", outline, tuple(sorted((side*a, side*b))),
                      x=x, y=side*y, yaw=side*yaw, color=BLADE, skid=True)


def shovel_upper_curve(c, stock):
    # The original XZ cross-sections include the upper frame and the walls of
    # its rounded windows. Relieve only the hidden deck and cable interfaces.
    for span in stock:
        lo, hi = span["band_mm"]
        back = 98.72 if 73.7 <= lo < 81.8 else 96.998
        bands = ((-hi, hi),) if lo == 0. else ((-hi, -lo), (lo, hi))
        for band in bands:
            for polygon in span["parts"]:
                outline = clip_x(hull(polygon), back, keep_left=False)
                if len(outline) >= 3:
                    c.section("shovel CAD upper", outline, band, color=BLADE)


def rear_parts(c):
    stock = json.loads((HERE / "rear_profiles_mm.json").read_text(encoding="utf-8"))
    for name, label, color, skid in (
            ("skid", "rear climbing skid", BLADE, True),
            ("wing", "tail wing", BLUE, False)):
        for sample in stock[name]:
            lo, hi = sample["band_mm"]
            bands = ((lo, hi), (-hi, -lo)) if lo > 0 else ((lo, hi),)
            for band in bands:
                for outline in sample["parts"]:
                    c.section(label, outline, band, color=color, skid=skid)
    wing_supports(c, stock["wing_support"][0])


def wing_supports(c, web):
    lo, hi = web["band_mm"]
    # One continuous radiused foot per CAD support. The bolt bores are already
    # accounted for by the mounted assembly and need no separate cutouts here.
    foot = [(48.972, 6.), (49.10, 6.66), (49.40, 7.30), (50.3, 8.),
            (78.429, 8.), (79.329, 7.30), (79.629, 6.66), (79.757, 6.)]
    for side in (-1, 1):
        c.section("tail wing support foot", [(side*y, z) for y, z in foot], (84.058, 124.095),
                  yaw=math.pi/2, color=TEAL)
        for polygon in web["parts"]:
            above_foot = [(x, z) for z, x in clip_x([(z, x) for x, z in polygon], 8., keep_left=False)]
            if len(above_foot) >= 3:
                c.section("tail wing support web", above_foot, tuple(sorted((side*lo, side*hi))), color=TEAL)


def upper_guards(c):
    stock = json.loads((HERE / "guard_profiles_mm.json").read_text(encoding="utf-8"))
    # Preserve the molded bearing feet and visible CAD faces. The wide
    # section behind the armor is hollow, with a continuous swept foot.
    folds = [
        [(105.855,29.798), (117.5,29.798), (117.5,33.44), (105.855,33.44)],
        [(117.5,29.798), (126.2,26.746), (126.2,30.), (117.5,33.44)],
        [(126.2,26.746), (131.,30.34), (131.,34.2), (126.2,30.)],
        [(131.,30.34), (135.6,38.95), (135.6,43.5), (131.,34.2)],
    ]
    for side in (-1., 1.):
        for cross in folds:
            c.section("side guard molded foot", [(side*y, z) for y,z in cross],
                      (-97.137,91.753), yaw=math.pi/2)
        for key, label in (("side_outer", "side guard CAD shell"), ("front_shell", "front guard CAD shell")):
            for span in stock[key]:
                a,b=span["band_mm"]
                band=tuple(sorted((side*a,side*b)))
                for outline in span["parts"]:
                    c.section(label, outline, band)


def optical_point(ray, axial, up):
    origin, forward = ray["pos"], ray["dir"]
    angle = math.atan2(forward[2], math.hypot(*forward[:2]))
    co, si = math.cos(angle), math.sin(angle)
    return axial*co-up*si, origin[2]*1000 + axial*si+up*co


def yellow_mount(c, ray):
    # Two open, tilted clamp jaws put both M18 nuts on the same shoulder.
    # Extrusion in the tangential direction leaves the threaded bore open.
    x, y, _ = (value*1000 for value in ray["pos"])
    yaw = math.atan2(ray["dir"][1], ray["dir"][0])
    section = [optical_point(ray, a, z) for a, z in ((-24.43, -9.), (-4.07, -9.),
                                                   (-4.07, 10.5), (-24.43, 10.5))]
    for band in ((-13.0, -8.9), (8.9, 13.0)):
        c.section("yellow switch angled nut seat", section, band, x=x, y=y, yaw=yaw, color=BLUE)
    for lower, upper in ((-11.45, -8.9), (8.9, 10.5)):
        contour = [optical_point(ray, a, z) for a, z in
                   ((-24.43, lower), (-4.07, lower), (-4.07, upper), (-24.43, upper))]
        c.section("yellow switch shoulder collar", contour, (-8.9, 8.9), x=x, y=y, yaw=yaw, color=BLUE)


def laser_mount(c, point, aim, vertical):
    if vertical:
        side_laser_mount(c, aim[1])
        return
    x, y, z = (v*1000 for v in point)
    yaw = math.atan2(aim[1], aim[0])
    datum = -2.2469
    gray = "#7f7f7f"

    def profile(label, points, tangent):
        c.section("6012M " + label, [(datum+a, z+h) for a,h in points], tangent, x=x, yaw=yaw, color=gray)

    def wall(label, axial, height, tangent):
        a, b = axial
        lo, hi = height
        profile(label, ((a,lo), (b,lo), (b,hi), (a,hi)), tangent)

    for band, lip in (((-23.5, -15.), -12.504), ((-15., 15.), -13.305), ((15., 23.5), -12.504)):
        tip = 12.375 - (lip+15.505)*.529
        profile("bevelled flange", ((-8.,-15.505), (12.375,-15.505), (tip,lip), (-8.,lip)), band)
    wall("PCB backing", (-8., -6.), (-13.305, 12.495), (-15., 15.))
    wall("lower jaw", (-6., -3.), (-13.305, -7.555), (-15., 15.))
    wall("upper jaw", (-6., -3.), (7.546, 12.495), (-15., 15.))
    wall("PCB end stop", (-6., -3.), (-7.555, 7.546), (10.55, 15.))
    for height in ((-7.555, -2.1), (2.1, 7.546)):
        wall("PCB connector stop", (-6., -3.), height, (-15., -10.55))
    # Recess the front lens behind the rim so a rising blade meets the jaw first.
    face_limit = 3.5 if aim[0] > 0 else 0.
    for height in ((-12.506, -4.555), (4.546, 12.495)):
        wall("optical face", (-3., face_limit), height, (-15., 15.))
    offset = y*aim[0]
    for band in ((-15., offset-4.65), (offset+4.65, 15.)):
        wall("optical rim", (-3., face_limit), (-4.555, 4.546), band)
    if aim[0] > 0:
        c.box("6012M lower deck seat", (93.5, 101.25), (-8., 8.), (-40.005, z-15.505), color=gray)


def side_laser_mount(c, sign):
    # The measured 6012M bracket bridges the deck tabs. Its tapered heel,
    # upright PCB pocket, and stepped optical cover are separate solids.
    gray = "#666666"
    bottom, top, pocket_top = -40.005, 3., -11.85

    def band(inner, outer):
        return tuple(sorted((inner*sign, outer*sign)))

    def seat(label, x, depth, z):
        return c.box("side 6012M " + label, x, band(*depth), z, color=gray)

    heel = [(-12.482, 90.063), (12.482, 90.063), (7.118, 102.517), (-7.118, 102.517)]
    c.horizontal("side 6012M tapered heel", [(x, y*sign) for x,y in heel], (bottom, pocket_top), color=gray)
    for side in (-1, 1):
        wall = [(3.99, 90.063), (12.482, 90.063), (7.118, 102.517), (3.99, 102.517)]
        c.horizontal("side 6012M wire notch cheek", [(x*side, y*sign) for x,y in wall],
                     (pocket_top, top), color=gray)
    seat("PCB backing", (-7.55, 7.55), (102.517, 104.517), (bottom, pocket_top))
    seat("pocket floor", (-7.55, 7.55), (104.517, 109.517), (bottom, -32.95))
    for x in ((-15.65, -7.55), (7.55, 15.65)):
        seat("pocket side", x, (102.517, 109.517), (bottom, top))
    for x in ((-7.55, -3.99), (3.99, 7.55)):
        seat("inner notch wall", x, (102.517, 109.517), (pocket_top, top))
    for x in ((-15.65, -5.), (5., 15.65)):
        seat("cover side", x, (109.517, 111.017), (-31., -15.))
    for x in ((-6.363, -5.), (5., 6.363)):
        seat("stepped optical lip", x, (106.517, 109.517), (-31., -15.))
    seat("lower cover", (-15.65, 15.65), (109.517, 111.017), (bottom, -31.))
    seat("upper cover", (-15.65, 15.65), (109.517, 111.017), (-15., top))


def lidar_and_camera(c):
    # The two side supports hang the STL-06NBJ from the cap, above its beam.
    for band in ((-38., -30.), (30., 38.)):
        for x in ((-33.75, -25.75), (17.8, 25.8)):
            c.box("lidar bracket rail", x, band, (29.798, 43.55), color=BRACKET)
    for band in ((-16.9, -11.3), (11.3, 16.9)):
        c.box("lidar screw seats", (-11., 22.5), band, (41.8, 43.55), color=BRACKET)
    c.box("lidar top fixing plate", (-33.75, 27.75), (-38., 38.), (43.55, 44.8),
          material="carbon_fiber", color=TEAL)

    # Machined size of the mast foot and seat, with the hollow tapered
    # support left open for wiring. The case bolts through the original two holes.
    for y, inset in (((-37.498, -35.5), 1.8), ((-35.5, 35.5), 0.), ((35.5, 37.5), 1.8)):
        c.box("camera mast foot", (-14.248+inset, 25.751-inset), y, (44.8, 47.797), color=TEAL)

    def window(rows):
        return [(-half, z) for z, half in rows] + [(half, z) for z, half in reversed(rows)]

    ladder = [(-22.5, 47.797), (22.5, 47.797), (10.001, 144.8), (-10.001, 144.8)]
    openings = (
        window([(52.802, 14.54), (54.57, 16.526), (64.802, 15.27)]),
        window([(69.802, 14.622), (89.801, 12.046)]),
        window([(94.803, 11.402), (113.05, 9.05), (114.799, 7.065)]),
        window([(119.798, 5.918), (122.8, 7.795), (137.8, 5.86), (139.801, 3.93)]),
    )
    for section in panel_sections(ladder, openings, axis=1):
        c.section("camera mast ladder", section, (-10.001, 10.001),
                  x=4.842, yaw=math.pi/2, color=TEAL)
    # The IMU in the CAD is glued to the side of the camera assembly.
    c.box("IMU saddle bridge", (-9., -5.159), (4.5, 8.3), (139., 141.8), color=BRACKET)
    c.box("IMU rear saddle post", (-9., -7.), (4.5, 7.), (141.8, IMU_UNDERSIDE-1.1), color=BRACKET)
    c.box("IMU glue saddle", (-9., 28.), (.25, 15.7), (IMU_UNDERSIDE-1.1, IMU_UNDERSIDE), color=BRACKET)


def positioned_ray(kind, name, pos, direction, **options):
    return {"kind": kind, "mount": "body", **({"id": name} if name else {}), **options,
            "ray": {"pos": [round(v, 8) for v in pos], "dir": list(direction)}}


def sensors_and_fittings(c):
    imu_pos = list(cad.IMU_POS)
    lidar = positioned_ray("lidar", None, cad.LIDAR_ORIGIN, (1., 0., 0.), orientation="inverted")
    camera = positioned_ray("tag", None, cad.CAMERA_ORIGIN, cad.CAMERA_AIM,
                            model="maixcam-pro", case="screw_base")
    sensors = [lidar, {"kind": "imu", "pos": imu_pos}, camera]
    screws = {"method": "screws", "nut": "lock_nut"}
    fasteners = {"lidar/body": screws, "imu/body": "hot_glue", "tag/body": screws}
    lidar_and_camera(c)
    for suffix, channel in (("fore_aft", ("front", "rear")), ("sides", ("left", "right"))):
        vertical = suffix == "sides"
        for name, (point, aim, _) in zip(channel, cad.RANGEFINDER_MOUNTS[suffix]):
            ray = positioned_ray("laser", name, point, aim)
            if vertical:
                ray["ray"]["roll"] = -math.pi/2
            sensors.append(ray)
            laser_mount(c, point, aim, vertical)
    for sign, side in ((1, "left"), (-1, "right")):
        name = f"front_{side}"
        x, y, z = cad.EDGE_OPENINGS["body"]
        sensors.append(positioned_ray("edge", name, (x, sign*y, z), (0., 0., -1.),
                                      switch_range_m=.04, lead_exit=side))
        fasteners[f"edge/{name}"] = screws
        face, direction = cad.FAR_PROBE_FACES[sign]
        lens = [p + .004*d for p, d in zip(face, direction)]
        far = positioned_ray("edge_yellow", name, lens, direction, switch_range_m=.15)
        sensors.append(far)
        yellow_mount(c, far["ray"])
        fasteners[f"edge_yellow/{name}"] = {"method": "locknuts", "front_mm": 1., "grip_mm": 20.5}
    return sensors, fasteners


# Waypoints in millimetres. The four motors drop through the aft deck
# slots, and the black photoelectric leads exit sideways under the blade.
# The yellow probe and camera harnesses follow the CAD at the fittings.
# The aft slot uses the existing rear support's shadow at scan height.
REAR_LEFT = [(-83.2, 45.6, 35.6), (-83.2, 45.6, 12.)]
REAR_RIGHT = [(x, -y, z) for x, y, z in REAR_LEFT]

# The four motor pairs and the 24 V output step into the space under
# the middle deck as soon as they enter through the rear.
POWER_REAR_RIGHT = [REAR_RIGHT[0], (-83.2, -45.6, 11.), (-62., -29.5, 11.), (-62., -29.5, -6.)]


def below_middle_deck(sign, lane, z):
    # Drop through the rear opening before running along the underside.
    return [(-52.5, sign*33., 11.), (-52.5, sign*33., z), (-37., sign*lane, z)]


def side_laser_lead(sign):
    return [*below_middle_deck(sign, 56.2, -5.),
            (32., sign*56.2, -5.), (32., sign*61., -3.5),
            (20., sign*79., -1.), (0., sign*83., -1.), (0., sign*100., 0.)]


def black_probe_lead(sign, y):
    # Clear the front motor housing and the shovel shoulder before turning out.
    return [*below_middle_deck(sign, 54., .5),
            (89., sign*54., .5), (96.25, sign*54., -19.),
            (97.85, sign*71., -19.), (97.85, sign*y, -19.),
            (97.85, sign*y, -46.5), (100, sign*y, -46.5),
            (108, sign*y, -48.7), (115, sign*70, -48.78), (112.2, sign*88.2, -48.78)]


ROUTES_MM = {
    "traction.in": [
        [-77.5, 71.21, 52], *REAR_LEFT, [-63, 45, 12], [-18, 64, 10], [-18, 64, -18],
    ],
    "drive.power": [
        [-23, -59, -12], [-27, -53, -6], [-61, -48, -6], *POWER_REAR_RIGHT[::-1], [-69, -74.535, 35.6], [44, -74.535, 35.6],
        [48, -74.535, 39.2],
    ],
    "distribution.in1": [[92, 74.75, 40], [94, 47, 44], [93, -28, 51], [78, -28, 64]],
    "distribution.in2": [
        [-36.8, -27, 38.798], [-36.4, -41, 47], [-20, -42, 52],
        [22, -41, 52], [44, -32, 61], [44, 30, 64],
    ],
    "logic.in": [[-77.5, 71.21, 53], [-76, 102, 43], [27, 102, 43], [27, 89, 43], [21, 84, 41], [21, 74.75, 40]],
    "logic33.in": [[-77.5, 71.21, 52], [-91, 47, 41], [-96, -27, 42], [-93, -27, 38.798]],
    "controller.power": [[42.5, 22, 60], [42.5, -41, 51]],
    "drive.logic": [
        [43, 20, 61.4], [40, 41.5, 54], [-74, 42, 52], [-94, 35, 52],
        [-94, -46, 51], [-90, -107, 48], [-55, -108, 46],
    ],
    "drive.left": [
        [96, -90, 35.6], [96, -107, 35.6], [15, -108, 36],
    ],
    "drive.right": [
        [96, -84, 35.6], [96, -109, 35.6], [-34, -109, 36],
    ],
    "motor.front_left": [
        [-70, -66, 36.5],
        *POWER_REAR_RIGHT, [-52.5, -36, -5.5], [-40, -50, -5],
        [-16, -52, -6.5], [44, -54, -6], [54, -51, -5], [55, 6, -5],
        [80, 10, -10],
    ],
    "motor.front_right": [
        [-70, -70, 36.5],
        *POWER_REAR_RIGHT, [-52.5, -36, -5.5], [-40, -50, -5],
        [-16, -52, -6.5], [44, -54, -6], [54, -51, -5], [80, -10, -10],
    ],
    "motor.rear_left": [
        [-70, -74, 36.5],
        *POWER_REAR_RIGHT, [-63, -21, -6], [-46, 8, -6.2],
    ],
    "motor.rear_right": [
        [-70, -84, 36.5],
        *POWER_REAR_RIGHT, [-63, -23, -6], [-46, -8, -6.2],
    ],
    "lidar/body.data": [
        [40, -40, 40], [30, -30, 40], [22.5, -25, 38.5], [-17.5, -20, 38.5],
        [-27, 0.9, 38.45],
    ],
    "lidar/body.power": [
        [80, 50, 40], [10, 40, 40], [-38, 12, 36],
    ],
    "tag/body.data": [
        [23, -23, 70], [20, 30, 100], [17.5, 42, 110], [32.827, 42, 171.713],
        [61.375, 42, 158.4],
    ],
    "imu/body.data": [
        [30, -50, 50], [-18, -42, 51], [-18, -12, 51], [-13, -11, 128], [-10, -2.3, 150],
        [0, -2.3, 160],
    ],
    "imu/body.power": [
        [54, 45, 62], [36, 44, 50], [-18, 42, 50], [-18, 13, 51], [-13, 11, 128],
        [-10, -2.3, 150], [0, -2.3, 160],
    ],
    "laser/front.data": [
        [30, -70, 50], [-60, -50, 50], *REAR_RIGHT,
        [-52.5, -33, 11], [-52.5, -33, -5], [-37, -55, -5], [61, -55, -5], [80, -30, -5],
        [94, -18, -4],
    ],
    "laser/front.power": [
        [80, 50, 40], [-40, 40, 40], [-70, 40, 40], *REAR_LEFT, [-52.5, 33, 11], [-52.5, 33, -5], [-37, 56.2, -5], [61, 56.2, -5], [82, 27, -5],
        [85, -30, -4], [87.5, -18, -4], [94, -18, -4],
    ],
    "laser/rear.data": [
        [30, -60, 50], [-60, -50, 50], *REAR_RIGHT,
        [-62, -31, 10], [-62, -31, -6], [-54, -21, -6], [-50, 10, -20], [-60, 20, -20],
    ],
    "laser/rear.power": [
        [80, 50, 40], [-40, 40, 40], [-70, 40, 40], *REAR_LEFT, [-62, 31, 10], [-62, 31, -6], [-54, 21, -6],
    ],
    "laser/left.data": [
        [30, -50, 50], [10, -40, 40], [-20, -20, 40], *REAR_LEFT, *side_laser_lead(1),
    ],
    "laser/left.power": [
        [80, 50, 40], [-40, 40, 40], [-70, 40, 40], *REAR_LEFT, *side_laser_lead(1),
    ],
    "laser/right.data": [
        [30, -50, 50], [-60, -50, 50], *REAR_RIGHT, *side_laser_lead(-1),
    ],
    "laser/right.power": [
        [80, 50, 40], [-40, 40, 40], [-70, 40, 40], *REAR_LEFT,
        [-77.5, -33, 12], *side_laser_lead(-1),
    ],
    "edge/front_left.power": [
        [90, 60, 40], [10, 40, 50], [-40, 40, 50], [-70, 40, 40],
        *REAR_LEFT, *black_probe_lead(1, 77.5),
    ],
    "edge/front_left.data": [
        [70, -80, 50], [50, -60, 50], [39, -49, 54], [30, -40, 40],
        [10, -40, 40], [-20, -20, 40], *REAR_LEFT, *black_probe_lead(1, 79.1),
    ],
    "edge/front_right.power": [
        [90, 60, 40], [10, 40, 50], [-40, 40, 50], [-70, 40, 40],
        *REAR_LEFT, [-77.5, -33, 12], *black_probe_lead(-1, 77.5),
    ],
    "edge/front_right.data": [
        [70, -80, 50], [-60, -50, 50], *REAR_RIGHT, *black_probe_lead(-1, 79.1),
    ],
    "edge_yellow/front_left.power": [
        [103, 38, 44], [113, 63, 53], [120, 87.5, 61], [115.306, 92.819, 108.005],
        [115.306, 108.819, 108.005],
    ],
    "edge_yellow/front_left.data": [
        [96, -58, 42], [112, 62, 50], [120, 87.5, 61], [115.306, 92.819, 108.005],
        [115.306, 108.819, 108.005],
    ],
    "edge_yellow/front_right.power": [
        [89, 45, 53], [103, -38, 44], [113, -63, 53], [120, -87.5, 61], [115.31, -92.844, 108.007],
        [115.31, -108.844, 108.007],
    ],
    "edge_yellow/front_right.data": [
        [96, -58, 42], [112, -62, 50], [120, -87.5, 61], [115.31, -92.844, 108.007],
        [115.31, -108.844, 108.007],
    ],
}


def harness():
    connections = [("battery.out", "traction.in"), ("traction.out", "drive.power"),
                   ("battery.out", "logic.in"), ("battery.out", "logic33.in"),
                   ("logic.out", "distribution.in1"), ("logic33.out", "distribution.in2"),
                   ("distribution.out2", "controller.power"), ("distribution.out2", "drive.logic"),
                   ("controller.pwm1", "drive.left"), ("controller.pwm2", "drive.right")]
    for wheel in ("front_left", "front_right", "rear_left", "rear_right"):
        connections.append((f"drive.{wheel}", f"motor.{wheel}"))
    for index, device in enumerate(("lidar/body", "tag/body", "imu/body", "laser/front", "laser/rear",
                                    "laser/left", "laser/right"), start=1):
        connections.append((f"controller.uart{index}", f"{device}.data"))
        if device != "tag/body":
            connections.append(("distribution.out2" if device == "imu/body" else "distribution.out1", f"{device}.power"))
    for index, device in enumerate(("edge/front_left", "edge/front_right", "edge_yellow/front_left",
                                    "edge_yellow/front_right"), start=1):
        connections.extend((("distribution.out1", f"{device}.power"), (f"controller.gpio{index}", f"{device}.data")))
    result = []
    bank1 = 0
    for source, target in connections:
        points = ROUTES_MM.get(target, ())
        if source == "distribution.out1":
            # Lift the individual connectors clear of the XT60 housings before
            # bending into the loom along the side of the board.
            y = 5.239 + (PDB_TAP_COUNT//2 - bank1)*PDB_PIN_PITCH*1000
            points = ((76., y, 61.4), *points)
            bank1 += 1
        result.append({"from": source, "to": target, "slack": .004,
                       **({"via": [metres(p) for p in points]} if points else {})})
    return result


def slotted_saddle(c, label, x, y, deck_top, seat_top, tape_x, hole_y, width, feet):
    def rectangle(xs, ys):
        return [(xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1])]

    thickness = 1.2 if width == 4.6 else 1.1
    neck, span = thickness+.6, width+.6
    bottom = deck_top + thickness+.15
    openings = [rectangle((tape_x-span/2, tape_x+span/2), (entry-neck/2, entry+neck/2))
                for entry in hole_y]
    mount = len(c.parts)
    for tile in panel_sections(rectangle(x, y), openings, 0):
        c.add(label+" slotted saddle", "profile", (0., 0., (bottom+seat_top)/2), (seat_top-bottom,),
              axis="z", plate=label+"-strap", color=CARBON, outline=[metres(p) for p in tile])
    for foot_x, foot_y in feet:
        c.box(label+" saddle foot", foot_x, foot_y, (deck_top, bottom), color=CARBON)
    return mount, {"mount": mount, "width_mm": width,
                   "holes": [{"pos": metres((tape_x, entry)), "size_mm": [neck, span]}
                             for entry in hole_y]}


def box_logic_regulator(c, x, y, base):
    # The end opening carries the two pairs of leads without cutting the case.
    thickness = 1.
    top = base + 20.
    inner_y = (y[0]+thickness, y[1]-thickness)
    for side in ((y[0], inner_y[0]), (inner_y[1], y[1])):
        c.box("3.3 V case side", x, side, (base, top-thickness), color=REGULATOR_CASE)
    inner_x = (x[0]+thickness, x[1]-thickness)
    for face in ((x[0], inner_x[0]), (inner_x[1], x[1])):
        c.box("3.3 V case end", face, inner_y, (base+13., top-thickness), color=REGULATOR_CASE)
    # The underside of the cover reaches the board beneath the tie.
    left, right = x
    return c.section("3.3 V case lid", [(left, top-thickness), (-69., base+14.), (-63., base+14.),
                                       (right, top-thickness), (right, top), (left, top)],
                     y, color=REGULATOR_CASE)


def build():
    c = Chassis()
    base, _, upper, top = deck_parts(c)
    shovel_parts(c)
    rear_parts(c)
    upper_guards(c)
    join_equal_sections(c)
    sensors, fasteners = sensors_and_fittings(c)
    battery = (-24.12, 71.21, 65.3)
    battery_seat, battery_tie = slotted_saddle(
        c, "battery", (-69.62, 21.38), (45.21, 97.21), top, 32.8, -25., (46.7, 95.7), 4.6,
        (((-69.62, -65.62), (49.21, 93.21)), ((16.7, 21.38), (49.21, 93.21))))
    for y in ((47.01, 49.21), (93.21, 95.41)):
        for x in ((-69.62, -28.), (-22., 21.38)):
            c.box("battery tray rail", x, y, (32.8, 51.8), color=CARBON)
    for x in ((-62.7, -60.62), (12.38, 16.7)):
        c.box("battery end stop", x, (49.21, 93.21), (32.8, 46.3), color=CARBON)
    logic_seat, logic_tie = slotted_saddle(
        c, "logic", (41., 74.), (57.8, 91.7), top, top+REGULATOR_LIFT, 56.31, (59.85, 89.65), 3.6,
        (((42., 46.), (62.25, 87.25)), ((69., 73.), (62.25, 87.25))))
    logic33_x, logic33_y = (-89., -41.), (-39.5, -14.5)
    logic33_seat, logic33_tie = slotted_saddle(
        c, "logic33", (-78., logic33_x[1]), (-44., -10.), top, top+REGULATOR_LIFT, -66., (-41.9, -12.1), 3.6,
        (((-72., -69.), (-43., -38.)), ((-53., -46.), (-43., -38.))))
    logic33_tie["cover"] = box_logic_regulator(c, logic33_x, logic33_y, top+REGULATOR_LIFT)
    held = {"traction": {"method": "screws", "nut": "lock_nut"}}
    held.update({name: {"method": "cable_tie", "loops": [tie]} for name, tie in
                 (("battery", battery_tie), ("logic", logic_tie), ("logic33", logic33_tie))})
    robot = {
        "name": "星河战舰 · 选手配置还原版", "entrant": "2026 实车基准队", "shovel": "fixed", "assist": "rear",
        "motor": "torque", "battery": "high", "color": "#394046", "accent_color": TEAL,
        "start_poses": {"A": [0., -.035, 180.], "B": [0., .035, 180.]}, "block": list(cad.BLOCK_PLACEMENT),
        "design": {"wheels": {"wheelbase": .127, "track": .2166, "diameter": .067, "width": .040},
                   "modules": {"drive": metres((-10.35, -74.535, top+12.5)), "drive_yaw": math.pi,
                               "battery": metres(battery), "battery_yaw": math.pi, "battery_roll": math.pi/2},
                   "parts": c.parts},
        "sensors": sensors,
        "hardware": {
            "controller": {"kind": "stm32h7", "pos": metres((72.062, -67.544, top+12.5)),
                           "yaw": math.pi/2, "mount": upper, "power_header": "left", "header_entry": "vertical"},
            "mounts": {"drive": upper, "battery": battery_seat},
            "modules": {"traction": {"kind": "24v", "pos": metres((10.8, 4.3572, -20.5)),
                                     "yaw": -math.pi/2, "mount": base},
                        "distribution": {"kind": "pdb-dual", "pos": metres((59.549, 5.239, top+18.3)),
                                         "yaw": math.pi/2, "mount": upper},
                        "logic": {"kind": "5v", "pos": metres((56.31, 74.75, top+REGULATOR_LIFT+10.)),
                                  "mount": logic_seat},
                        # The measured lidar plane is below the upper deck. Seat
                        # this regulator and both of its leads above that plane.
                        "logic33": {"kind": "3v3", "pos": metres((-65., -27., top+REGULATOR_LIFT+7.)),
                                    "mount": logic33_seat}},
            "standoffs": {"drive": {"height_mm": 10}, "controller": {"height_mm": 10},
                          "distribution": {"height_mm": 10}},
            "fasteners": held | fasteners, "wires": harness(),
        },
    }
    return robot, c.labels


if __name__ == "__main__":
    robot, _ = build()
    (HERE / "robot.json").write_text(json.dumps(robot, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
