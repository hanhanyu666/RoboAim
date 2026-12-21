"""Standard through-bolted nylon board mounts. All geometry is in metres."""
from dataclasses import dataclass
import math

from .design import Part, vertical_span
from .inspection import report


MIN_HEIGHT_MM, MAX_HEIGHT_MM = 2, 100
POST_RADIUS = .00275
NUT_RADIUS = .003
# Standard hole pitches in the board's local axes. The power monitor uses the arena adapter.
PITCH = {"motor_driver": (.06895, .04425), "stm32h7": (.06138, .03556),
         "pdb": (.064, .019), "pdb-dual": (.064, .019), "power": (.021, .012)}
# On the distribution board the four bores cross the PCB below the terminal blocks.
# Values are (seat height above the lowest component, thickness through each bore).
PCB_SEATS = dict.fromkeys(("pdb", "pdb-dual"), (.001, .0016))


@dataclass(frozen=True)
class BoardMount:
    support: int
    first_part: int
    height_mm: int
    holes: tuple


def build_mounts(requests, design, boards, *, issues=None):
    if not isinstance(requests, dict):
        report(issues, "hardware.standoffs must map board IDs to mounting options")
        return {}, ()
    result, parts = {}, []
    for name, request in requests.items():
        try:
            mount, fittings = build_board_mount(name, request, design, boards, len(design.parts)+len(parts))
        except ValueError as error:
            report(issues, str(error))
            continue
        result[name] = mount
        parts.extend(fittings)
    return result, tuple(parts)


def build_board_mount(name, request, design, boards, first):
    if name not in boards:
        raise ValueError(f"{name}: nylon standoffs require a supported board")
    kind, pos, size, yaw, declared = boards[name]
    if not isinstance(request, dict) or request.keys() - {"height_mm", "support"}:
        raise ValueError(f"{name}: specify height_mm and optionally support")
    height = request.get("height_mm")
    if type(height) is not int or not MIN_HEIGHT_MM <= height <= MAX_HEIGHT_MM:
        raise ValueError(f"{name}: nylon standoff height_mm must be an integer from {MIN_HEIGHT_MM} to {MAX_HEIGHT_MM}")
    index = request.get("support", declared)
    if (type(index) is not int or not 0 <= index < len(design.parts)
            or design.parts[index].frame != "body" or (declared is not None and index != declared)):
        raise ValueError(f"{name}: select the board's chassis mounting part as support")
    supports = tuple(design.parts[i] for i in design.mounting_parts(index))

    def supported_span(x, y):
        return next((span for part in supports if (span := vertical_span(part, x, y)) is not None), None)

    seat_offset, board_thickness = PCB_SEATS.get(kind, (0., size[2]))
    bottom = pos[2]-size[2]/2+seat_offset
    c, s = math.cos(yaw), math.sin(yaw)
    holes, parts = [], []
    for sx, sy in ((-1,-1),(-1,1),(1,-1),(1,1)):
        u, v = sx*PITCH[kind][0]/2, sy*PITCH[kind][1]/2
        x, y = pos[0]+c*u-s*v, pos[1]+s*u+c*v
        seat = supported_span(x, y)
        for a in range(0,360,30):
            angle = math.radians(a)
            edge = supported_span(x+NUT_RADIUS*math.cos(angle), y+NUT_RADIUS*math.sin(angle))
            if (not seat or not edge or abs(edge[0]-seat[0]) > .0001
                    or abs(edge[1]+height/1000-bottom) > .0001):
                raise ValueError(f"{name}: standoff hole lacks a flat seat or correct {height} mm gap at ({x:.4f}, {y:.4f})")
        holes.append((x,y,bottom))
        for material, radius, length, z in (
                ("nylon", POST_RADIUS, height/1000, bottom-height/2000),
                ("steel", .00255, .0015, bottom+board_thickness+.00075),
                ("steel", NUT_RADIUS, .0024, seat[0]-.0012)):
            parts.append(Part("body",material,"cylinder",(x,y,z),(radius,length)))
    return BoardMount(index, first, height, tuple(holes)), parts
