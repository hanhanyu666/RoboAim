from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import math
import os
import pickle
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "disable")
import mujoco as mj
import numpy as np

from .catalog import PARTS, SENSORS, WHEEL_CHANNELS
from . import deke, reference_2025, reference_2026, reference_mounts, sensor_cad
from .cable_ties import fit_loop, rectangle
from .camera import add_cameras, add_tag_materials, camera_ids, tag_assets
from .contact_guard import ContactGuard, rebuild_constraints
from .contact_surfaces import ContactSurfaces, geom_ray
from .damage import Damage, add_debris, rotation_matrix
from .wire_load import WireContactHistory, WireRouteGeometry, jacket_closure, route_load
from .wire_tethers import WireTethers
from .retention import Fixture, captive_rectangular_mount, narrow_contact_axes, seating_faces, support_factor
from .design import (MATERIALS, MODULE_SIZE, bounds_of, check_stowed_box, component_bounds, footprint,
                     mounted_bounds, moved, profile_point)
from .inspection import BODY_AXES, STOWED_SIZE, check_envelope, report
from .referee_native import native_backend
from .standoffs import vertical_span
from .structural_joints import ConvexHull, contact_graph, reachable, section_axes, section_contact
from .power_supply import BMS_HOLD_SECONDS, HIGH_BATTERY, BatteryPack, DriveRail, OFF_RAIL, bms_window, pack_voltage
from .hardware import (ADC_M3_FITTINGS, ADC_SCREWS, BOARDS, LIDAR_SCREWS, LUCKFOX_CAMERA, LUCKFOX_SCREWS,
                       PRACTICE_CONTROLLER_POS, PRACTICE_CONTROLLER_SIZE, PRO_CAMERA_CASE_AXIS,
                       PRO_CAMERA_CASE_HOLES, PRO_CAMERA_SCREW_CASE, REGULATOR_24V_HOLES, board_sections,
                       camera_axes, length as wire_length, pcb_suffix, rangefinder_axes, route_points,
                       sensor_housings)


# Resolve wheel contacts at 1 ms while keeping sensor and control clocks in milliseconds.
DT = .001
STAGE = 1.2
WALL = 1.9
HEIGHT = .06
WALL_TIRE_FRICTION = .80
GUARD_TIRE_FRICTION = .40
SIDEWALL_FRICTION = .40
SIDEWALL_NORMAL_ALIGNMENT = math.sqrt(.5)
CONTACT_TIME = .012
CONTACT_SOLIMP = ".94 .99 .0005"
# A single rebound at the lip does not constitute a new climb.
CLIMB_SUPPORT_TICKS = round(.030 / DT)
AXLE = .077
STOW = 1.45
MOTOR_SPEED = {"endurance": 38., "torque": 62.}
SHOVEL_HINGE_X = .095
FIXED_BLADE = ((.091, -.034), (.147, -.052), (.145, -.043), (.095, .036), (.084, .028))
LIFT_BLADE = ((0, -.009), (.115, -.040), (.113, -.031), (.014, .012), (0, .012))
ASSIST = ((.078, -.050), (.100, -.050), (.148, .010), (.143, .022), (.079, -.037))
# Wheel centres and the lower envelope of the 2026 rear skid, measured from the SolidWorks assembly.
DEKE_AXLE = .0635
DEKE_TRACK = .1083
# The three pieces of the fixed shovel have different widths and lower faces.
# Coordinates come from the 2026 SolidWorks assembly in the chassis frame.
DEKE_BLADE_PROFILES = (
    (.290, .30, ((.09399, -.0585), (.15347, -.0585), (.13910, -.05351),
                 (.09700, -.05351), (.09399, -.05671))),
    (.25406, .40, ((.05201, -.0535), (.13910, -.0535), (.13283, -.04733),
                   (.12944, -.045), (.05201, -.045))),
    (.170, .30, ((.072, -.00541), (.097, -.045), (.12945, -.045),
                 (.09962, .006), (.072, .003))),
)
DEKE_REAR_RAMP_WIDTH = .170
DEKE_REAR_RAMP = ((.0492, -.050), (.073, -.050), (.0837, -.0453), (.1064, -.0297),
                 (.1306, -.0055), (.14203, .006), (.0922, .006))
# Give rigid shovel contacts less compliance than tire-to-deck contacts.
# The sliding coefficient is an estimate for the reference cars, pending a slide test.
REFERENCE_BLADE_SURFACE = {"priority": "1", "friction": ".40 .002 .0001", "solref": ".008 1"}
SKID_SURFACE = {"priority": "1", "friction": ".10 .001 .0001"}
TEAMS = ("blue", "yellow")
BLOCKS = ("neutral", *TEAMS)
# Settled blocks rock slightly on the deck. This is the same 2 cm/s rest
# tolerance used by the referee for vehicle motion, evaluated at the contact.
BLOCK_PUSH_REST_SPEED = .020
# Outward from the stage: 20 cm of floor, then a 50 cm deep start zone.
# The field drawing aligns each zone with the adjoining corner of the stage.
START_DEPTH, START_WIDTH = .50, .40
START_X = STAGE + .20 + START_DEPTH / 2
START_Y = STAGE - START_WIDTH / 2
START_ZONES = {"blue": (-START_X, START_Y), "yellow": (START_X, -START_Y)}
WIRE_GROUP = 4
WIRE_SOLID_GROUPS = np.array([1, 1, 1, 1, 0, 0], dtype=np.uint8)
WIRE_PENETRATION = .00001
WIRE_SWEEP_TRAVEL = .0002
# Fit tolerances for declared solids. A sensor needs a measurable seating face.
MOUNT_GAP = .0001
MOUNT_OVERLAP = .001
MOUNT_FACE_FRACTION = .125
MOUNT_GRID = (np.arange(12) + .5) / 6 - 1


def numbers(values):
    return " ".join(f"{v:.9g}" for v in values)


def profile_vertices(profile, width, axis="y"):
    return (profile_point(x, ordinate, side, axis) for side in (-width / 2, width / 2)
            for x, ordinate in profile)


def mesh(assets, name, profile, width, axis="y"):
    vertices = profile_vertices(profile, width, axis)
    ET.SubElement(assets, "mesh", name=name, vertex=numbers(v for p in vertices for v in p))
    return name


def wheel_track_half(robot):
    if robot.design is not None:
        return robot.design.track
    if robot.deke_drive:
        return DEKE_TRACK
    return .115 if robot.chassis == "wide" else .099


def wheelbase_half(robot):
    if robot.design is not None:
        return robot.design.axle
    return DEKE_AXLE if robot.deke_drive else AXLE


def stowed_projection(robot):
    if robot.design is not None:
        extra = robot.hardware.modules[2:] if robot.hardware else ()
        bounds = footprint(robot.design, extra)[:2]
        if robot.hardware:
            xs,ys = deke.motor_limits(robot.design.axle, robot.design.track, robot.wheel_half_width)
            bounds = tuple((min(low, motor[0]), max(high, motor[1]))
                           for (low, high), motor in zip(bounds, (xs,ys)))
        if robot.passive_shovel:
            design = robot.design
            vertices, _, _ = reference_2025.one_piece_geometry()
            blade = np.array([moved(p, design.hinge, design.stowed_angle) for p in vertices])[:, :2]
            bounds = tuple((min(lo, axis.min()), max(hi, axis.max())) for (lo, hi), axis in zip(bounds, blade.T))
        return tuple(hi-lo for lo, hi in bounds)
    tread = wheel_track_half(robot)
    width = 2 * (tread + robot.wheel_half_width)
    min_x, max_x = -.110, .100
    direction = 1 if robot.assist == "front" else -1
    ramp = DEKE_REAR_RAMP if robot.deke_drive and robot.assist == "rear" else ASSIST
    points = [direction * x for x, _ in ramp]
    if robot.shovel == "fixed":
        if robot.deke_drive:
            for blade_width, _, profile in DEKE_BLADE_PROFILES:
                points.extend(x for x, _ in profile)
                width = max(width, blade_width)
        else:
            points.extend(x for x, _ in FIXED_BLADE)
    else:
        points.extend(SHOVEL_HINGE_X + x * math.cos(STOW) - z * math.sin(STOW)
                      for x, z in LIFT_BLADE)
    if robot.deke_drive:
        for vertices in reference_2026.UPPER_GUARDS.values():
            points.extend(x for x, _, _ in vertices)
            width = max(width, 2 * max(abs(y) for _, y, _ in vertices))
    wheel_extent = wheelbase_half(robot) + robot.wheel_radius
    points.extend((min_x, max_x, -wheel_extent, wheel_extent))
    return max(points) - min(points), width


def shovel_angle(robot):
    return robot.design.stowed_angle if robot.design is not None else STOW


def add_starship_blade(assets, body, team, shovel_mass, collision):
    # Keep the CAD sections for inertia and for the sensor aperture masks.
    for index, (width, fraction, profile) in enumerate(DEKE_BLADE_PROFILES):
        label = "blade" if index == 0 else f"blade_{index}"
        name = mesh(assets, f"{team}_{label}", profile, width)
        ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, mass=str(shovel_mass * fraction),
                      group=collision["group"], contype="0", conaffinity="0")

    # Use the convex envelope of the assembled sections for solid contact.
    # A single geom keeps the solver from treating the mating faces as a clamp.
    name = f"{team}_blade_contact_0"
    vertices = (point for width, _, profile in DEKE_BLADE_PROFILES for point in profile_vertices(profile, width))
    ET.SubElement(assets, "mesh", name=name, vertex=numbers(coordinate for point in vertices for coordinate in point))
    ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, mass="0",
                  **(collision | {"group": "5"}), **REFERENCE_BLADE_SURFACE)


def add_one_piece_shovel(assets, hinge, team, robot, material, collision, include_optics):
    vertices, faces, contact_hulls = reference_2025.one_piece_geometry()
    for index, hull in enumerate(contact_hulls):
        name = f"{team}_blade_contact_{index}"
        ET.SubElement(assets, "mesh", name=name, vertex=numbers(hull.flat))
        ET.SubElement(hinge, "geom", name=name, type="mesh", mesh=name, mass="0",
                      **(collision | {"group": "5"}), **REFERENCE_BLADE_SURFACE)

    sizes, axes = reference_2025.one_piece_inertial_box()
    rotation = np.empty(4)
    mj.mju_mat2Quat(rotation, axes.flatten())
    mass = MATERIALS[material] * reference_2025.ONE_PIECE_VOLUME
    ET.SubElement(hinge, "geom", name=f"{team}_blade_mass", type="box", size=numbers(sizes),
                  pos=numbers(reference_2025.ONE_PIECE_COM), quat=numbers(rotation),
                  mass=str(mass), contype="0", conaffinity="0", group="5")
    if not include_optics:
        return

    name = f"{team}_blade_optical"
    ET.SubElement(assets, "mesh", name=name, vertex=numbers(vertices.flat), face=numbers(faces.flat))
    ET.SubElement(hinge, "geom", name=name, type="mesh", mesh=name, mass="0",
                  contype="0", conaffinity="0", group=collision["group"])


def module_orientation(roll, pitch, yaw):
    if not (roll or pitch):
        return {"euler": numbers((0, 0, yaw))}
    quat = np.empty(4)
    mj.mju_euler2Quat(quat, np.array([roll, pitch, yaw]), "XYZ")
    return {"quat": numbers(quat)}


def harness_mass_center(hardware, hinge):
    moment = np.zeros(3)
    for cable in hardware.cables:
        points = np.array(route_points(cable, hinge, 0.))
        spans = np.linalg.norm(np.diff(points, axis=0), axis=1)
        length = spans.sum()
        midpoints = (points[:-1] + points[1:]) / 2
        center = spans @ midpoints / length if length else points[0]
        # No separate location is declared for slack. Distribute its mass
        # along this cable's own route, in proportion to segment length.
        moment += center * ((length + cable.slack) * cable.mass_per_metre)
    return moment / hardware.cable_mass


def add_design(assets, body, team, robot, collision, *, include_optics):
    design = robot.design
    links = {"body": body}
    if robot.shovel == "lift":
        hinge = ET.SubElement(body, "body", name=f"{team}_lift", pos=numbers(design.hinge))
        joint = {"damping": ".028"}
        if robot.passive_shovel:
            # The 2025 mechanical stop carries load when the hinge reaches the deck.
            joint.update(damping=str(reference_2025.SHOVEL_HINGE_DAMPING),
                         solreflimit=".004 1", solimplimit=".96 .99 .001")
        ET.SubElement(hinge, "joint", name=f"{team}_lift", axis="0 -1 0",
                      range=numbers((-.02, design.stowed_angle+.01)), armature=".0003", **joint)
        links["shovel"] = hinge
    for i, part in enumerate(design.parts):
        if robot.passive_shovel and part.frame == "shovel" and part.shape == "profile":
            # Use the CAD geometry and the material declared by the preview profile.
            add_one_piece_shovel(assets, links["shovel"], team, robot, part.material, collision, include_optics)
            continue
        name = f"{team}_part_{i}"
        if part.shape == "profile":
            mesh(assets, name, part.outline, part.size[0], part.axis)
            shape = {"type": "mesh", "mesh": name}
        else:
            size = [n/2 for n in part.size] if part.shape == "box" else (part.size[0], part.size[1]/2)
            shape = {"type": part.shape, "size": numbers(size)}
        surface = {}
        if part.surface == "skid":
            surface = SKID_SURFACE
        elif robot.passive_shovel:
            if part.frame == "shovel":
                surface = REFERENCE_BLADE_SURFACE
            elif part.shape == "profile":
                surface = SKID_SURFACE
        # The CAD guide below replaces this coarse profile's contact and optical
        # surfaces. Its existing mass still belongs to the chassis.
        mask = collision
        if robot.passive_shovel and include_optics and i == reference_2025.REAR_GUIDE_PART:
            mask = {"group": "5", "contype": "0", "conaffinity": "0"}
        ET.SubElement(links[part.frame], "geom", name=name, pos=numbers(part.pos),
                      euler=numbers((0, 0, part.yaw)), mass=str(part.mass), **shape, **mask, **surface)
    if robot.hardware:
        for module in robot.hardware.modules:
            ET.SubElement(body, "geom", name=f"{team}_hardware_{module.id}", type="box",
                          pos=numbers(module.pos), size=numbers(d/2 for d in module.size),
                          mass=str(module.mass), **module_orientation(module.roll, module.pitch, module.yaw), **collision)
        if robot.hardware.cable_mass:
            center = harness_mass_center(robot.hardware, design.hinge)
            ET.SubElement(body, "geom", name=f"{team}_harness_mass", type="sphere", size=".005",
                          pos=numbers(center), mass=str(robot.hardware.cable_mass),
                          group="5", contype="0", conaffinity="0")
    else:
        for module, slot in (("drive", "motor"), ("battery", "battery")):
            mass = (reference_2025.DRIVE_MASS if robot.passive_shovel and module == "drive"
                    else PARTS[slot][getattr(robot, slot)])
            ET.SubElement(body, "geom", name=f"{team}_{module}", type="box",
                          pos=numbers(getattr(design, module)), size=numbers(d/2 for d in MODULE_SIZE[module]),
                          mass=str(mass), **module_orientation(*design.module_angles(module)),
                          **({"group":"5", "contype":"0", "conaffinity":"0"}
                                            if robot.passive_shovel and robot.preview_reference_mounts and include_optics
                                            else collision))
        if robot.adc_mount_parts:
            ET.SubElement(body, "geom", name=f"{team}_controller", type="box", pos=numbers(PRACTICE_CONTROLLER_POS),
                          size=numbers(d / 2 for d in PRACTICE_CONTROLLER_SIZE),
                          mass=str(BOARDS["stm32h7"].mass), **collision)
    for sensor in robot.sensors:
        if sensor["kind"] == "encoder":
            continue  # The installed motor already includes its encoder mass.
        if robot.hardware and include_optics and sensor_housings(sensor, design):
            # The installed housing itself carries this sensor's mass in matches.
            continue
        if robot.reference_adc_housings and (sensor["kind"] == "tag" or
                (robot.adc_mount_parts and sensor["kind"] != "adc" and sensor_housings(sensor, design))):
            continue  # These practice components carry mass in their own housing.
        frame = "shovel" if sensor["mount"] == "shovel" and robot.shovel == "lift" else "body"
        rays = sensor.get("rays", ())
        # Mounting masses contribute to the link inertias without creating fake probe collisions.
        if rays:
            locations = [(ray.get("mount", frame), ray["pos"]) for ray in rays]
        elif "pos" in sensor:
            locations = [(frame, sensor["pos"])]
        else:
            locations = [(frame, (0, 0, 0))]
        total_mass = sensor.get("mass", SENSORS[sensor["kind"]][0])
        if robot.reference_model and rays:
            # Keep the reference probes' lumped mass on their respective links.
            locations_by_link = {}
            for link, pos in locations:
                locations_by_link.setdefault(link, []).append(pos)
            placements = [(link, tuple(sum(axis) / len(points) for axis in zip(*points)),
                           total_mass * (len(points) / len(locations)))
                          for link, points in locations_by_link.items()]
        else:
            placements = [(link, pos, total_mass / len(locations)) for link, pos in locations]
        for link, pos, probe_mass in placements:
            ET.SubElement(links[link], "geom", type="sphere", size=".005", pos=numbers(pos),
                          mass=str(probe_mass), group="5", contype="0", conaffinity="0")
    if robot.passive_shovel:
        ET.SubElement(body, "geom", name=f"{team}_regulator", type="box",
                      pos=numbers(reference_2025.REGULATOR_POS),
                      size=numbers(d / 2 for d in reference_2025.REGULATOR_SIZE),
                      mass=str(reference_2025.REGULATOR_MASS),
                      group="5", contype="0", conaffinity="0")
        # Keep the relative mass distribution of the simplified chassis parts.
        chassis = [geom for geom in body.findall("geom")
                   if geom.get("name", "").startswith(f"{team}_part_")]
        chassis_mass = sum(float(geom.get("mass")) for geom in chassis)
        modeled_mass = sum(float(geom.get("mass")) for geom in body.iter("geom"))
        scale = 1 + (robot.mass - modeled_mass) / chassis_mass
        for geom in chassis:
            geom.set("mass", str(float(geom.get("mass")) * scale))


def add_wires(body, team, cables, hinge, *, detect_contact=False):
    # Report overlaps, without giving a massless routing capsule a solver row
    # that can push a car. The inactive depth exceeds the whole vehicle.
    affinity = str(9 | (4 >> TEAMS.index(team))) if detect_contact else "0"
    gap = "1" if detect_contact else "0"
    for i, cable in enumerate(cables):
        points = route_points(cable, hinge, 0.)
        for j, (a, b) in enumerate(zip(points, points[1:])):
            if cable.ribbon_width:
                center, rotation, half_length = ribbon_pose(a, b)
                quat = np.empty(4)
                mj.mju_mat2Quat(quat, rotation.ravel())
                ET.SubElement(body, "geom", name=f"{team}_wire_{i}_{j}", type="box",
                              pos=numbers(center), quat=numbers(quat),
                              size=numbers((cable.ribbon_width/2, cable.diameter/2, half_length)),
                              mass="0", group=str(WIRE_GROUP), contype="0", conaffinity=affinity, gap=gap)
                continue
            placement = {"fromto": numbers((*a, *b)), "size": str(cable.radius)}
            if math.dist(a, b) < 1e-8:
                placement = {"pos": numbers(a), "size": numbers((cable.radius, .000001))}
            ET.SubElement(body, "geom", name=f"{team}_wire_{i}_{j}", type="capsule",
                          mass="0", group=str(WIRE_GROUP), contype="0", conaffinity=affinity, gap=gap,
                          **placement)


def add_rangefinder_board(link, head_name, head_pos, rotation, orientation, half_size, board, mass, mask):
    """Split the installed module's specified mass across its head and populated PCB layers."""
    sections = board_sections(board)
    head_volume = math.prod(half_size)
    weights = [math.prod(section["half_size"]) for section in sections]
    density = mass / (head_volume + sum(weights))
    for index, (section, weight) in enumerate(zip(sections, weights)):
        center = head_pos + rotation @ section["center"]
        ET.SubElement(link, "geom", name=head_name + pcb_suffix(index), type="box",
                      pos=numbers(center), quat=numbers(orientation), size=numbers(section["half_size"]),
                      mass=str(density * weight), **mask)
    return density * head_volume


def add_sensor_housings(assets, body, team, robot, group, collision=None, *, kind=None):
    for sensor in robot.sensors:
        if kind is not None and sensor["kind"] != kind:
            continue
        housings = sensor_housings(sensor, robot.design)
        for housing in housings:
            link = body if housing.frame == "body" else body.find(f"body[@name='{team}_lift']")
            if len(housing.size) == 3:
                shape, size = "box", tuple(s/2 for s in housing.size)
            else:
                shape, size = "cylinder", (housing.size[0], housing.size[1]/2)
            orientation = np.empty(4)
            mj.mju_quatZ2Vec(orientation, housing.direction)
            board = sensor.get("retained_board")
            if board or housing.roll:
                rotation = np.column_stack(rangefinder_axes(housing.direction, housing.roll))
                mj.mju_mat2Quat(orientation, rotation.ravel())
            elif housing.upright:
                aim = np.asarray(housing.direction)
                aim /= np.linalg.norm(aim)
                mj.mju_mat2Quat(orientation, np.column_stack(camera_axes(aim)).ravel())
            if sensor["kind"] == "lidar":
                dx, dy, _ = sensor["rays"][0]["dir"]
                half_yaw = math.atan2(dy, dx) / 2
                c, s = math.cos(half_yaw), math.sin(half_yaw)
                orientation[:] = ((0., c, s, 0.) if sensor.get("orientation") == "upright" else (c, 0., 0., s))
            elif housing.yaw:
                orientation[:] = (math.cos(housing.yaw/2), 0., 0., math.sin(housing.yaw/2))
            mask = collision if collision is not None else {"group": str(group), "contype": "0", "conaffinity": "0"}
            geometry = (sensor_cad.mesh_shape(assets, sensor["model"]) if sensor.get("model") in sensor_cad.MESHES
                        else {"type": shape, "size": numbers(size)})
            mass = sensor.get("mass", SENSORS[sensor["kind"]][0]) / len(housings) if collision is not None else 0.
            if board:
                mass = add_rangefinder_board(link, f"{team}_sensor_{housing.id}", np.asarray(housing.pos),
                                             rotation, orientation, size, board, mass, mask)
            if sensor.get("model") in sensor_cad.CAMERA_CONTACTS:
                sensor_cad.add_camera_contacts(assets, link, f"{team}_sensor_{housing.id}", numbers(housing.pos),
                                               numbers(orientation), mask, sensor["model"])
                # Use the exact triangles for optics and mounting, and the separate pieces for contact.
                mask = mask | {"contype": "0", "conaffinity": "0"}
            name = f"{team}_sensor_{housing.id}"
            ET.SubElement(link, "geom", name=name, pos=numbers(housing.pos),
                          quat=numbers(orientation), mass=str(mass), **geometry, **mask)
            if robot.adc_mount_parts and sensor["kind"] == "adc":
                rotation = rotation_matrix(orientation)
                for index, seat in enumerate(ADC_SCREWS, 1):
                    for fitting, radius, start, end in ADC_M3_FITTINGS:
                        local = np.asarray(seat) + np.array((0., 0., (start + end) / 2))
                        ET.SubElement(link, "geom", name=f"{name}_screw_{index}_{fitting}", type="cylinder",
                                      pos=numbers(housing.pos + rotation @ local), quat=numbers(orientation),
                                      size=numbers((radius, (end - start) / 2)), mass="0", **mask)
            fastening = robot.hardware.fasteners.get(housing.id, {}) if robot.hardware else {}
            if fastening.get("method") == "locknuts":
                for i, axial in enumerate(fastening["axial_centers"]):
                    center = np.asarray(housing.pos) + axial * np.asarray(housing.direction)
                    ET.SubElement(link, "geom", name=f"{team}_sensor_{housing.id}_nut_{i}", type="cylinder",
                                  size=numbers((fastening["outer_radius"], fastening["thickness"]/2)),
                                  pos=numbers(center), quat=numbers(orientation), mass="0", **mask)


def add_side_rangefinder_guards(body, team, collision):
    x, y, z = reference_2026.SIDE_RANGEFINDER_GUARD_CENTER
    for side, direction in (("left", 1), ("right", -1)):
        ET.SubElement(body, "geom", name=f"{team}_rangefinder_guard_{side}", type="box",
                      pos=numbers((x, direction * y, z)),
                      size=numbers(reference_2026.SIDE_RANGEFINDER_GUARD_HALF_SIZE),
                      mass="0", **collision)


def add_reference_hardware(assets, contacts, body, team, robot, collision):
    profile = reference_mounts.assembly(robot)
    installed_mass = robot.deke_drive and robot.design is None
    hinge = body.find(f"body[@name='{team}_lift']")
    for row in profile["devices"]:
        size = row["size"][:2] if row["shape"] == "cylinder" else row["size"]
        link = hinge if row["link"] == "shovel" else body
        name = f"{team}_ref_{row['id']}"
        shape = {"type": row["shape"], "size": numbers(size)}
        position = row["pos"]
        if row.get("cad_template") and row["kind"] == "adc":
            shape = sensor_cad.mesh_shape(assets, "adc-2025")
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation, np.asarray(row["quat"]))
            offset = [*row["template_center"][:2], 0.]
            position = np.asarray(position) - rotation.reshape(3, 3) @ offset
        elif row.get("model") in sensor_cad.MESHES or row["kind"] == "lidar" and robot.deke_drive:
            shape = sensor_cad.mesh_shape(assets, row.get("model", "stl-06nbj"))
        elif row["kind"] == "tag" and robot.deke_drive:
            shape = sensor_cad.mesh_shape(assets, "starship-pro-camera")
        elif "contact_vertices" in row:
            ET.SubElement(assets, "mesh", name=name, vertex=numbers(np.ravel(row["contact_vertices"])))
            shape = {"type": "mesh", "mesh": name}
        surface = SKID_SURFACE if robot.passive_shovel and row["id"].startswith("edge_yellow/rear/") else {}
        mask = collision
        if row["kind"] == "tag" and robot.deke_drive:
            sensor_cad.add_camera_contacts(assets, link, name, numbers(position), numbers(row["quat"]),
                                           collision, "starship-pro-camera")
            mask = collision | {"contype": "0", "conaffinity": "0"}
        mass = row["mass"] if installed_mass else 0.
        head = ET.SubElement(link, "geom", name=name, pos=numbers(position), quat=numbers(row["quat"]),
                             mass=str(mass), **shape, **mask, **surface)
        if board := row.get("retained_board"):
            quat = np.asarray(row["quat"])
            mass = add_rangefinder_board(link, name, np.asarray(position), rotation_matrix(quat),
                                         quat, size, board, mass, collision)
            head.set("mass", str(mass))
        for fastener in row.get("fasteners", ()):
            if fastener['kind'] == 'probe_locknuts':
                rotation = np.empty(9)
                mj.mju_quat2Mat(rotation, np.asarray(row['quat']))
                axis = rotation.reshape(3, 3)[:, 2]
                for i, z in enumerate(fastener['axial_centers']):
                    # The solid probe occupies the nut's bore on this rigid link.
                    ET.SubElement(link, "geom", name=f"{name}_locknut_{i}", type="cylinder",
                                  pos=numbers(np.asarray(row['pos']) + z*axis), quat=numbers(row['quat']),
                                  size=numbers((fastener['outer_radius'], fastener['thickness']/2)),
                                  mass="0", **collision)
            elif fastener['kind'] == 'nylon_standoffs':
                for i, local in enumerate(fastener['points']):
                    x, y, top = np.asarray(row['pos']) + local
                    height = fastener['height']
                    ET.SubElement(link, "geom", name=f"{team}_post_{row['id']}_{i}", type="cylinder",
                                  pos=numbers((x,y,top-height/2)), size=numbers((.00275,height/2)),
                                  mass="0", **collision)
            elif row['id'] == 'logicRegulator' and fastener['kind'] == 'cable_tie':
                path = np.array([fastener['anchors'][0], *fastener['points'], fastener['anchors'][1]]) + row['pos']
                for i,(a,b) in enumerate(zip(path,path[1:])):
                    leg = b-a
                    # Strap is 4 mm wide along X. Its centreline lies in the YZ plane.
                    ET.SubElement(link, "geom", name=f"{team}_5v_tie_{i}", type="box",
                                  pos=numbers((a+b)/2), size=numbers((.002,.0004,np.linalg.norm(leg)/2)),
                                  euler=numbers((math.atan2(-leg[1],leg[2]),0,0)), mass="0", **collision)
    for guard, hulls in profile.get("guards", {}).items():
        for i, hull in enumerate(hulls):
            name = f"{team}_cad_{guard}_{i}"
            ET.SubElement(assets, "mesh", name=name, vertex=numbers(v for point in hull for v in point))
            surface = SKID_SURFACE if guard == reference_2025.REAR_GUIDE else {}
            ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, mass="0", **collision, **surface)
            if guard == reference_2026.BOTTOM_PLATE:
                # The added underside hull meets the lip on the same sliding approach
                # as the original rear ramp. Keep the hull solid at every stage of play.
                slide, spin, roll = SKID_SURFACE["friction"].split()
                for surface_name in ("floor", "stage"):
                    ET.SubElement(contacts, "pair", geom1=name, geom2=surface_name, condim="3",
                                  friction=f"{slide} {slide} {spin} {roll} {roll}",
                                  solref=numbers((CONTACT_TIME, 1)), solimp=CONTACT_SOLIMP)


def ribbon_pose(a, b):
    offset = np.subtract(b, a)
    length = np.linalg.norm(offset)
    forward = offset / length if length > 1e-8 else np.array((1., 0., 0.))
    side = np.cross((0., 0., 1.), forward)
    span = np.linalg.norm(side)
    side = side / span if span > 1e-7 else np.array((0., 1., 0.))
    return (np.asarray(a) + b) / 2, np.column_stack((side, np.cross(forward, side), forward)), max(length/2, 1e-6)


def move_wire_segment(model, geom, a, b):
    if model.geom_type[geom] == mj.mjtGeom.mjGEOM_BOX:
        center, rotation, half_length = ribbon_pose(a, b)
        model.geom_pos[geom] = center
        model.geom_size[geom, 2] = half_length
        model.geom_rbound[geom] = np.linalg.norm(model.geom_size[geom])
        model.geom_aabb[geom, 3:] = model.geom_size[geom]
        mj.mju_mat2Quat(model.geom_quat[geom], rotation.ravel())
        return
    offset = np.subtract(b, a)
    half_length = np.linalg.norm(offset) / 2
    radius = model.geom_size[geom, 0]
    model.geom_pos[geom] = (np.asarray(a) + b) / 2
    model.geom_size[geom, 1] = half_length
    model.geom_rbound[geom] = half_length + radius
    model.geom_aabb[geom, 3:] = (radius, radius, radius + half_length)
    if half_length > 1e-8:
        mj.mju_quatZ2Vec(model.geom_quat[geom], offset / (2 * half_length))


def projected_geom_bounds(model, data, gid, *, frame=None):
    """Bounds in arena X/Y, or all three axes of the supplied body frame."""
    rotation = data.geom_xmat[gid].reshape(3, 3)
    if frame is None:
        center, axes = data.geom_xpos[gid, :2], rotation[:2]
    else:
        origin, basis = frame
        center, axes = basis @ (data.geom_xpos[gid] - origin), basis @ rotation
    size = model.geom_size[gid]
    shape = model.geom_type[gid]
    if shape == mj.mjtGeom.mjGEOM_MESH:
        mesh_id = model.geom_dataid[gid]
        first = model.mesh_vertadr[mesh_id]
        vertices = model.mesh_vert[first:first+model.mesh_vertnum[mesh_id]] @ axes.T
        return center + vertices.min(axis=0), center + vertices.max(axis=0)
    if shape == mj.mjtGeom.mjGEOM_BOX:
        extent = np.abs(axes) @ size
    elif shape == mj.mjtGeom.mjGEOM_CYLINDER:
        extent = np.linalg.norm(axes[:, :2], axis=1) * size[0] + np.abs(axes[:, 2]) * size[1]
    elif shape == mj.mjtGeom.mjGEOM_CAPSULE:
        extent = size[0] + np.abs(axes[:, 2]) * size[1]
    elif shape == mj.mjtGeom.mjGEOM_SPHERE:
        extent = size[0]
    else:
        raise ValueError(f"unsupported start footprint geometry {shape}")
    return center - extent, center + extent


def stowed_size_issues(issues, robot):
    if robot.design is None:
        length, width = stowed_projection(robot)
        report(issues, f"{robot.name}: stowed footprint {length:.3f} m × {width:.3f} m exceeds .30 m")
        return
    check_stowed_box(issues, stowed_components(robot))


def stowed_components(robot):
    design = robot.design
    extra = robot.hardware.modules[2:] if robot.hardware else ()
    yield from component_bounds(design, extra)
    if robot.hardware:
        (xmin, xmax), (ymin, ymax), z = deke.local_motor_bounds()
        anchor = design.track - design.width/2
        for end, x in (("front", design.axle), ("rear", -design.axle)):
            yield f"motor/{end}_left", ((x+xmin, x+xmax), (anchor+ymin, anchor+ymax), (z[0]-.025, z[1]-.025))
            yield f"motor/{end}_right", ((x+xmin, x+xmax), (-anchor-ymax, -anchor-ymin), (-z[1]-.025, -z[0]-.025))
    if robot.passive_shovel:
        vertices, _, _ = reference_2025.one_piece_geometry()
        yield "reference shovel", bounds_of(moved(p, design.hinge, design.stowed_angle) for p in vertices)


def scene(robots, *, include_optics=True, issues=None):
    root = ET.Element("mujoco", model="Wheel Robot Arena")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep=str(DT), integrator="implicit",
                  iterations="40", cone="elliptic")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", friction="0.95 .005 .0001", solref=numbers((CONTACT_TIME, 1)),
                  solimp=CONTACT_SOLIMP)
    assets = ET.SubElement(root, "asset")
    raw_camera = include_optics and any(map(camera_ids, robots))
    if raw_camera:
        add_tag_materials(assets)
        visual = ET.SubElement(root, "visual")
        ET.SubElement(visual, "map", znear=".0003")
    world = ET.SubElement(root, "worldbody")
    motors = ET.SubElement(root, "actuator")
    contacts = ET.SubElement(root, "contact")
    ET.SubElement(world, "geom", name="floor", type="plane", size="2 2 .1",
                  contype="1", conaffinity="14", group="0")
    corners = [v for z in (0, HEIGHT) for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1))
               for v in (x * STAGE, y * STAGE, z)]
    ET.SubElement(assets, "mesh", name="stage_shape", vertex=numbers(corners))
    ET.SubElement(world, "geom", name="stage", type="mesh", mesh="stage_shape",
                  contype="1", conaffinity="14", group="0")
    wall_names = []
    for i, (x, y, sx, sy) in enumerate(((1.92, 0, .02, 1.94), (-1.92, 0, .02, 1.94),
                                         (0, 1.92, 1.94, .02), (0, -1.92, 1.94, .02))):
        # Bury the bottom edge so a thin blade at floor level meets the vertical
        # face instead of wedging against the collision box's lower corner.
        wall_name = f"wall{i}"
        wall_names.append(wall_name)
        ET.SubElement(world, "geom", name=wall_name, type="box", size=numbers((sx, sy, .2)),
                      pos=numbers((x, y, 0)), contype="1", conaffinity="14", group="0")
    for name in BLOCKS:
        block = ET.SubElement(world, "body", name=f"block_{name}", pos="0 0 .135")
        ET.SubElement(block, "freejoint", name=f"block_{name}_joint")
        ET.SubElement(block, "geom", name=f"block_{name}_geom", type="box",
                      size=".075 .075 .075", mass=".22", friction=".52 .004 .0001",
                      contype="8", conaffinity="15", group="3",
                      **({"material": f"tag_{name}"} if raw_camera else {}))
    for i, (team, robot) in enumerate(zip(TEAMS, robots)):
        length, width = stowed_projection(robot)
        if max(length, width) > STOWED_SIZE + 1e-6:
            stowed_size_issues(issues, robot)
        collision = {"contype": str(2 << i), "conaffinity": str(9 | (4 >> i)), "group": str(i + 1)}
        opponent = robots[1 - i]
        opponent_has_reference_guards = opponent.deke_drive and opponent.design is None
        tread = wheel_track_half(robot)
        starship = robot.deke_drive and robot.design is None
        wheel_inertia = None
        if starship:
            wheel_mass = reference_2026.WHEEL_MASS
        elif robot.passive_shovel:
            wheel_mass = reference_2025.WHEEL_MASS
        elif robot.design is not None:
            wheel_mass, wheel_inertia = robot.design.wheel_mass_and_inertia()
        else:
            wheel_mass = .04
        body = ET.SubElement(world, "body", name=team, pos="0 0 .06")
        ET.SubElement(body, "freejoint", name=f"{team}_joint")
        if robot.design is None:
            body_mass = robot.mass - 4 * wheel_mass - PARTS["shovel"][robot.shovel] - .10
            if starship:
                # The measured total includes the four motors, carbon decks and installed
                # electronics. Each device contributes at its fitted pose in add_reference_hardware.
                body_mass -= 4 * deke.MOTOR_MASS
                body_mass -= sum(row["mass"] for row in reference_mounts.assembly(robot)["devices"])
                for plate_index, plate in enumerate(reference_mounts.starship_plates()):
                    body_mass -= plate["mass"]
                    ET.SubElement(body, "geom", name=f"{team}_carbon_plate_mass_{plate_index}", type="box",
                                  pos=numbers(plate["pos"]), size=numbers(plate["half_size"]),
                                  mass=str(plate["mass"]), group="5", contype="0", conaffinity="0")
            # Center the lumped chassis mass longitudinally on the CAD bottom plate.
            deck_pos = ".010 0 .001" if starship else "-.005 0 .001"
            ET.SubElement(body, "geom", name=f"{team}_deck", type="box", pos=deck_pos,
                          size=f".105 {tread-.009} .021", mass=str(body_mass), **collision)
            if not starship:
                # Practice presets have a single case. Starship has individually installed electronics.
                ET.SubElement(body, "geom", name=f"{team}_housing", type="box", pos="-.024 0 .040",
                              size=f".072 {tread*.74} .016", mass="0", group=str(i + 1),
                              contype="0", conaffinity="0")
        distance = wheelbase_half(robot)
        tire_time = .018 if starship else .024
        tire_solref = numbers((tire_time, 1))
        tire_friction = numbers((robot.wheel_friction, .005, .0001))
        wheel_rigid_solref = numbers(((tire_time + CONTACT_TIME) / 2, 1))
        wall_friction = numbers((WALL_TIRE_FRICTION, WALL_TIRE_FRICTION, .005, .0001, .0001))
        guard_friction = numbers((GUARD_TIRE_FRICTION, GUARD_TIRE_FRICTION, .005, .0001, .0001))
        for axle, x in (("front", distance), ("rear", -distance)):
            for side, y in (("left", tread), ("right", -tread)):
                name = f"{team}_{axle}_{side}"
                if starship or robot.hardware:
                    anchor = deke.motor_anchor(x, tread, robot.wheel_half_width, side)
                    deke.install_motor(assets, body, name, anchor, side, collision)
                wheel = ET.SubElement(body, "body", name=name, pos=numbers((x, y, -.025)))
                if wheel_inertia is not None:
                    ET.SubElement(wheel, "inertial", pos="0 0 0", mass=str(wheel_mass),
                                  diaginertia=numbers(wheel_inertia))
                damping = ".00018" if robot.deke_motor else ".0012"
                armature = ".0014" if robot.deke_motor else ".00008"
                ET.SubElement(wheel, "joint", name=name, axis="0 1 0", damping=damping, armature=armature)
                # The tire contact is more compliant than the chassis and blade.
                ET.SubElement(wheel, "geom", name=name, type="cylinder",
                              size=numbers((robot.wheel_radius, robot.wheel_half_width)),
                              quat=".707106781 .707106781 0 0", mass=str(wheel_mass),
                              friction=tire_friction, solref=tire_solref, **collision)
                # Explicit pairs keep deck-level tire grip from being inherited by the wall.
                for wall_name in wall_names:
                    ET.SubElement(contacts, "pair", geom1=name, geom2=wall_name,
                                  friction=wall_friction, solref=wheel_rigid_solref, solimp=CONTACT_SOLIMP)
                if opponent_has_reference_guards:
                    # A spinning tire can slide along a rigid guard without inheriting deck grip.
                    for guard in reference_2026.UPPER_GUARDS:
                        ET.SubElement(contacts, "pair", geom1=name, geom2=f"{TEAMS[1 - i]}_{guard}",
                                      friction=guard_friction, solref=wheel_rigid_solref, solimp=CONTACT_SOLIMP)
                if robot.deke_motor:
                    ET.SubElement(motors, "general", name=name, joint=name, biastype="affine",
                                  forcerange=numbers((-deke.STALL_TORQUE, deke.STALL_TORQUE)))
                else:
                    ET.SubElement(motors, "motor", name=name, joint=name, ctrlrange="-.85 .85")
        if robot.design is not None:
            add_design(assets, body, team, robot, collision, include_optics=include_optics)
            if include_optics and robot.hardware:
                add_wires(body, team, robot.cables, robot.design.hinge, detect_contact=True)
                add_sensor_housings(assets, body, team, robot, i + 1, collision)
                add_debris(world, body, team, robot)
                # Parent-child contact is normally filtered. Allow moving blades,
                # guards and mounted hardware to rub the tires on this car.
                for wheel in body.findall("body"):
                    tire = wheel.get("name")
                    if tire not in {f"{team}_{channel}" for channel in WHEEL_CHANNELS}:
                        continue
                    for geom in body.iter("geom"):
                        other = geom.get("name", "")
                        if geom.get("mesh", "").removeprefix("sensor-") in sensor_cad.CAMERA_CONTACTS:
                            continue  # the case pieces below preserve the opening for tire contacts
                        if other.startswith((f"{team}_part_", f"{team}_hardware_", f"{team}_sensor_", f"{team}_servo")):
                            ET.SubElement(contacts, "pair", geom1=tire, geom2=other,
                                          friction=guard_friction, solref=wheel_rigid_solref, solimp=CONTACT_SOLIMP)
            elif include_optics and robot.passive_shovel:
                add_reference_hardware(assets, contacts, body, team, robot, collision)
            elif robot.reference_adc_housings:
                if robot.adc_mount_parts:
                    add_sensor_housings(assets, body, team, robot, i + 1, collision)
                    if include_optics:
                        add_debris(world, body, team, robot)
                else:
                    add_sensor_housings(assets, body, team, robot, i + 1, collision, kind="adc")
                    add_sensor_housings(assets, body, team, robot, i + 1, collision, kind="tag")
            continue
        shovel_mass = PARTS["shovel"][robot.shovel]
        if robot.shovel == "fixed" and starship:
            add_starship_blade(assets, body, team, shovel_mass, collision)
        elif robot.shovel == "fixed":
            geom = mesh(assets, f"{team}_blade", FIXED_BLADE, tread * 1.94)
            ET.SubElement(body, "geom", name=geom, type="mesh", mesh=geom, mass=str(shovel_mass),
                          **collision)
        else:
            shovel = ET.SubElement(body, "body", name=f"{team}_lift",
                                   pos=numbers((SHOVEL_HINGE_X, 0, -.015)))
            ET.SubElement(shovel, "joint", name=f"{team}_lift", axis="0 -1 0",
                          range=f"-.02 {STOW + .01}", damping=".028", armature=".0003")
            geom = mesh(assets, f"{team}_blade", LIFT_BLADE, tread * 1.94)
            ET.SubElement(shovel, "geom", name=geom, type="mesh", mesh=geom, mass=str(shovel_mass), **collision)
        direction = 1 if robot.assist == "front" else -1
        reference_ramp = starship and robot.assist == "rear"
        ramp = DEKE_REAR_RAMP if reference_ramp else ASSIST
        profile = [(direction * x, z) for x, z in ramp]
        geom = mesh(assets, f"{team}_assist", profile, DEKE_REAR_RAMP_WIDTH if reference_ramp else .023)
        for side in ((0,) if reference_ramp else (-1, 1)):
            ET.SubElement(body, "geom", name=f"{team}_assist_{side}", type="mesh",
                          mesh=geom, pos=numbers((0, side * (tread - .015), 0)),
                          mass=".10" if reference_ramp else ".05", priority="1",
                          friction=".10 .001 .0001", **collision)
        if starship:
            # These contacts restore the guards above the deck. Their mass is
            # already included in the chassis lump, so don't add it again.
            for guard, vertices in reference_2026.UPPER_GUARDS.items():
                name = f"{team}_{guard}"
                if guard == "guard_front":
                    # The fill and guard share one contact hull so the seam cannot catch a blade.
                    half_width = reference_2026.FRONT_GUARD_FILL_WIDTH / 2
                    vertices += tuple((x, y, z) for y in (-half_width, half_width)
                                      for x, z in reference_2026.FRONT_GUARD_FILL_PROFILE)
                ET.SubElement(assets, "mesh", name=name, vertex=numbers(v for row in vertices for v in row))
                ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, mass="0", **collision)
            add_side_rangefinder_guards(body, team, collision)
            if include_optics:
                add_reference_hardware(assets, contacts, body, team, robot, collision)
                add_wires(body, team, robot.cables, (), detect_contact=True)
                add_debris(world, body, team, robot)
    if raw_camera:
        for team, robot in zip(TEAMS, robots):
            add_cameras(world.find(f"body[@name='{team}']"), team, robot)
    return ET.tostring(root, encoding="unicode")


_MOUNT_CACHE_SIZE = 8
_mount_cache = OrderedDict()


def validate_articulation(robots, *, issues=None, inspected_bounds=None):
    fixtures = {}
    hardware_checks = set()
    cache_keys = {}
    for team, robot in zip(TEAMS, robots):
        if not robot.hardware:
            continue
        cached = None
        if issues is None and inspected_bounds is None:
            # Use the complete parsed input, including the side. The cache is
            # scoped to the current engine process and never reads user files.
            key = team, sha256(pickle.dumps(robot, protocol=5)).digest()
            cache_keys[team] = key
            cached = _mount_cache.get(key)
        if cached is None:
            hardware_checks.add(team)
        else:
            fixtures.update(deepcopy(cached))
    if not hardware_checks and not any(r.adc_mount_parts or (r.design is not None and r.shovel == "lift")
                                       for r in robots):
        return fixtures
    xml = ET.fromstring(scene(robots, include_optics=False, issues=issues))
    ET.SubElement(xml.find("option"), "flag", filterparent="disable")
    xml.remove(xml.find("contact"))  # The inspection model omits the arena surfaces.
    world = xml.find("worldbody")
    for item in list(world):
        if item.tag != "body" or item.get("name") not in TEAMS:
            world.remove(item)
    # In the match a car does not collide with its own parts. Check those pairs here.
    for geom in world.iter("geom"):
        if geom.get("group") != "5" or "_blade_contact_" in geom.get("name", ""):
            geom.set("contype", "1")
            geom.set("conaffinity", "1")
    for team, robot in zip(TEAMS, robots):
        if robot.hardware:
            chassis = world.find(f"body[@name='{team}']")
            add_wires(chassis, team, robot.hardware.cables, robot.design.hinge)
            add_sensor_housings(xml.find("asset"), chassis, team, robot, 5)
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"), sensor_cad.mesh_files(xml))
    data = mj.MjData(model)
    for t, x in zip(TEAMS, (-1., 1.)):
        data.joint(f"{t}_joint").qpos[0] = x
    validated = {}
    for team, robot in zip(TEAMS, robots):
        if team in hardware_checks:
            checked = validate_hardware(model, data, team, robot, issues=issues, inspected_bounds=inspected_bounds)
            fixtures.update(checked)
            if team in cache_keys:
                validated[cache_keys[team]] = deepcopy(checked)
        if robot.adc_mount_parts:
            fixtures.update(validate_reference_adc_mounts(model, data, team, robot, issues))
        if robot.design is None or robot.shovel != "lift":
            continue
        hinge_id = model.body(f"{team}_lift").id
        design = robot.design
        fixed_bearings = {model.geom(f"{team}_part_{i}").id: index
                          for index, bearing in enumerate(design.shovel_bearings)
                          for i in (*bearing.outer, *bearing.clamp, *bearing.screws)}
        min_penetration = MOUNT_GAP if fixed_bearings else .002
        blades = [(f"design.parts[{i}]", part.vertices()) for i, part in enumerate(design.parts)
                  if part.frame == "shovel"]
        if robot.passive_shovel:
            blades.append(("reference shovel", reference_2025.one_piece_geometry()[0]))
        # Keep the original poses and add samples for blades whose tips
        # travel more than 3 mm between them.
        blade_radius = max((math.hypot(x, z) for _, points in blades for x, _, z in points), default=0.)
        subdivisions = max(1, math.ceil(blade_radius * design.stowed_angle / (.003 * 30)))
        for angle in np.linspace(0., design.stowed_angle, 30 * subdivisions + 1):
            degrees = math.degrees(angle)
            for name, points in blades:
                bottom = min(moved(p, design.hinge, angle)[2] for p in points)
                excess = -.025-design.radius-.001-bottom
                if excess > 0.:
                    report(issues, f"{robot.name}: shovel penetrates the floor at {degrees:.0f} degrees; "
                           f"{name} exceeds vertical clearance toward -Z (down) by {excess*1000:.3f} mm",
                           key=(team, name, "shovel floor clearance"))
            data.joint(f"{team}_lift").qpos[:] = angle
            mj.mj_forward(model, data)
            for contact in data.contact:
                if contact.dist >= -min_penetration or hinge_id not in model.geom_bodyid[contact.geom]:
                    continue
                a, b = contact.geom
                if a in fixed_bearings or b in fixed_bearings:
                    fixed, moving = (a, b) if a in fixed_bearings else (b, a)
                    number = fixed_bearings[fixed]
                    part = model.geom(moving).name.removeprefix(team+"_")
                    report(issues, f"{robot.name}: {part} intersects the fixed hardware of "
                           f"design.hinge.bearings[{number}] at {degrees:.0f} degrees",
                           key=(team, number, moving, "bearing clearance"))
                elif contact.dist < -.002:
                    pair = tuple(sorted(model.geom(g).name.removeprefix(team+"_") for g in (a, b)))
                    report(issues, f"{robot.name}: shovel intersects chassis or wheels at {degrees:.0f} degrees "
                           f"({pair[0]} and {pair[1]})", key=(team, pair, "shovel sweep"))
    _mount_cache.update(validated)
    while len(_mount_cache) > _MOUNT_CACHE_SIZE:
        _mount_cache.popitem(last=False)
    return fixtures


def mount_surfaces(shape, size, radius):
    # Pair the coordinates of each cell in the face's sampling grid.
    grid = np.stack(np.meshgrid(MOUNT_GRID, MOUNT_GRID), axis=-1).reshape(-1, 2)
    if shape == mj.mjtGeom.mjGEOM_CYLINDER:
        disk = grid[np.sum(grid**2, axis=1) <= 1.] * size[0]
        for side in (-1., 1.):
            yield (np.column_stack((disk, np.full(len(disk), side * size[1]))),
                   (0., 0., side), math.pi * size[0]**2 / len(disk))
        angles = np.arange(48) * (math.tau / 48)
        normals = np.repeat(np.column_stack((np.cos(angles), np.sin(angles), np.zeros(48))),
                            len(MOUNT_GRID), axis=0)
        points = normals * size[0]
        points[:, 2] = np.tile(MOUNT_GRID * size[1], len(angles))
        yield points, normals, 4 * math.pi * size[0] * size[1] / len(points)
        return
    for axis in range(3):
        tangents = [i for i in range(3) if i != axis]
        spans = size[tangents].copy()
        if axis < 2:
            spans[0] -= radius
        patch = grid * spans
        if axis == 2 and radius:
            corner = np.maximum(0., np.abs(patch) - (spans - radius))
            patch = patch[np.sum(corner**2, axis=1) <= radius**2]
        points = np.empty((len(patch), 3))
        points[:, tangents] = patch
        for side in (-1., 1.):
            normal = np.zeros(3)
            normal[axis] = side
            points[:, axis] = side * size[axis]
            yield points.copy(), normal, 4 * np.prod(spans) / len(grid)


def support_ray(model, data, point, direction, support):
    return geom_ray(mj, model, data, support, point, direction)


def capsule_crosses_box(data, model, obstacle, a, b, radius):
    """Test the full core segment against a rotated box, with the jacket radius."""
    center, rotation = data.geom_xpos[obstacle], data.geom_xmat[obstacle].reshape(3, 3)
    start, delta = (a - center) @ rotation, (b - a) @ rotation
    half = model.geom_size[obstacle]
    breaks = [0., 1.]
    for coordinate, speed, extent in zip(start, delta, half):
        if speed:
            breaks.extend(t for face in (-extent, extent) if 0. < (t := (face-coordinate)/speed) < 1.)
    breaks.sort()
    # Between the six face planes, the squared distance is one quadratic.
    limit = (radius - WIRE_PENETRATION)**2
    for low, high in zip(breaks, breaks[1:]):
        midpoint = start + ((low + high) / 2) * delta
        outside = abs(midpoint) > half
        slope = delta[outside]
        face = np.copysign(half[outside], midpoint[outside])
        intercept = start[outside] - face
        speed_sq = float(slope @ slope)
        t = min(high, max(low, -float(intercept @ slope) / speed_sq)) if speed_sq else low
        gap = np.maximum(abs(start + t * delta) - half, 0.)
        if float(gap @ gap) < limit:
            return True
    return False


def wire_crosses_geom(model, data, wire, obstacle, a, b):
    if model.geom_type[wire] == mj.mjtGeom.mjGEOM_CAPSULE and model.geom_type[obstacle] == mj.mjtGeom.mjGEOM_BOX:
        # MuJoCo's capsule-box distance can miss a crossing when the rounded
        # ends are clear of both faces of a thin plate.
        return capsule_crosses_box(data, model, obstacle, a, b, model.geom_size[wire, 0])
    if mj.mj_geomDistance(model, data, wire, obstacle, 0., None) < -WIRE_PENETRATION:
        return True
    # A finite centreline test also covers through-crossings in convex
    # profiles and cylinders. Cast from outside both ends of the solid.
    return segment_crosses_geom(model, data, obstacle, a, b)


def segment_crosses_geom(model, data, obstacle, a, b):
    offset = b - a
    span = float(np.linalg.norm(offset))
    if span < 1e-9:
        return False
    direction = offset / span
    projection = float((data.geom_xpos[obstacle] - a) @ direction)
    reach = model.geom_rbound[obstacle] + .001
    first, last = projection - reach, projection + reach
    entry = support_ray(model, data, a + first*direction, direction, obstacle)
    if entry < 0. or first + entry > span:
        return False
    leave = support_ray(model, data, a + last*direction, -direction, obstacle)
    return leave >= 0. and last - leave >= 0.


def tie_clearance(model, data, aabbs, target_ids, points, across, width, thickness):
    """Find a solid crossed by the band's centre and edge rays."""
    low, high = aabbs
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        normal = np.cross(b - a, across)
        normal /= np.linalg.norm(normal)
        samples = ((np.array([-1., 0., 1.])[:, None] * (width/2 - WIRE_PENETRATION)) @ across[None, :])
        offsets = ((np.array([-1., 0., 1.])[:, None] * (thickness/2 - WIRE_PENETRATION)) @ normal[None, :])
        offsets = (samples[:, None] + offsets).reshape(-1, 3)
        extent = np.max(np.abs(offsets), axis=0)
        obstacles = target_ids[np.all((low[target_ids] <= np.maximum(a, b)+extent)
                                      & (high[target_ids] >= np.minimum(a, b)-extent), axis=1)]
        for obstacle in obstacles:
            if any(segment_crosses_geom(model, data, obstacle, a+d, b+d) for d in offsets):
                return obstacle
    return None


def connected_parts(design, indices, roots, housings=()):
    graph = contact_graph({index: design.parts[index] for index in indices}, MOUNT_GAP, housings, design.plate_seams)
    return reachable(graph, roots)


def motor_housing_hulls(model, data, body, motor_parts):
    body_axes = data.xmat[body].reshape(3, 3)
    for pieces in motor_parts.values():
        housing = []
        for index in deke.HOUSING_SECTIONS:
            gid = pieces[index]
            mesh = model.geom_dataid[gid]
            vertex = model.mesh_vertadr[mesh]
            face = model.mesh_faceadr[mesh]
            rotation = data.geom_xmat[gid].reshape(3, 3)
            center = data.geom_xpos[gid] - data.xpos[body]
            vertices = model.mesh_vert[vertex:vertex+model.mesh_vertnum[mesh]]
            vertices = (vertices @ rotation.T + center) @ body_axes
            triangles = vertices[model.mesh_face[face:face+model.mesh_facenum[mesh]]]
            housing.append(ConvexHull(vertices, triangles))
        yield housing


def geom_aabbs(model, data):
    """Conservative world boxes for the current rigid links and wire capsules."""
    axes = data.geom_xmat.reshape(-1, 3, 3)
    local = model.geom_aabb
    centers = data.geom_xpos + np.einsum("nij,nj->ni", axes, local[:, :3])
    radii = np.einsum("nij,nj->ni", np.abs(axes), local[:, 3:])
    return centers - radii, centers + radii


def aabb_candidates(bounds, geom, candidates, gap=0.):
    low, high = bounds
    padding = gap + 1e-9
    overlaps = np.all((low[candidates] <= high[geom] + padding)
                      & (high[candidates] >= low[geom] - padding), axis=1)
    return candidates[overlaps]


def report_wire_crossing(issues, team, robot, cable, label, angle, segment, a, b):
    first, last = (", ".join(f"{coordinate*1000:.1f}" for coordinate in point) for point in (a, b))
    report(issues, f"{robot.name}: wire {cable.source} -> {cable.target} crosses {label} "
           f"at {math.degrees(angle):.1f}° shovel angle. "
           f"Segment {segment} from [{first}] to [{last}] in body coordinates (mm)",
           key=(team, cable.target, label, "wire intersection"))


def check_wire_sweep(model, data, team, robot, segments, targets, swept, issues):
    design = robot.design
    hinge = design.hinge
    joint = data.joint(f"{team}_lift")
    blade_body = model.body(f"{team}_lift").id
    blade_bodies = {blade_body}
    for body in range(blade_body + 1, model.nbody):
        if model.body_parentid[body] in blade_bodies:
            blade_bodies.add(body)
    on_blade = np.isin(model.geom_bodyid, tuple(blade_bodies))
    half_interval = design.stowed_angle / 60
    low, high = swept
    targets_ids = np.fromiter(targets, dtype=np.intp)
    moving_targets = targets_ids[on_blade[targets_ids]]
    offset = data.geom_xpos[moving_targets] - data.xpos[blade_body]
    padding = (np.linalg.norm(offset, axis=1) + model.geom_rbound[moving_targets]) * half_interval
    low[moving_targets] -= padding[:, None]
    high[moving_targets] += padding[:, None]

    checks = []
    max_motion = 0.
    for cable, (start, end), ids in segments:
        for j, (gid, first, last) in enumerate(zip(ids, cable.points, cable.points[1:])):
            a_moving, b_moving = first.frame == "shovel", last.frame == "shovel"
            a_radius, b_radius = (
                math.hypot(p.pos[0], p.pos[2]) if moves else math.hypot(p.pos[0] - hinge[0], p.pos[2] - hinge[2])
                for p, moves in ((first, a_moving), (last, b_moving))
            )
            pad = max(a_radius if a_moving else 0., b_radius if b_moving else 0.) * half_interval
            # The ribbon can also rotate around its own centreline.
            pad += cable.ribbon_width
            low[gid] -= pad
            high[gid] += pad
            nearby = aabb_candidates(swept, gid, targets_ids)
            if a_moving == b_moving:
                nearby = nearby[on_blade[nearby] != a_moving]
            nearby = np.fromiter(
                (other for other in nearby if not ((j == 0 and other in start) or (j == len(ids)-1 and other in end))),
                dtype=np.intp)
            if len(nearby):
                if np.any(on_blade[nearby] != a_moving):
                    max_motion = max(max_motion, a_radius)
                if np.any(on_blade[nearby] != b_moving):
                    max_motion = max(max_motion, b_radius)
                checks.append((cable, j, gid, nearby))
    subdivisions = math.ceil(max_motion * 2 * half_interval / WIRE_SWEEP_TRAVEL)
    if subdivisions <= 1:
        return

    cables = dict.fromkeys(cable for cable, _, _, _ in checks)
    body = model.body(team).id
    center, axes = data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()
    # Use only the supplemental poses. Mount supports and other static checks
    # retain their normal inspection schedule.
    for step in range(1, 30 * subdivisions):
        if step % subdivisions == 0:
            continue
        angle = design.stowed_angle * step / (30 * subdivisions)
        joint.qpos[:] = angle
        paths = {cable: np.asarray(route_points(cable, hinge, angle)) for cable in cables}
        for cable, j, gid, _ in checks:
            move_wire_segment(model, gid, *paths[cable][j:j+2])
        mj.mj_kinematics(model, data)
        bounds = geom_aabbs(model, data)
        world_paths = {cable: points @ axes.T + center for cable, points in paths.items()}
        for cable, j, gid, nearby in checks:
            for other in aabb_candidates(bounds, gid, nearby):
                label = targets[other]
                if issues is not None and (team, cable.target, label, "wire intersection") in issues:
                    continue
                if wire_crosses_geom(model, data, gid, other, *world_paths[cable][j:j+2]):
                    report_wire_crossing(issues, team, robot, cable, label, angle, j, *paths[cable][j:j+2])

    joint.qpos[:] = design.stowed_angle
    paths = {cable: route_points(cable, hinge, design.stowed_angle) for cable in cables}
    for cable, j, gid, _ in checks:
        move_wire_segment(model, gid, *paths[cable][j:j+2])
    mj.mj_kinematics(model, data)


def required_wire_slack(cable, hinge, angles, lengths):
    installed = lengths[0]
    amount = max(lengths) - installed
    available = cable.slack + .001
    if not hinge or amount > available:
        return amount
    # Any endpoint on a rotating link stays within r * delta_angle² / 8
    # of the straight chord. Only segments joining different links change
    # length. Norm convexity gives an upper bound on their total length.
    curvature = sum(math.hypot(*moving.pos[::2])
                    for a, b in zip(cable.points, cable.points[1:]) if a.frame != b.frame
                    for moving in (a if a.frame == "shovel" else b,))
    if not curvature:
        return amount
    intervals = list(zip(angles, angles[1:], lengths, lengths[1:]))
    while intervals:
        a, b, first, last = intervals.pop()
        upper = max(first, last) - installed + curvature * (b-a)**2 / 8
        if upper <= available + WIRE_PENETRATION:
            continue
        angle = (a+b)/2
        middle = wire_length(route_points(cable, hinge, angle))
        amount = max(amount, middle - installed)
        if amount > available:
            return amount
        intervals.extend(((a, angle, first, middle), (angle, b, middle, last)))
    return amount


def check_screw_seats(model, data, device, gid, points, axis, supports, issues, *, seat_radius=.0022, flush=False,
                      shared_supports=()):
    rot = data.geom_xmat[gid].reshape(3, 3)
    forward = rot @ axis
    tangent = np.eye(3)[np.argmin(abs(forward))]
    u = np.cross(forward, tangent)
    u /= np.linalg.norm(u)
    v = np.cross(forward, u)
    ring = seat_radius * np.array([u, -u, v, -v])
    probes = ((MOUNT_GAP, -forward, 2 * MOUNT_GAP),) if flush else (
        (.006, -forward, .010), (-.006, forward, .010))
    seats = [(support,) for support in supports] + list(shared_supports)
    for index, point in enumerate(points, 1):
        center = data.geom_xpos[gid] + rot @ point
        seated = any(all(any(0. <= support_ray(model, data, center + offset + start * forward,
                                              direction, support) <= reach for support in seat) for offset in ring)
                     for seat in seats for start, direction, reach in probes)
        if not seated:
            report(issues, f"{device}: all screw seats require supporting structure; hole {index} is unsupported")


def mesh_screw_axes(model, gid, holes, axis=(0., 0., 1.)):
    mesh = model.geom_dataid[gid]
    rot = rotation_matrix(model.mesh_quat[mesh])
    return (np.asarray(holes) - model.mesh_pos[mesh]) @ rot, np.asarray(axis) @ rot


def validate_reference_adc_mounts(model, data, team, robot, issues):
    mj.mj_kinematics(model, data)
    parts = {i: model.geom(f"{team}_part_{i}").id for i, p in enumerate(robot.design.parts) if p.frame == "body"}
    attached = connected_parts(robot.design, parts, (0,))
    fixtures = {}
    for device, pair in robot.adc_mount_parts:
        label = f"{robot.name}: {device}"
        gid = model.geom(f"{team}_sensor_{device}").id
        if not all(index in attached for index in pair):
            report(issues, f"{label}: screw bracket is disconnected from the chassis")
        points, axis = mesh_screw_axes(model, gid, ADC_SCREWS)
        check_screw_seats(model, data, label, gid, points, axis, [parts[i] for i in pair], issues)
        fixtures[team, device] = Fixture("adc", {}, None, method="screws")
    return fixtures


def clamped_ring_patches(model, data, barrel, supports, fastening):
    # Both nuts must bear on opposite sides of the same chassis material.
    # Sampling the annulus permits a drilled bracket or an open fork.
    center = data.geom_xpos[barrel]
    rotation = data.geom_xmat[barrel].reshape(3, 3)
    r0, r1 = fastening["bore_radius"], fastening["outer_radius"]
    radius = (r0 + r1)/2
    sample_count = 48
    area = math.pi*(r1*r1-r0*r0)/sample_count
    faces = np.array(fastening["axial_centers"]) + np.array([-.5,.5])*fastening["thickness"]
    samples, covered = {}, []
    for angle in np.arange(sample_count)*(math.tau/sample_count):
        radial = np.array([math.cos(angle), math.sin(angle)])
        points = [np.array([*(radius*radial), z]) for z in faces]
        normals = [np.array([0., 0., sign]) for sign in (-1., 1.)]
        for support in supports:
            hits = []
            for point, normal in zip(points, normals):
                origin = center + rotation @ (point - MOUNT_OVERLAP*normal)
                hits.append(support_ray(model, data, origin, rotation @ normal, support))
            if not all(0. <= hit <= MOUNT_OVERLAP + MOUNT_GAP for hit in hits):
                continue
            positions, axes, areas = samples.setdefault(model.geom(support).name, ([], [], []))
            positions.extend(points)
            axes.extend(normals)
            areas.extend((area, area))
            covered.append(radial)
            break
    if len(covered) < sample_count/4 or np.linalg.norm(np.mean(covered, axis=0)) > .75:
        return {}
    return {key: tuple(map(np.asarray, values)) for key, values in samples.items()}


def captive_yellow_probe(patches):
    # Both axial ends must be retained as well as two opposite sides. Merely
    # resting in a hole or between two flat plates leaves an escape direction.
    faces = seating_faces(patches)
    radial = faces[abs(faces[:, 2]) < .35]
    return (np.any(faces[:, 2] > .9) and np.any(faces[:, 2] < -.9)
            and np.any(radial @ radial.T < -.9))


def mount_owners(model, data, nearby, starts, directions, possible, length):
    if (native := native_backend()) is not None:
        return native.mount_owners(model, data, nearby, starts, directions, possible, length)
    owners = np.full(len(starts), -1, dtype=np.int32)
    distances = np.full(len(starts), length)
    for i in np.flatnonzero(possible.any(axis=1)):
        for geom in nearby[possible[i]]:
            distance = support_ray(model, data, starts[i], directions[i], geom)
            if 0. <= distance <= distances[i] and (owners[i] < 0 or distance < distances[i] - 1e-10):
                owners[i], distances[i] = geom, distance
    return owners, distances


def mount_patches(model, data, geom, supports, radius=0., primary=None, stops=None, offset=None, *,
                  aabbs=None, bonded_supports=()):
    """Map actual areas and locations of contact to supports in the inspection model."""
    max_gap = .002 if stops is not None else MOUNT_GAP
    if aabbs is not None:
        supports = aabb_candidates(aabbs, geom, np.asarray(supports, dtype=np.intp), max_gap)
    nearby = [g for g in supports if mj.mj_geomDistance(model, data, geom, g, 2 * max_gap, None)
              <= max_gap]
    if not nearby:
        return {}, False
    nearby.sort(key=lambda g: (g != primary, g))
    nearby = np.asarray(nearby, dtype=np.intp)
    lows, highs = aabbs if aabbs is not None else geom_aabbs(model, data)
    support_low, support_high = lows[nearby], highs[nearby]
    rotation = data.geom_xmat[geom].reshape(3, 3)
    center = data.geom_xpos[geom]

    def trace(points, normals):
        directions = normals @ rotation.T
        starts = center + points @ rotation.T - MOUNT_OVERLAP * directions
        length = MOUNT_OVERLAP + max_gap
        ends = starts + directions * length
        # A support outside the finite ray's box cannot own this sample.
        # Keep original support order and include roundoff at box boundaries.
        ray_low = np.minimum(starts, ends) - 1e-9
        ray_high = np.maximum(starts, ends) + 1e-9
        possible = ((ray_low[:, None, 0] <= support_high[:, 0]) & (ray_high[:, None, 0] >= support_low[:, 0]))
        for axis in (1, 2):
            possible &= ((ray_low[:, None, axis] <= support_high[:, axis]) &
                         (ray_high[:, None, axis] >= support_low[:, axis]))
        return mount_owners(model, data, nearby, starts, directions, possible, length)

    def refine(points, normal, owner):
        tangents = [axis for axis in range(3) if normal[axis] == 0.]
        axes = narrow_contact_axes(points, tangents)
        if not axes:
            return points, 1
        # Centres on one line can still represent a finite contact area.
        # Recheck smaller cells against the same physical support.
        subdivisions = 9
        offsets = np.zeros((subdivisions**len(axes), 3))
        pitch = 2 * model.geom_size[geom][axes] / len(MOUNT_GRID)
        strip = (np.arange(subdivisions) + .5) / subdivisions - .5
        grid = np.meshgrid(*[strip * width for width in pitch])
        offsets[:, axes] = np.stack(grid, axis=-1).reshape(-1, len(axes))
        candidates = (points[:, None] + offsets).reshape(-1, 3)
        owners, distances = trace(candidates, np.broadcast_to(normal, candidates.shape))
        seated = (owners == owner) & (distances <= MOUNT_OVERLAP + MOUNT_GAP)
        return candidates[seated], len(offsets)

    samples = {}
    mounted = False
    shape = model.geom_type[geom]
    if shape == mj.mjtGeom.mjGEOM_MESH:
        surfaces = mesh_mount_surfaces(model, geom)
    else:
        surfaces = mount_surfaces(shape, model.geom_size[geom], radius)
    for points, normals, cell_area in surfaces:
        normals = np.broadcast_to(normals, points.shape)
        owners, distances = trace(points, normals)
        seated = (owners >= 0) & (distances <= MOUNT_OVERLAP + MOUNT_GAP)
        refined = np.zeros(len(points), dtype=bool)
        if bonded_supports and shape == mj.mjtGeom.mjGEOM_BOX and not radius:
            for owner in sorted(bonded_supports):
                selected = seated & (owners == owner)
                if not selected.any():
                    continue
                patch, divisor = refine(points[selected], normals[0], owner)
                if divisor != 1:
                    positions, axes, areas = samples.setdefault(model.geom(owner).name, ([], [], []))
                    positions.extend(patch if offset is None else patch + offset)
                    axes.extend(np.broadcast_to(normals[0], patch.shape))
                    areas.extend([cell_area / divisor] * len(patch))
                    refined |= selected
        for i in np.flatnonzero((owners >= 0) & ~refined):
            name = model.geom(owners[i]).name
            bucket = samples if seated[i] else stops
            positions, axes, areas = bucket.setdefault(name, ([], [], []))
            positions.append(points[i].copy() if offset is None else points[i] + offset)
            axes.append(normals[i])
            areas.append(cell_area)
        mounted |= seated.sum() >= len(points) * MOUNT_FACE_FRACTION
    return {key: tuple(map(np.asarray, values)) for key, values in samples.items()}, mounted


def mesh_mount_surfaces(model, geom):
    # Uniform area sampling on CAD triangles leaves screw holes and recesses open.
    mesh = model.geom_dataid[geom]
    v = model.mesh_vertadr[mesh]
    f = model.mesh_faceadr[mesh]
    triangles = model.mesh_vert[v + model.mesh_face[f:f+model.mesh_facenum[mesh]]].astype(float)
    edges = triangles[:, 1:] - triangles[:, :1]
    cross = np.cross(edges[:, 0], edges[:, 1])
    twice_area = np.linalg.norm(cross, axis=1)
    cdf = np.cumsum(twice_area)
    total = cdf[-1] / 2
    count = max(384, min(4096, math.ceil(total / .0015**2)))
    idx = np.arange(count) + .5
    which = np.searchsorted(cdf, idx * cdf[-1] / count)
    u, v = np.sqrt((idx * .754877666) % 1), (idx * .569840291) % 1
    points = (triangles[which, 0] + (u * (1-v))[:, None] * edges[which, 0]
              + (u * v)[:, None] * edges[which, 1])
    normals = cross[which] / twice_area[which, None]
    axis = np.argmax(np.abs(normals), axis=1)
    group = (axis+1) * np.sign(normals[np.arange(count),axis])
    for direction in np.unique(group):
        keep = group == direction
        yield points[keep], normals[keep], total / count


def inspection_overlap(model, data, first, second, tolerance):
    distance = mj.mj_geomDistance(model, data, first, second, 0., None)
    if distance < -tolerance:
        return True
    if distance != 0.:
        return False

    def inscribed_radius(geom):
        kind, size = model.geom_type[geom], model.geom_size[geom]
        if kind == mj.mjtGeom.mjGEOM_BOX:
            return min(size)
        if kind == mj.mjtGeom.mjGEOM_CYLINDER:
            return min(size[:2])
        if kind != mj.mjtGeom.mjGEOM_MESH:
            return 0.
        center = data.geom_xpos[geom]
        reach = model.geom_rbound[geom] + .001
        axes = np.eye(3)
        radii = [reach - support_ray(model, data, center + reach*axis, -axis, geom)
                 for axis in (*axes, *(-axes))]
        if any(radius <= 0. or radius > reach for radius in radii):
            return 0.
        # The convex hull of these six surface points contains an
        # octahedron and therefore a sphere of at least this radius.
        return min(radii) / math.sqrt(3.)

    # Coincident support vertices can produce a false zero distance.
    # Intersecting inscribed spheres certify genuine penetration.
    center_gap = math.dist(data.geom_xpos[first], data.geom_xpos[second])
    if center_gap + tolerance >= model.geom_rbound[first] + model.geom_rbound[second]:
        return False
    first_radius, second_radius = inscribed_radius(first), inscribed_radius(second)
    return min(first_radius, second_radius) > 0. and first_radius + second_radius - center_gap > tolerance


def validate_hardware(model, data, team, robot, *, issues=None, inspected_bounds=None):
    design = robot.design
    fixtures = {}
    fasteners = robot.hardware.fasteners

    def method(device):
        if device in robot.hardware.standoffs:
            return "nylon_standoffs"
        return fasteners.get(device, {}).get("method")

    def geom(name):
        return model.geom(f"{team}_{name}").id

    modules = {module.id: geom(f"hardware_{module.id}") for module in robot.hardware.modules}
    structures = {geom(f"part_{i}"): f"design.parts[{i}]" for i, _ in enumerate(design.parts)}
    # Through-bolted parts sit in the bores of their own board. Its collision envelope
    # includes tall terminals, so overlap with that one envelope is expected.
    fittings = {geom(f"part_{i}"): name for name, mount in robot.hardware.standoffs.items()
                for i in range(mount.first_part, mount.first_part + 3*len(mount.holes))}
    factors = {f"{team}_part_{i}": support_factor(part) for i, part in enumerate(design.parts)}
    wheels = {geom(f"{axle}_{side}"): f"{axle}_{side} tire"
              for axle in ("front", "rear") for side in ("left", "right")}
    motor_parts = {channel: tuple(geom(f"{channel}_motor_{i}") for i in range(len(deke.motor_hulls())))
                   for channel in WHEEL_CHANNELS}
    motor_labels = {gid: "motor/"+channel for channel, pieces in motor_parts.items() for gid in pieces}
    obstacles = structures | wheels | motor_labels
    motor_clearances = {}
    for channel, pieces in motor_parts.items():
        own_wheel = geom(channel)
        for gid in pieces:
            # The shaft is seated in its own wheel. Check the other motor pairs once.
            motor_clearances[gid] = np.fromiter(
                (other for other in obstacles if other not in pieces
                 and not (other in motor_labels and other > gid)
                 and not (other == own_wheel and gid == pieces[-1])), dtype=np.intp)
    targets = obstacles | {gid: name for name, gid in modules.items()}
    if design.hinge:
        data.joint(f"{team}_lift").qpos[:] = 0.
    mj.mj_kinematics(model, data)
    aabbs = geom_aabbs(model, data)
    structure_ids = np.fromiter(structures, dtype=np.intp)
    target_ids = np.fromiter(targets, dtype=np.intp)
    fixed_parts = {i: gid for i, part in enumerate(design.parts) if part.frame == "body"
                   and (gid := geom(f"part_{i}")) not in fittings}
    for wheel, wheel_name in wheels.items():
        for part in aabb_candidates(aabbs, wheel, structure_ids):
            if inspection_overlap(model, data, wheel, part, MOUNT_OVERLAP):
                report(issues, f"{robot.name}: {wheel_name} intersects {structures[part]}")
    drive_mount = next(module.mount for module in robot.hardware.modules if module.id == "drive")
    motor_housings = motor_housing_hulls(model, data, model.body(team).id, motor_parts)
    bearings = design.shovel_bearings
    bearing_parts = {i for bearing in bearings for i in (*bearing.outer, *bearing.clamp)}
    bearing_screws = {i for bearing in bearings for i in bearing.screws}
    connected = connected_parts(design, (i for i in fixed_parts if i not in bearing_screws),
                                (drive_mount,), motor_housings)
    if bearings:
        chassis_parts = np.fromiter((gid for i, gid in fixed_parts.items()
                                     if i not in bearing_parts and i not in bearing_screws), dtype=np.intp)
        for index, bearing in enumerate(bearings):
            label = f"design.hinge.bearings[{index}]"
            if bearing.outer[0] not in connected or bearing.mount not in connected:
                report(issues, f"{robot.name}: {label} screw mount must be attached to the chassis")
            for i in (*bearing.outer, *bearing.clamp):
                gid = fixed_parts[i]
                if any(inspection_overlap(model, data, gid, other, MOUNT_GAP)
                       for other in aabb_candidates(aabbs, gid, chassis_parts)):
                    report(issues, f"{robot.name}: {label} clamp overlaps a chassis part")
                    break
            # Only the shank passes through its prescribed flange and seat.
            # Heads and nuts sit against their surfaces and need free space.
            bore = {fixed_parts[i] for i in (*design.mounting_parts(bearing.mount), bearing.clamp[-1])}
            shanks = bearing.screws[::3]
            neighbors = np.fromiter((gid for i, gid in fixed_parts.items() if i not in bearing.screws),
                                    dtype=np.intp)
            for i in bearing.screws:
                gid = fixed_parts[i]
                for other in aabb_candidates(aabbs, gid, neighbors):
                    if i in shanks and other in bore:
                        continue
                    if inspection_overlap(model, data, gid, other, MOUNT_GAP):
                        report(issues, f"{robot.name}: {label} screw or locknut intersects {structures[other]}",
                               key=(team, index, other, "bearing screw clearance"))
    floor = -.025 - design.radius
    vertical_limits = ((floor-.001, math.inf),)
    module_seats = {module.id: [fixed_parts[index] for index in design.mounting_parts(module.mount)]
                    for module in robot.hardware.modules}
    for module in robot.hardware.modules:
        if module.mount not in connected:
            report(issues, f"{robot.name}: {module.id} uses a mount disconnected from the chassis")
        gid = modules[module.id]
        separation = min(mj.mj_geomDistance(model, data, gid, mount, 2 * MOUNT_GAP, None)
                         for mount in module_seats[module.id])
        if separation > MOUNT_GAP and module.id not in robot.hardware.standoffs:
            report(issues, f"{robot.name}: {module.id} does not touch its mount design.parts[{module.mount}]")
        bounds = mounted_bounds(module.pos, module.size, module.roll, module.pitch, module.yaw)
        check_envelope(issues, module.id, bounds[2:], vertical_limits,
                       "the vehicle's vertical clearance", axes=BODY_AXES[2:])
        for obstacle in aabb_candidates(aabbs, gid, target_ids):
            if obstacle == gid or fittings.get(obstacle) == module.id:
                continue
            if inspection_overlap(model, data, gid, obstacle, MOUNT_OVERLAP):
                report(issues, f"{robot.name}: {module.id} overlaps {targets[obstacle]}")

    body_mounts = [fixed_parts[i] for i in connected]
    stops = {}
    checked_loops, occupied_slots = {}, []
    chassis = model.body(team).id

    def tie_mounts(device, gid, frame, patches, attached):
        choice = fasteners.get(device, {})
        if choice.get("method") != "cable_tie":
            return ()
        link = model.geom_bodyid[gid]
        link_axes = data.xmat[link].reshape(3, 3)
        axes = link_axes.T @ data.geom_xmat[gid].reshape(3, 3)
        center = (data.geom_xpos[gid] - data.xpos[link]) @ link_axes
        shape_center, half = model.geom_aabb[gid, :3], model.geom_aabb[gid, 3:]
        signs = np.array([(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
        housing = center + (shape_center + signs*half) @ axes.T
        results = []
        attached = set(attached)
        checked_loops[device] = []
        for number, loop in enumerate(choice["loops"], 1):
            try:
                mount = loop["mount"]
                if (mount >= len(design.parts) or not design.parts[mount].plate
                        or design.parts[mount].frame != frame or geom(f"part_{mount}") not in attached):
                    raise ValueError("mount must be an attached design.parts plate tile on the same link")
                indices = design.mounting_parts(mount)
                plate = [design.parts[index] for index in indices]
                if "cover" in loop:
                    index = loop["cover"]
                    if index >= len(design.parts) or geom(f"part_{index}") not in attached:
                        raise ValueError("cover must be attached to the same link")
                    name = f"{team}_part_{index}"
                    if name not in patches or not np.any(patches[name][1] @ axes[2] > .9):
                        raise ValueError("cover must bear against the top of the device")
                    envelope = np.vstack((housing, design.parts[index].vertices()))
                else:
                    envelope = housing
                slot_direction = np.subtract(loop["holes"][1]["pos"], loop["holes"][0]["pos"])
                layer = sum(existing_thickness for _, _, _, existing_thickness, existing_across
                            in checked_loops[device] if abs(slot_direction @ existing_across[:2]) > 1.e-8)
                path, axis, across, width, thickness, strength = fit_loop(loop, plate, envelope, layer=layer)
                slot_axes = np.stack((axis[:2], across[:2]))
                footprints = [rectangle((0., 0.), (thickness/2, width/2)) @ slot_axes + hole["pos"]
                              for hole in loop["holes"]]
                z = plate[0].pos[2]
                for old_frame, old_z, other in occupied_slots:
                    if old_frame == frame and abs(old_z-z) < plate[0].size[0]/2 and any(
                            section_contact(slot, other, np.vstack((slot_axes, section_axes(other))))
                            for slot in footprints):
                        raise ValueError("cable tie slots cannot be shared by overlapping bands")
                occupied_slots.extend((frame, z, slot) for slot in footprints)
                checked_loops[device].append((frame, path, width, thickness, across))
                middle = (path[2] + path[3])/2
                contact = np.array([middle + f*(path[3]-path[2]) + g*width*across
                                    for f in (-.4, 0., .4) for g in (-.4, .4)])
                factor = min(factors[f"{team}_part_{index}"] for index in indices)
                results.append(((contact-center) @ axes, axis @ axes, across @ axes, axes[2], strength*factor))
            except ValueError as error:
                report(issues, f"{robot.name}: {device} cable tie {number}: {error}")
        return tuple(results)

    for module in robot.hardware.modules:
        base = fixed_parts[module.mount]
        attachment = method(module.id)
        seat_names = {model.geom(mount).name for mount in module_seats[module.id]}
        bonded_supports = module_seats[module.id] if attachment in ("hook_loop", "hot_glue") else ()
        patches, _ = mount_patches(model, data, modules[module.id], body_mounts,
                                   primary=base, stops=stops.setdefault(module.id, {}), aabbs=aabbs,
                                   bonded_supports=bonded_supports)
        if attachment not in (None, "nylon_standoffs") and seat_names.isdisjoint(patches):
            report(issues, f"{robot.name}: {module.id} fastener requires contact with its seat")
        primary = next((name for name in patches if name in seat_names), model.geom(base).name)
        ties = tie_mounts(module.id, modules[module.id], "body", patches, body_mounts)
        fixtures[team, module.id] = Fixture(module.kind, patches, primary, factors, attachment,
                                           shared_seats=(seat_names,), ties=ties)
        if attachment == "screws":
            points = np.array([[x, y, -module.size[2]/2] for x, y in REGULATOR_24V_HOLES])
            check_screw_seats(model, data, module.id, modules[module.id], points, np.array([0., 0., 1.]), [],
                              issues, seat_radius=.0031, shared_supports=(module_seats[module.id],))
    plate_seats = {}
    for index in connected:
        if plate := design.parts[index].plate:
            plate_seats.setdefault(plate, []).append(fixed_parts[index])
    shared_seat_names = tuple(tuple(model.geom(gid).name for gid in seat) for seat in plate_seats.values())
    sensor_geoms = {}
    fitted_geoms = {}
    fitted_parent = {}
    board_terminals = {}
    optical_meshes = set()
    blade_parts = {i: geom(f"part_{i}") for i, part in enumerate(design.parts) if part.frame == "shovel"}
    # Missing hinge hardware is reported while parsing. Keep examining the
    # rest of the old configuration when collecting inspection diagnostics.
    attached_blade = list(blade_parts.values())
    if bearings:
        races = [tuple(blade_parts.pop(i) for i in bearing.inner) for bearing in bearings]
        blade_indices = {gid: index for index, gid in blade_parts.items()}
        blade_geoms = np.fromiter(blade_indices, dtype=np.intp)
        graph = contact_graph({i: design.parts[i] for i in blade_parts}, MOUNT_GAP, seams=design.plate_seams)
        hubs = [bearing.inner[0] for bearing in bearings]
        for index, (hub, race) in enumerate(zip(hubs, races)):
            attachments = {blade_indices[gid] for ring in race
                           for gid in aabb_candidates(aabbs, ring, blade_geoms, MOUNT_GAP)
                           if mj.mj_geomDistance(model, data, ring, gid, 2 * MOUNT_GAP, None) <= MOUNT_GAP}
            if not attachments:
                report(issues, f"{robot.name}: design.hinge.bearings[{index}] inner race must touch the shovel or a connecting arm")
            # One inner race is a continuous ring. Different races only transmit
            # torque together if the entrant's moving geometry connects them.
            graph[hub] = attachments
            for i in attachments:
                graph[i].add(hub)
        if not set(hubs).issubset(reachable(graph, hubs[:1])):
            report(issues, f"{robot.name}: all shovel bearing inner races must share one physically connected moving assembly")
        blade_connected = reachable(graph, hubs)
        attached_blade = [gid for race in races for gid in race]
        attached_blade.extend(gid for i, gid in blade_parts.items() if i in blade_connected)
        for index in sorted(blade_parts.keys() - blade_connected):
            report(issues, f"{robot.name}: design.parts[{index}] is disconnected from a shovel bearing")
    attached_body = body_mounts + list(modules.values())
    unsupported = []
    for sensor in robot.sensors:
        for housing in sensor_housings(sensor, design):
            gid = geom(f"sensor_{housing.id}")
            supports = attached_body if housing.frame == "body" else attached_blade
            radius = min(.0018, .12 * min(housing.size[:2])) if "rays" in sensor and len(housing.size) == 3 else 0.
            patches, mounted = mount_patches(model, data, gid, supports, radius,
                                             stops=stops.setdefault(housing.id, {}), aabbs=aabbs)
            if sensor.get("model") in sensor_cad.CAMERA_CONTACTS:
                optical_meshes.add(gid)
                board_terminals[housing.id] = set()
                for index in range(len(sensor_cad.camera_contact_vertices(sensor["model"]))):
                    case = geom(f"sensor_{housing.id}_case_{index}")
                    fitted_geoms[f"{housing.id} case {index+1}"] = case
                    fitted_parent[case] = gid
                    board_terminals[housing.id].add(case)
            if board := sensor.get("retained_board"):
                board_terminals[housing.id] = set()
                for index, section in enumerate(board_sections(board)):
                    pcb = geom(f"sensor_{housing.id}{pcb_suffix(index)}")
                    board_patches, seated = mount_patches(model, data, pcb, supports, stops=stops[housing.id],
                                                           offset=np.asarray(section["center"]), aabbs=aabbs)
                    for support, patch in board_patches.items():
                        patches[support] = (tuple(np.concatenate(pair) for pair in zip(patches[support], patch))
                                            if support in patches else patch)
                    mounted |= seated
                    fitted_geoms[f"{housing.id} PCB {index+1}"] = pcb
                    fitted_parent[pcb] = gid
                    board_terminals[housing.id].add(pcb)
            if method(housing.id) == "locknuts":
                seats = clamped_ring_patches(model, data, gid,
                                             body_mounts if housing.frame == "body" else attached_blade,
                                             fasteners[housing.id])
                if not seats:
                    report(issues, f"{robot.name}: {housing.id} locknuts must grip both faces of a support")
                for support, patch in seats.items():
                    patches[support] = (tuple(np.concatenate(pair) for pair in zip(patches[support], patch))
                                        if support in patches else patch)
                mounted |= bool(seats)
                for i in range(2):
                    nut = geom(f"sensor_{housing.id}_nut_{i}")
                    fitted_geoms[f"{housing.id} locknut {i+1}"] = nut
                    fitted_parent[nut] = gid
            attachment = method(housing.id)
            screw_case = sensor.get("model") == PRO_CAMERA_SCREW_CASE
            if (sensor["kind"] in ("tag", "camera") and sensor.get("model") not in (LUCKFOX_CAMERA, PRO_CAMERA_SCREW_CASE)
                    and attachment == "screws"):
                report(issues, f"{housing.id}: camera screws require a camera with factory holes or the screw_base case")
                attachment = None
            if not mounted and housing.id not in robot.hardware.standoffs and attachment != "screws":
                unsupported.append(housing.id)
            # A closed seat carries the load even if the adhesive lets go.
            # Support from a loose or removable component cannot close the seat.
            ties = tie_mounts(housing.id, gid, housing.frame, patches,
                             body_mounts if housing.frame == "body" else attached_blade)
            if attachment in (None, "hot_glue", "hook_loop"):
                seats = {k: v for k,v in patches.items() if k in factors}
                if sensor["kind"] == "edge_yellow":
                    if attachment is None and captive_yellow_probe(seats):
                        attachment = "clamp"
                elif captive_rectangular_mount(seats):
                    attachment = "clamp"
            fixtures[team, housing.id] = Fixture(sensor["kind"], patches, None, factors, attachment,
                                                shared_seats=shared_seat_names if housing.frame == "body" else (),
                                                ties=ties)
            if attachment == "screws":
                holes = (PRO_CAMERA_CASE_HOLES if screw_case else LUCKFOX_SCREWS if sensor.get("model") == LUCKFOX_CAMERA else
                         {"adc": ADC_SCREWS, "lidar": LIDAR_SCREWS}.get(
                             sensor["kind"], ((.00990,.007,.0013), (-.00991,.007,.0013))))
                points, axis = mesh_screw_axes(model, gid, holes, PRO_CAMERA_CASE_AXIS if screw_case else (0., 0., 1.))
                check_screw_seats(model, data, housing.id, gid, points, axis,
                                  [support for support in supports if support in structures], issues, flush=screw_case,
                                  shared_supports=plate_seats.values() if housing.frame == "body" else ())
            sensor_geoms[housing.id] = gid
    for device, stops_by_name in stops.items():
        for support, patch in stops_by_name.items():
            fixtures[team, device].add_stop(support, *map(np.asarray, patch), factors.get(support, 1.))
    if unsupported:
        names = ", ".join(unsupported)
        report(issues, f"{robot.name}: {names} does not touch an attached structure across a mounting face")
    inspection_geoms = {key: g for key,g in sensor_geoms.items() if g not in optical_meshes} | fitted_geoms
    targets.update({gid: name for name, gid in inspection_geoms.items()})
    target_ids = np.fromiter(targets, dtype=np.intp)
    for device, loops in checked_loops.items():
        fixtures[team, device].tie_paths = [
            {"frame": frame, "points": path.tolist(), "width": width, "thickness": thickness}
            for frame, path, width, thickness, _ in loops
        ]
    terminals = {key: {gid} for key, gid in (modules | sensor_geoms).items()} | board_terminals
    terminals.update({"motor/"+channel: {ids[2]} for channel, ids in motor_parts.items()})
    terminals.update({sensor["id"]: {motor_parts[sensor["wheel"]][0]} for sensor in robot.sensors
                      if sensor["kind"] == "encoder"})
    for device, mount in robot.hardware.standoffs.items():
        if mount.support not in connected:
            report(issues, f"{robot.name}: {device} standoff support disconnected from chassis")
        for i in range(mount.first_part, mount.first_part + 3*len(mount.holes)):
            fitting = design.parts[i]
            x, y, z = fitting.pos
            low, high = z-fitting.size[1]/2, z+fitting.size[1]/2
            for j, part in enumerate(design.parts):
                if i == j or part.frame != "body":
                    continue
                # GJK can return zero for concentric, fully overlapping solids.
                span = vertical_span(part,x,y)
                if span and min(high,span[1])-max(low,span[0]) > MOUNT_GAP:
                    report(issues, f"{robot.name}: {device} standoff or nut intersects design.parts[{j}]")

    segments = []
    for i, cable in enumerate(robot.hardware.cables):
        endpoint_geoms = (terminals.get(cable.start_device, ()), terminals.get(cable.end_device, ()))
        ids = tuple(geom(f"wire_{i}_{j}") for j in range(len(cable.points)-1))
        for gid in ids:
            # The temporary capsule starts at the origin but moves at every hinge pose.
            model.geom_sameframe[gid] = mj.mjtSameFrame.mjSAMEFRAME_NONE
        segments.append((cable, endpoint_geoms, ids))
    angles = np.linspace(0., design.stowed_angle, 31) if design.hinge else (0.,)
    lengths = [[] for _ in segments]
    swept = None
    stowed_bounds = list(stowed_components(robot))
    for angle in angles:
        pose = f" at {math.degrees(angle):.0f}° shovel angle" if design.hinge else ""
        if design.hinge:
            data.joint(f"{team}_lift").qpos[:] = angle
        paths = [route_points(cable, design.hinge, angle) for cable, _, _ in segments]
        for index, ((cable, _, ids), points) in enumerate(zip(segments, paths, strict=True)):
            lengths[index].append(wire_length(points))
            for gid, a, b in zip(ids, points, points[1:]):
                move_wire_segment(model, gid, a, b)
        mj.mj_kinematics(model, data)
        aabbs = geom_aabbs(model, data)
        if design.hinge:
            if swept is None:
                swept = tuple(side.copy() for side in aabbs)
            else:
                np.minimum(swept[0], aabbs[0], out=swept[0])
                np.maximum(swept[1], aabbs[1], out=swept[1])
        center = data.xpos[chassis]
        chassis_axes = data.xmat[chassis].reshape(3, 3)
        for device, loops in checked_loops.items():
            for frame, path, width, thickness, across in loops:
                if frame == "shovel":
                    points = np.array([moved(point, design.hinge, angle) for point in path])
                    band_axis = np.array(moved(path[0]+across, design.hinge, angle)) - points[0]
                else:
                    points, band_axis = path, across
                ends = np.roll(points, -1, axis=0)
                normals = np.cross(ends-points, band_axis)
                normals /= np.linalg.norm(normals, axis=1)[:, None]
                clearance = np.abs(band_axis)*width/2 + np.abs(normals)*thickness/2
                bounds = tuple(zip((np.minimum(points, ends)-clearance).min(axis=0),
                                   (np.maximum(points, ends)+clearance).max(axis=0)))
                name = f"{device} cable tie"
                check_envelope(issues, name, bounds[2:], vertical_limits,
                               "the vehicle's vertical clearance", axes=BODY_AXES[2:], pose=pose)
                if angle == angles[-1]:
                    stowed_bounds.append((name, bounds))
                obstacle = tie_clearance(model, data, aabbs, target_ids, points @ chassis_axes.T + center,
                                         band_axis @ chassis_axes.T, width, thickness)
                if obstacle is not None:
                    report(issues, f"{robot.name}: {name} crosses {targets[obstacle]}{pose}",
                           key=(team, device, "cable tie crossing", obstacle))
        for gid, candidates in motor_clearances.items():
            for obstacle in aabb_candidates(aabbs, gid, candidates):
                if inspection_overlap(model, data, gid, obstacle, MOUNT_OVERLAP):
                    label, other = motor_labels[gid], obstacles[obstacle]
                    report(issues, f"{robot.name}: {label} intersects {other} at {math.degrees(angle):.0f}°",
                           key=(team, "motor clearance", *sorted((label, other))))
        for fitting, device in fittings.items():
            z = data.geom_xpos[fitting,2] - center[2]
            half = model.geom_size[fitting,1]
            check_envelope(issues, f"{device} standoff {model.geom(fitting).name.removeprefix(team+'_')}",
                           ((z-half, z+half),), vertical_limits, "the vehicle's vertical clearance",
                           axes=BODY_AXES[2:])
            for other in aabb_candidates(aabbs, fitting, target_ids):
                if fitting == other or other == modules.get(device):
                    continue
                if inspection_overlap(model, data, fitting, other, MOUNT_GAP):
                    report(issues, f"{robot.name}: {device} standoff or nut intersects {targets[other]}")
        for name, gid in inspection_geoms.items():
            low, high = projected_geom_bounds(model, data, gid, frame=(center, chassis_axes.T))
            bounds = tuple(zip(low, high))
            check_envelope(issues, name, bounds[2:], vertical_limits, "the vehicle's vertical clearance",
                           axes=BODY_AXES[2:], pose=pose)
            if angle == angles[-1]:
                stowed_bounds.append((name, bounds))
            for obstacle in aabb_candidates(aabbs, gid, target_ids):
                if fitted_parent.get(gid, gid) == fitted_parent.get(obstacle, obstacle):
                    continue
                if inspection_overlap(model, data, gid, obstacle, MOUNT_OVERLAP):
                    label = targets[obstacle]
                    report(issues, f"{robot.name}: {name} overlaps {label} at {math.degrees(angle):.0f}° shovel angle",
                           key=(team, "sensor overlap", *sorted((name, label))))
        for (cable, (start, end), ids), points in zip(segments, paths, strict=True):
            if cable.ribbon_width:
                # Each strip is a rectangular solid; its width is transverse
                # to that segment, including when the route turns or slopes.
                low, high = zip(*(projected_geom_bounds(model, data, gid, frame=(center, chassis_axes.T))
                                  for gid in ids))
                bounds = tuple(zip(np.min(low, axis=0), np.max(high, axis=0)))
            else:
                bounds = tuple((lo-cable.radius, hi+cable.radius) for lo, hi in bounds_of(points))
            name = f"wire {cable.source} -> {cable.target}"
            check_envelope(issues, name, bounds[2:], vertical_limits, "the vehicle's vertical clearance",
                           axes=BODY_AXES[2:], pose=pose)
            if angle == angles[-1]:
                stowed_bounds.append((name, bounds))
            world_points = np.asarray(points) @ chassis_axes.T + center
            for j, gid in enumerate(ids):
                a, b = world_points[j:j+2]
                for obstacle in aabb_candidates(aabbs, gid, target_ids):
                    if (j == 0 and obstacle in start) or (j == len(ids)-1 and obstacle in end):
                        continue
                    if wire_crosses_geom(model, data, gid, obstacle, a, b):
                        report_wire_crossing(issues, team, robot, cable, targets[obstacle], angle, j,
                                             points[j], points[j+1])
    if swept is not None:
        check_wire_sweep(model, data, team, robot, segments, targets, swept, issues)
    check_stowed_box(issues, stowed_bounds)
    if inspected_bounds is not None:
        # Keep the same chassis-frame envelope used by the 300 mm rule, including
        # mounted sensors, fasteners, ties and routes at the final (stowed) angle.
        bounds = np.asarray([part_bounds for _, part_bounds in stowed_bounds])
        inspected_bounds[team] = (bounds[:, :, 0].min(axis=0), bounds[:, :, 1].max(axis=0))
    for (cable, _, _), samples in zip(segments, lengths):
        required = required_wire_slack(cable, design.hinge, angles, samples)
        if required > cable.slack + .001:
            report(issues, f"{robot.name}: wire to {cable.target} needs {required*1000:.0f} mm of slack")
    for index in sorted(fixed_parts.keys() - connected - bearing_parts - bearing_screws):
        gid = fixed_parts[index]
        gap = min(mj.mj_geomDistance(model, data, gid, attached, 1., None) for attached in body_mounts)
        detail = (f"nearest attached structure {gap*1000:.3f} mm away" if gap > MOUNT_GAP else
                  "no two-dimensional joint or wide-face bearing to attached structure")
        report(issues, f"{robot.name}: design.parts[{index}] is disconnected from chassis design.parts[{drive_mount}] "
                       f"({detail})")
    return fixtures


class PhysicsStateLost(RuntimeError):
    @property
    def at_ms(self):
        return self.args[0]

    def __str__(self):
        return f"physics lost its state at match time {self.at_ms / 1000:.3f} s"


STATE_WARNINGS = slice(mj.mjtWarning.mjWARN_BADQPOS.value, mj.mjtWarning.mjWARN_BADQACC.value + 1)


@dataclass(frozen=True)
class Action:
    left: float = 0.
    right: float = 0.
    lift: float = 0.


@dataclass
class Power:
    heat: float = 0.
    voltage: float = 12.6
    current: float = 0.
    factor: float = 1.
    shutdown: bool = False
    limited: bool = False
    resume_tick: int = 0
    used_ampere_hours: float = 0.
    battery_current: float = 0.
    bms_exposure: float = 0.
    bms_until_tick: int = 0
    bms_trip: dict | None = None
    battery: BatteryPack = HIGH_BATTERY

    @property
    def has_charge(self):
        return self.used_ampere_hours < self.battery.capacity_ah

    def update(self, requested, omega, rolling_speed, robot, tick):
        torque = robot.motor == "torque"
        high_pack = robot.battery == "high"
        nominal = robot.hardware.drive_voltage if robot.hardware else 12.6
        speed = MOTOR_SPEED[robot.motor] * nominal / 12.6
        active = (not self.shutdown)
        commands = [abs(requested.left), abs(requested.right)] if active else [0., 0.]
        load = sum(c * (1 - .75 * min(1., (.4 * abs(w) + .6 * rolling_speed) / max(1., speed * c)))
                   for c, w in zip(commands, omega))
        demand = .27 + (9.5 if torque else 7.) * load
        self.current = min(demand, robot.hardware.drive_limit) if robot.hardware else demand
        resistance = .080 if high_pack else .215
        if robot.hardware:
            resistance += robot.hardware.drive_resistance
        self.voltage = max(6., nominal - self.current * resistance)
        self.heat = max(0., self.heat + DT * ((.0028 if torque else .0020) * self.current**2 - .22 * self.heat))
        self.protect(tick)
        self.factor = 0. if self.shutdown else min(1., self.voltage / nominal) * (.60 if self.limited else 1.)
        if robot.hardware:
            self.factor *= self.current / demand

    def update_deke(self, action, speeds, tick, rail, pwm_limit=deke.PWM_LIMIT, disconnected=(), *, direct=False):
        if not self.has_charge:
            rail = OFF_RAIL
            disconnected = (True,) * 4
            direct = False
        duties = (pwm_limit * action.left, pwm_limit * action.right) * 2
        if any(disconnected):
            duties = tuple(0. if cut else duty for cut, duty in zip(disconnected, duties))
            speeds = tuple(0. if cut else speed for cut, speed in zip(disconnected, speeds))
        requested = max(map(abs, duties))
        self.bms_trip = None
        bms_off = tick < self.bms_until_tick
        if self.shutdown or bms_off:
            duties = (0.,) * 4
            self.voltage, self.current, amps = rail.voltage, 0., (0.,) * 4
        else:
            current_limit = rail.current_limit
            if self.limited:
                if direct:
                    duties = tuple(.60 * duty for duty in duties)
                else:
                    current_limit *= .60
            self.voltage, self.current, amps, duties = deke.regulated_supply(
                duties, speeds, current_limit, rail.voltage, rail.resistance)
        self.battery_current = rail.source_current(self.current)
        if direct and not bms_off:
            terminal = pack_voltage(self.used_ampere_hours, self.battery) - self.battery_current * self.battery.resistance
            window, reason = bms_window(self.battery_current, terminal, self.battery)
            if reason is None:
                self.bms_exposure = max(0., self.bms_exposure - DT / window)
            else:
                self.bms_exposure += DT / window
                if self.bms_exposure >= 1. - 1e-12:
                    hold = round(BMS_HOLD_SECONDS / DT)
                    self.bms_until_tick = tick + hold
                    self.bms_exposure = 0.
                    self.bms_trip = {"reason": reason, "battery_current_a": round(self.battery_current, 3),
                                     "battery_voltage_v": round(terminal, 3), "hold_ms": round(hold * DT * 1000)}
                    bms_off = True
        remaining_ah = self.battery.capacity_ah - self.used_ampere_hours
        self.battery_current = min(self.battery_current, remaining_ah * 3600 / DT)
        self.used_ampere_hours = min(self.battery.capacity_ah, self.used_ampere_hours + self.battery_current * DT / 3600)
        output_off = bms_off or not self.has_charge
        if output_off:
            self.voltage = self.current = 0.
        # The thermal time constant is provisional until there is a current/temperature log.
        load = sum(min(abs(amp), deke.STALL_AMPS)**2 for amp in amps) / (4 * 12.**2)
        self.heat = max(0., self.heat + DT * .14 * (load - self.heat))
        self.protect(tick)
        scale = max(map(abs, duties)) / requested if requested else 1.
        self.factor = 0. if self.shutdown or output_off or not rail.voltage else scale * self.voltage / rail.voltage
        return (0.,) * 4 if self.shutdown or output_off else duties

    def protect(self, tick):
        if not self.shutdown and self.heat >= 1.:
            self.shutdown = True
            self.resume_tick = tick + round(2 / DT)
        if self.shutdown and tick >= self.resume_tick and self.heat < .55:
            self.shutdown = False
        self.limited = self.heat >= (.60 if self.limited else .75)


class World:
    def __init__(self, robots, jitter=0., *, inspection_issues=None, component_damage=True, initial_used_ah=(0., 0.)):
        if len(initial_used_ah) != len(TEAMS):
            raise ValueError("Both initial battery values are required.")
        for team, robot, used in zip(TEAMS, robots, initial_used_ah):
            capacity = robot.battery_pack.capacity_ah
            if not 0. <= used <= capacity:
                raise ValueError(f"{team} initial battery value must be between 0 and {capacity:g} Ah.")
        self.robots = robots
        self.inspected_bounds = {}
        fixtures = validate_articulation(robots, issues=inspection_issues,
                                         inspected_bounds=self.inspected_bounds if inspection_issues is not None else None)
        self.tie_paths = {team: {} for team in TEAMS}
        for (team, device), fixture in fixtures.items():
            if getattr(fixture, "tie_paths", ()):
                self.tie_paths[team][device] = fixture.tie_paths
        xml = scene(robots, issues=inspection_issues)
        assets = sensor_cad.mesh_files(ET.fromstring(xml))
        if any(map(camera_ids, robots)):
            assets.update(tag_assets())
        self.model = mj.MjModel.from_xml_string(xml, assets)
        self.data = mj.MjData(self.model)
        self.body = {t: self.model.body(t).id for t in TEAMS}
        legacy_bodies = [self.body[t] for t, robot in zip(TEAMS, robots) if robot.passive_shovel]
        if legacy_bodies:
            self.model.body_ipos[legacy_bodies, 2] -= reference_2025.CHASSIS_COM_DROP
            mj.mj_setConst(self.model, self.data)
        for team, robot in zip(TEAMS, robots):
            if robot.deke_drive and robot.design is None:
                for row in reference_mounts.assembly(robot)["devices"]:
                    shape = getattr(mj.mjtGeom, "mjGEOM_" + row["shape"].upper())
                    surfaces = list(mount_surfaces(shape, np.array(row["size"]), 0.))
                    if board := row.get("retained_board"):
                        for section in board_sections(board):
                            surfaces.extend((p + section["center"], n, a) for p,n,a in
                                            mount_surfaces(mj.mjtGeom.mjGEOM_BOX, np.array(section["half_size"]), 0.))
                    fixture = reference_mounts.fixture(row, surfaces)
                    if row["kind"] == "imu":
                        # The grey camera flange supporting the glue moves with its housing.
                        fixture.supports[f"{team}_ref_tag/body"] = fixture.supports.pop("maixcampro外壳-1")
                        fixture.refresh()
                    geom = self.model.geom(f"{team}_ref_{row['id']}")
                    # MuJoCo rotates compiled mesh axes to their principal frame.
                    # Transform virtual velocities to the frame of the contact wrench.
                    if geom.type[0] == mj.mjtGeom.mjGEOM_MESH:
                        ref, actual = np.empty(9), np.empty(9)
                        mj.mju_quat2Mat(ref, np.array(row["quat"]))
                        mj.mju_quat2Mat(actual, geom.quat)
                        offset = ref.reshape(3,3).T @ (geom.pos - row["pos"])
                        rotation = ref.reshape(3,3).T @ actual.reshape(3,3)
                        fixture.modes[:, :3] += np.cross(fixture.modes[:, 3:], offset)
                        fixture.modes[:, :3] = fixture.modes[:, :3] @ rotation
                        fixture.modes[:, 3:] = fixture.modes[:, 3:] @ rotation
                        if fixture.rest_normal is not None:
                            fixture.rest_normal = fixture.rest_normal @ rotation
                        fixture.refresh()
                    fixtures[team, row["id"]] = fixture
        self.damage = Damage(self.model, self.data, TEAMS, robots, fixtures, component_damage=component_damage)
        self.damage_events = []
        self.wire_damage_events = []
        self.moving_wires = {}
        self.wire_rest = {}
        self.wire_geometry = {}
        self.wire_contacts = WireContactHistory()
        for team, robot in zip(TEAMS, robots):
            hinge = robot.design.hinge if robot.design else None
            for i, cable in enumerate(robot.cables):
                points = route_points(cable, hinge, 0.)
                self.wire_rest[team, i] = (points, wire_length(points) + cable.slack)
                self.wire_geometry[team, i] = WireRouteGeometry.from_points(points)
            if not robot.hardware or not robot.design.hinge:
                continue
            for i, cable in enumerate(robot.hardware.cables):
                if any(p.frame == "shovel" for p in cable.points):
                    geoms = tuple(self.model.geom(f"{team}_wire_{i}_{j}").id
                                  for j in range(len(cable.points)-1))
                    self.model.geom_sameframe[list(geoms)] = mj.mjtSameFrame.mjSAMEFRAME_NONE
                    self.moving_wires.setdefault(team, []).append((i, cable, geoms))
        self.wire_angles = {}
        self.wire_tethers = WireTethers(self.model, self.data, self.damage, self.body,
                                       {t: r.design.hinge if r.design else None for t, r in zip(TEAMS, robots)},
                                       self.wire_rest)
        self.released_wires_synced = None
        self.stage_geom = self.model.geom("stage").id
        self.floor_geom = self.model.geom("floor").id
        self.drive_feeds = {
            team: (robot.hardware.drive_feed if robot.hardware else reference_2025.DRIVE_FEED if robot.passive_shovel
                   else reference_2026.drive_feed()
                   if robot.deke_drive and robot.design is None else None) for team, robot in zip(TEAMS, robots)}
        self.active_drive_feeds = self.drive_feeds
        self.power_network_revision = self.damage.network_revision
        rails = {team: (feed.rail(used) if feed else DriveRail(deke.BUS_VOLTS, deke.BUS_AMPS))
                 for (team, feed), used in zip(self.drive_feeds.items(), initial_used_ah)}
        self.drive_wire_resistance = {team: rail.resistance for team, rail in rails.items()}
        self.powers = {}
        for team, robot, used in zip(TEAMS, robots, initial_used_ah):
            voltage = rails[team].voltage if robot.deke_motor else 12.6
            charged = used < robot.battery_pack.capacity_ah
            self.powers[team] = Power(voltage=voltage if charged else 0., factor=float(charged),
                                      used_ampere_hours=used, battery=robot.battery_pack)
        self.power_events = []
        self.block_body = {n: self.model.body(f"block_{n}").id for n in BLOCKS}
        self.block_names = {self.model.geom(f"block_{n}_geom").id: n for n in BLOCKS}
        self.block_pushes = set()
        self.roots = {**{v: k for k, v in self.body.items()}, **{v: f"block:{k}" for k, v in self.block_body.items()}}
        self.geom_entity = [self.roots.get(int(self.model.body_rootid[body]))
                            for body in self.model.geom_bodyid]
        self.car_geoms = {team: [(i, int(self.model.geom_contype[i]), int(self.model.geom_conaffinity[i]),
                                 int(self.model.geom_group[i]))
                                for i, entity in enumerate(self.geom_entity) if entity == team]
                          for team in TEAMS}
        self.footprint_geoms = {team: np.asarray([gid for gid, *_ in geoms])
                                for team, geoms in self.car_geoms.items()}
        self.shield_groups = {team: np.eye(6, dtype=np.uint8)[i+1] for i, team in enumerate(TEAMS)}
        self.wheels = {t: [f"{t}_{a}_{s}" for a in ("front", "rear") for s in ("left", "right")] for t in TEAMS}
        self.wheel_geom = {t: [self.model.geom(n).id for n in self.wheels[t]] for t in TEAMS}
        self.tire_geoms = {geom for wheels in self.wheel_geom.values() for geom in wheels}
        rigid_parts = []
        for team, robot in zip(TEAMS, robots):
            if robot.design is None:
                continue
            for frame in ("body", "shovel"):
                group = []
                for index, part in enumerate(robot.design.parts):
                    if part.frame == frame:
                        gid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, f"{team}_part_{index}")
                        if gid >= 0 and self.model.geom_contype[gid]:
                            # Declared vertices are local to this MuJoCo body;
                            # its world transform already includes the hinge.
                            group.append((gid, part, (0., 0., 0.)))
                if group:
                    rigid_parts.append(group)
        self.contact_surfaces = ContactSurfaces(mj, self.model, rigid_parts, self.body.values())
        self.contact_guard = ContactGuard(mj, self.model, self.body.values(), self.tire_geoms)
        self.native = self.contact_guard.native
        if self.native is not None:
            self.native_tires = np.zeros(self.model.ngeom, dtype=np.uint8)
            self.native_tires[list(self.tire_geoms)] = 1
            sides = {team: 1 << i for i, team in enumerate(TEAMS)}
            self.native_entities = np.array([sides.get(entity, 0) for entity in self.geom_entity], dtype=np.uint8)
            self.prepare_scratch = np.empty(64, dtype=np.int32)
        self.lift_geoms = {}
        for t, robot in zip(TEAMS, robots):
            if robot.design is None:
                self.lift_geoms[t] = {self.model.geom(f"{t}_blade").id}
            elif robot.passive_shovel:
                hinge = self.model.body(f"{t}_lift").id
                self.lift_geoms[t] = set(np.flatnonzero((self.model.geom_bodyid == hinge)
                                                       & (self.model.geom_contype != 0)))
            else:
                self.lift_geoms[t] = {self.model.geom(f"{t}_part_{i}").id
                                      for i, part in enumerate(robot.design.parts) if part.frame == "shovel"}
        self.jitter = jitter
        # Leave the default approach lane a little farther from the side edge.
        self.start_poses = {t: (0., -.035 + jitter / 4, 180. if r.assist == "rear" else 0.)
                            for t, r in zip(TEAMS, robots)}
        self.reset_serial = {t: 0 for t in TEAMS}
        self.off_field = set()
        self.alive = set(BLOCKS)
        self.tick = 0
        self.impact_audio = None
        self.on_stage = {t: False for t in TEAMS}
        self.climb_support = dict.fromkeys(TEAMS, 0)
        self.support = {t: [False] * 4 for t in TEAMS}
        for team in TEAMS:
            self.place_robot(team, check=False)
        self.sync_wires()
        for team in TEAMS:
            if not self.spawn_fits(team):
                self.start_poses[team] = (0., 0., self.start_poses[team][2])
                self.place_robot(team, check=False)
                if not self.spawn_fits(team):
                    if inspection_issues is None:
                        raise ValueError(f"{team}: stowed vehicle does not fit its start zone")
                    self.report_start_clearance(team, "default start", inspection_issues)
        self.place_block("neutral", 0., 0.)
        for team, robot in zip(TEAMS, robots):
            s = 1 if team == "blue" else -1
            self.place_block(team, -s * robot.block[0], s * robot.block[1])
        mj.mj_forward(self.model, self.data)
        if inspection_issues is not None:
            # Practice and historical robots without entrant hardware have no
            # assembly inspection. Measure their installed geometry at spawn.
            for team, robot in zip(TEAMS, robots):
                if robot.hardware:
                    continue
                body = self.body[team]
                frame = self.data.xpos[body], self.data.xmat[body].reshape(3, 3).T
                bounds = [projected_geom_bounds(self.model, self.data, gid, frame=frame)
                          for gid, mask, affinity, group in self.car_geoms[team] if mask or affinity or group != 5]
                low, high = zip(*bounds)
                self.inspected_bounds[team] = np.min(low, axis=0), np.max(high, axis=0)

    def sync_wires(self):
        changed = False
        for team, cables in self.moving_wires.items():
            angle = float(self.data.joint(f"{team}_lift").qpos[0])
            if self.wire_angles.get(team) == angle:
                continue
            self.wire_angles[team] = angle
            changed = True
            hinge = self.robots[TEAMS.index(team)].design.hinge
            for index, cable, geoms in cables:
                if index in self.damage.tethered_wires[team]:
                    continue
                points = route_points(cable, hinge, angle)
                for geom, a, b in zip(geoms, points, points[1:]):
                    move_wire_segment(self.model, geom, a, b)
        if changed:
            mj.mj_kinematics(self.model, self.data)

    def sync_released_wires(self):
        stamp = self.tick, self.damage.network_revision
        if self.released_wires_synced == stamp:
            return
        self.released_wires_synced = stamp
        changed = False
        for team, routes in self.wire_tethers.routes.items():
            routes.clear()
            if team in self.off_field:
                continue
            for index in self.damage.tethered_wires[team]:
                route = self.wire_tethers.route(team, index, self.lift_angle(team))
                routes[index] = route
                _, geoms = self.damage.cables[team][index]
                for geom, a, b in zip(geoms, route.points[:-1], route.points[1:], strict=True):
                    self.model.geom_sameframe[geom] = mj.mjtSameFrame.mjSAMEFRAME_NONE
                    move_wire_segment(self.model, geom, a, b)
                changed = True
        if changed:
            mj.mj_kinematics(self.model, self.data)

    def free_pose(self, joint, pos, yaw=0.):
        j = self.model.joint(joint)
        q = int(j.qposadr[0])
        v = int(j.dofadr[0])
        self.data.qpos[q:q+7] = (*pos, math.cos(yaw / 2), 0., 0., math.sin(yaw / 2))
        self.data.qvel[v:v+6] = 0
        self.data.qacc_warmstart[v:v+6] = 0

    def relocate_robot(self, team, pos, yaw=0.):
        self.contact_surfaces.reset()
        joint = f"{team}_joint"
        pose = self.data.joint(joint).qpos
        old = pose.copy() if self.damage.carried_parts[team] else None
        self.free_pose(joint, pos, yaw)
        if old is not None:
            self.damage.carry_with_car(team, old, pose)
            self.released_wires_synced = None

    def spawn_position(self, team):
        sign = 1 if team == "blue" else -1
        x, y = START_ZONES[team]
        inward, lateral, _ = self.start_poses[team]
        return x + sign * inward, y + sign * lateral

    def spawn_fits(self, team):
        center = np.asarray(START_ZONES[team])
        half_size = np.asarray((START_DEPTH, START_WIDTH)) / 2
        lower, upper = center - half_size - 1e-6, center + half_size + 1e-6
        for gid in self.footprint_geoms[team]:
            lo, hi = projected_geom_bounds(self.model, self.data, gid)
            if np.any(lo < lower) or np.any(hi > upper):
                return False
        return True

    def report_start_clearance(self, team, layout, issues):
        center = np.asarray(START_ZONES[team])
        half_size = np.asarray((START_DEPTH, START_WIDTH)) / 2
        limits = tuple(zip(center-half_size, center+half_size))
        robot = self.robots[TEAMS.index(team)]
        axes = (("arena -X", "arena +X"), ("arena -Y", "arena +Y"))
        parts = {}
        for gid in self.footprint_geoms[team]:
            name = self.model.geom(gid).name.removeprefix(team+"_")
            if name.startswith("part_"):
                name = f"design.parts[{name.removeprefix('part_')}]"
            elif gid in self.damage.by_wire:
                _, index, _, _ = self.damage.by_wire[gid]
                cable = robot.cables[index]
                name = f"wire {cable.source} -> {cable.target}"
            elif piece := self.damage.by_geom.get(gid):
                name = piece.name
            elif "_motor_" in name or name.endswith("_drive"):
                name = f"motor/{name.split('_motor_')[0].removesuffix('_drive')}"
            parts.setdefault(name or "sensor mount", []).extend(projected_geom_bounds(self.model, self.data, gid))
        for name, points in parts.items():
            check_envelope(issues, f"{layout} {name}", bounds_of(points), limits, "the start zone",
                           tolerance=1e-6, axes=axes)

    def apply_start_layout(self, team, layout, *, issues=None):
        robot = self.robots[TEAMS.index(team)]
        if robot.start_layouts:
            pose = robot.start_layouts[("A", "B").index(layout)]
        elif robot.hardware or (robot.design and not robot.passive_shovel):
            report(issues, f"{robot.name}: declare start_poses.A and B in robot.json")
            return
        else:
            # Published house starts for the official references and practice bots.
            pose = (0., -.035 if layout == "A" else .035, 180. if robot.assist == "rear" else 0.)
        if pose is None:  # This entry already received a format error during inspection.
            return
        label = f"start_poses.{layout}"
        if not self.select_start_pose(team, pose, issues=issues, label=label) and issues is None:
            raise ValueError(f"{robot.name}: {label} does not fit the start zone")

    def select_start_pose(self, team, choice, *, issues=None, label="start pose"):
        try:
            inward, lateral, heading = map(float, choice)
        except (TypeError, ValueError, OverflowError):
            return False
        if not all(map(math.isfinite, (inward, lateral, heading))):
            return False
        if abs(inward) > START_DEPTH / 2 or abs(lateral) > START_WIDTH / 2:
            if issues is not None:
                limits = ((-START_DEPTH/2, START_DEPTH/2), (-START_WIDTH/2, START_WIDTH/2))
                axes = (("outward", "inward"), ("negative lateral", "positive lateral"))
                check_envelope(issues, label, ((inward, inward), (lateral, lateral)), limits,
                               "the start zone for the axle midpoint", axes=axes)
            return False
        previous = self.start_poses[team]
        self.start_poses[team] = (inward, lateral, heading % 360.)
        self.place_robot(team, check=False)
        if self.spawn_fits(team):
            return True
        if issues is not None:
            self.report_start_clearance(team, label, issues)
        self.start_poses[team] = previous
        self.place_robot(team, check=False)
        return False

    def spawn_clear(self, team):
        other = TEAMS[1-TEAMS.index(team)]
        if other in self.off_field:
            return True
        center = np.asarray(START_ZONES[team])
        half_size = np.asarray((START_DEPTH, START_WIDTH)) / 2
        ids = self.footprint_geoms[other]
        offset = np.abs(self.data.geom_xpos[ids, :2] - center)
        near = np.all(offset <= half_size + self.model.geom_rbound[ids, None], axis=1)
        for gid in ids[near]:
            if gid in self.damage.disabled_geoms:
                continue
            lo, hi = projected_geom_bounds(self.model, self.data, gid)
            if np.all(lo <= center + half_size) and np.all(hi >= center - half_size):
                return False
        return True

    def take_robot_off_field(self, team):
        self.off_field.add(team)
        self.on_stage[team] = False
        self.climb_support[team] = 0
        self.support[team] = [False] * 4
        for geom, _, _, _ in self.car_geoms[team]:
            self.model.geom_contype[geom] = self.model.geom_conaffinity[geom] = 0
            self.model.geom_group[geom] = 5
        self.damage.park_carried_parts(team)
        self.relocate_robot(team, (0, 0, -3))
        mj.mj_forward(self.model, self.data)
        self.sync_released_wires()

    def place_robot(self, team, check=True):
        i = TEAMS.index(team)
        robot = self.robots[i]
        sign = 1 if team == "blue" else -1
        x, y = self.spawn_position(team)
        if check and not self.spawn_clear(team):
            return False
        self.damage.reset_motion(team)
        if team in self.off_field:
            self.off_field.remove(team)
            for geom, contype, affinity, group in self.car_geoms[team]:
                if geom in self.damage.disabled_geoms:
                    continue
                self.model.geom_contype[geom] = contype
                self.model.geom_conaffinity[geom] = affinity
                self.model.geom_group[geom] = group
        yaw = (0 if sign == 1 else math.pi) + math.radians(self.start_poses[team][2])
        self.relocate_robot(team, (x, y, .0254 + robot.wheel_radius), yaw)
        self.damage.restore_carried_parts(team)
        for name in self.wheels[team]:
            self.data.joint(name).qpos[:] = 0
            self.data.joint(name).qvel[:] = 0
        if robot.shovel == "lift":
            self.data.joint(f"{team}_lift").qpos[:] = shovel_angle(robot)
            self.data.joint(f"{team}_lift").qvel[:] = 0
        self.on_stage[team] = False
        self.climb_support[team] = 0
        if check:
            self.reset_serial[team] += 1
            mj.mj_forward(self.model, self.data)
            self.sync_released_wires()
        else:
            mj.mj_kinematics(self.model, self.data)
        return True

    def place_block(self, name, x, y, z=.1354):
        self.free_pose(f"block_{name}_joint", (x, y, z))

    def remove_block(self, name):
        self.alive.remove(name)
        g = self.model.geom(f"block_{name}_geom").id
        self.model.geom_contype[g] = self.model.geom_conaffinity[g] = 0
        self.model.geom_group[g] = 5
        self.place_block(name, 0, 0, -5 - BLOCKS.index(name))

    def rpm(self, team):
        w = [float(self.data.joint(n).qvel[0]) for n in self.wheels[team]]
        return ((w[0]+w[2])/2, (w[1]+w[3])/2)

    def lift_angle(self, team):
        if self.robots[TEAMS.index(team)].shovel == "lift":
            return float(self.data.joint(f"{team}_lift").qpos[0])
        return 0.

    def cable_exposed(self, wire, contact, first):
        team = self.damage.by_wire[wire][0]
        outward = contact.frame[:3] if first else -contact.frame[:3]
        # Reject overlaps that arrived through an adjacent housing. The gap
        # allows us to see the cable contact even through numerical penetration.
        # Start beyond the nearby shield, since a ray starting inside it would
        # only see the far wall and incorrectly mark the wire as exposed.
        reach = .12
        # Use the wire surface. With a deep pinch the contact midpoint may
        # already be inside the backing plate, which is behind the wire.
        front = contact.pos + .5 * max(0., -float(contact.dist)) * outward
        start = front + reach * outward
        hit = np.empty(1, dtype=np.int32)
        distance = mj.mj_ray(self.model, self.data, start, -outward,
                            self.shield_groups[team], True, -1, hit)
        return distance < 0. or distance >= reach - 1e-8

    def wire_pinch_force(self, obstacle, position, normal, cable):
        # A solved contact between this obstacle and another solid must be
        # aligned with the squeeze and within the footprint of this wire.
        # A heavy impact elsewhere on the same chassis supplies no pinch force.
        contacts = self.data.contact
        candidates = np.flatnonzero((contacts.efc_address >= 0)
                                    & ((contacts.geom1 == obstacle) | (contacts.geom2 == obstacle)))
        if not candidates.size:
            return 0.
        lead_diameter = cable.jacket_diameter or cable.diameter
        reach = cable.radius + lead_diameter / 2
        force = np.empty(6)
        strongest = 0.
        for index in candidates:
            i = int(index)
            solid = contacts[i]
            delta = solid.pos - position
            if delta @ delta > reach * reach or delta @ normal > lead_diameter / 2:
                continue
            backing_normal = solid.frame[:3] if solid.geom2 == obstacle else -solid.frame[:3]
            alignment = float(backing_normal @ normal)
            if alignment < math.sqrt(.5):
                continue
            mj.mj_contactForce(self.model, self.data, i, force)
            strongest = max(strongest, float(force[0]) * alignment)
        return strongest

    def wire_contact_load(self, wire, obstacle, contact, first, *, released_route=None, unloaded_depth=0.):
        team, index, segment, _ = self.damage.by_wire[wire]
        cable = self.damage.cables[team][index][0]
        normal = contact.frame[:3] if first else -contact.frame[:3]
        depth = max(0., -float(contact.dist))
        # The reported position is halfway between the two overlapping
        # surfaces. Cast from the nominal front of the wire down to its
        # backing. Only the free space lets the cable bow under the blow.
        front = contact.pos + .5 * depth * normal
        behind = mj.mj_ray(self.model, self.data, front, -normal, WIRE_SOLID_GROUPS,
                           True, int(self.model.geom_bodyid[obstacle]), np.empty(1, dtype=np.int32))
        deflection = depth if behind < 0. else min(depth, max(0., behind - 2 * cable.radius))
        compression = depth - deflection
        pinch = (self.wire_pinch_force(obstacle, contact.pos, normal, cable)
                 if compression >= jacket_closure(cable) else 0.)
        _, rest_length = self.wire_rest[team, index]
        if released_route is not None:
            points = released_route.points
        elif team in self.wire_angles and any(p.frame == "shovel" for p in cable.points):
            hinge = self.robots[TEAMS.index(team)].design.hinge
            points = route_points(cable, hinge, self.wire_angles[team])
        else:
            points = self.wire_geometry[team, index]
        body = self.body[team]
        rotation = self.data.xmat[body].reshape(3, 3)
        position = (contact.pos - self.data.xpos[body]) @ rotation
        displacement = (-max(0., deflection - unloaded_depth) * normal) @ rotation
        return route_load(cable, points, segment, position, displacement, rest_length, pinch, compression)

    def prepare_contacts(self, *, off_field=(), guard=None):
        changed = self.contact_surfaces.suppress(self.data)
        entries = self.data.contact
        if getattr(self, "native", None) is not None:
            if self.data.ncon > len(self.prepare_scratch):
                self.prepare_scratch = np.empty(2 * self.data.ncon, dtype=np.int32)
            off_mask = sum(1 << i for i, team in enumerate(TEAMS) if team in off_field) if off_field else 0
            candidates, adjusted = self.native.prepare_tires(self.data, self.native_tires, self.native_entities,
                                                              off_mask, SIDEWALL_FRICTION,
                                                              SIDEWALL_NORMAL_ALIGNMENT, self.prepare_scratch)
            changed |= adjusted
            original = entries
            entries = (original[i] for i in candidates)
        for contact in entries:
            first, second = contact.geom1, contact.geom2
            if contact.exclude:
                continue
            # Explicit floor/contact pairs bypass geometry collision masks.
            if off_field and (self.geom_entity[first] in off_field or self.geom_entity[second] in off_field):
                contact.exclude, contact.efc_address = 1, -1
                changed = True
                continue
            if first not in self.tire_geoms and second not in self.tire_geoms:
                continue
            friction = contact.friction[:2]
            if max(friction) <= SIDEWALL_FRICTION:
                continue
            # A tire cylinder's local Z axis runs along the axle. A predominantly
            # axial contact normal loads its sidewall; tread normals are radial.
            normal = contact.frame[:3]
            for tire in (first, second):
                if tire in self.tire_geoms and abs(normal @ self.data.geom_xmat[tire, 2::3]) >= SIDEWALL_NORMAL_ALIGNMENT:
                    np.minimum(friction, SIDEWALL_FRICTION, out=friction)
                    changed = True
                    break
        if guard is not None:
            changed |= guard.tune(self.data)
        if changed:
            # Step 1 built constraints before contact filtering and friction adjustments.
            rebuild_constraints(mj, self.model, self.data)

    def record_block_push(self, entry, first, second):
        # mj_step2 preserves the pre-impact spatial velocities until kinematics
        # is refreshed below. These free blocks each have a single centered geom.
        normal = entry.frame[:3]

        def incoming_speed(name, toward):
            body = self.block_body[name]
            angular, linear = self.data.cvel[body].reshape(2, 3)
            arm = entry.pos - self.data.xipos[body]
            return linear @ toward + angular @ np.cross(arm, toward)

        for source, target, toward in ((first, second, normal), (second, first, -normal)):
            if incoming_speed(source, toward) > BLOCK_PUSH_REST_SPEED:
                self.block_pushes.add((source, target))

    def controller_online(self, team):
        offline = self.damage.offline[team]
        return self.powers[team].has_charge and "battery" not in offline and "controller" not in offline

    def advance(self, actions):
        self.sync_wires()
        self.sync_released_wires()
        self.power_events.clear()
        if self.power_network_revision != self.damage.network_revision:
            self.active_drive_feeds = {
                team: feed.without_unpowered_loads(self.damage.unpowered[team]) if feed else None
                for team, feed in self.drive_feeds.items()}
            self.power_network_revision = self.damage.network_revision
        for team, robot in zip(TEAMS, self.robots):
            offline = self.damage.offline[team]
            power = self.powers[team]
            command = Action() if team in self.off_field or not self.controller_online(team) else actions[team]
            if "drive.left" in offline or "drive.right" in offline:
                command = Action(0. if "drive.left" in offline else command.left,
                                 0. if "drive.right" in offline else command.right, command.lift)
            drive_offline = not power.has_charge or "drive" in offline or "battery" in offline
            stopped = (drive_offline or "drive/logic" in offline,) * 4
            if offline and not stopped[0]:
                stopped = tuple(f"motor/{channel}" in offline for channel in WHEEL_CHANNELS)
            if robot.deke_motor:
                wheels = self.wheels[team]
                speeds = tuple(float(self.data.joint(name).qvel[0]) for name in wheels)
                pwm_limit = robot.drive_pwm_limit or (1. if robot.passive_shovel or robot.hardware else deke.PWM_LIMIT)
                feed = self.active_drive_feeds[team]
                if not power.has_charge or "battery" in offline or (robot.hardware and feed is None):
                    rail = OFF_RAIL
                else:
                    rail = feed.rail(power.used_ampere_hours) if feed else DriveRail(deke.BUS_VOLTS, deke.BUS_AMPS)
                bms_recovered = self.tick == power.bms_until_tick and power.bms_until_tick != 0
                direct = bool(feed and not feed.regulated and not drive_offline)
                duties = power.update_deke(command, speeds, self.tick, rail, pwm_limit, stopped, direct=direct)
                if power.bms_trip is not None:
                    self.power_events.append(("bms_trip", team, power.bms_trip))
                if bms_recovered and not drive_offline and power.has_charge:
                    self.power_events.append(("bms_recovered", team, {}))
                if drive_offline:
                    power.voltage = power.current = power.factor = 0.
                drive_cut = not power.has_charge or power.shutdown or self.tick < power.bms_until_tick
                for name, duty, disconnected in zip(wheels, duties, stopped):
                    torque, velocity_bias = deke.torque_parameters(power.voltage, duty)
                    if disconnected:
                        torque, velocity_bias = 0., -deke.GEAR_DRAG
                    self.data.actuator(name).ctrl[:] = torque
                    # MuJoCo integrates back-EMF damping implicitly at the wheel joint.
                    self.model.actuator(name).biasprm[2] = -deke.GEAR_DRAG if drive_cut else velocity_bias
            else:
                if drive_offline or "controller" in offline:
                    if drive_offline:
                        power.voltage = 0.
                    power.current = power.factor = 0.
                else:
                    body_velocity = self.data.joint(f"{team}_joint").qvel[:3]
                    forward = self.data.xmat[self.body[team]].reshape(3, 3)[:, 0]
                    power.update(command, self.rpm(team), abs(float(body_velocity @ forward)) / robot.wheel_radius,
                                 robot, self.tick)
                peak = (.74 if robot.motor == "torque" else .60) * power.factor
                speed = MOTOR_SPEED[robot.motor]
                if robot.hardware:
                    speed *= power.voltage / 12.6
                for index, name in enumerate(self.wheels[team]):
                    requested = (command.left, command.right)[index % 2]
                    omega = float(self.data.joint(name).qvel[0])
                    torque = .075 * (speed * requested - omega)
                    self.data.actuator(name).ctrl[:] = 0. if stopped[index] else max(-peak, min(peak, torque))
        step_time = self.data.time
        impact_audio = self.impact_audio
        entry_faces = self.contact_surfaces.entry_faces
        mj.mj_step1(self.model, self.data)
        # An automatic reset at time zero still advances the clock by one step.
        if self.data.warning.number[STATE_WARNINGS].any():
            raise PhysicsStateLost(round(self.tick * DT * 1000))
        def prepare():
            self.prepare_contacts(off_field=self.off_field, guard=self.contact_guard)
        prepare()
        tether_force, cuts = self.wire_tethers.loads()
        if tether_force is None:
            limited_impact = self.contact_guard.step(self.data, self.contact_surfaces, entry_faces, prepare,
                                                     record_impact=impact_audio is not None)
        else:
            original = self.data.qfrc_applied.copy()
            self.data.qfrc_applied[:] += tether_force
            try:
                limited_impact = self.contact_guard.step(self.data, self.contact_surfaces, entry_faces, prepare,
                                                         record_impact=impact_audio is not None)
            finally:
                self.data.qfrc_applied[:] = original
        if (self.data.warning.number[STATE_WARNINGS].any()
                or not abs(self.data.time - step_time - DT) <= 1e-9):
            raise PhysicsStateLost(round(self.tick * DT * 1000))
        self.tick += 1
        # The solver reports contacts and forces from the pre-integration pose.
        contacts = []
        self.block_pushes.clear()
        loads = {} if impact_audio is not None else None
        grounded_debris = set()
        contact_force = np.zeros(6)
        peak_vehicle_force = 0.
        self.wire_contacts.next_step()
        for c in range(self.data.ncon):
            entry = self.data.contact[c]
            a, b = int(entry.geom1), int(entry.geom2)
            if entry.dist <= 0. and self.floor_geom in (a, b):
                other = b if a == self.floor_geom else a
                if other in self.damage.by_debris:
                    grounded_debris.add(other)
            if a in self.damage.by_wire or b in self.damage.by_wire:
                if entry.dist < 0.:
                    first = a in self.damage.by_wire
                    wire, obstacle = (a, b) if first else (b, a)
                    team, index, _, _ = self.damage.by_wire[wire]
                    key = team, index
                    if index in self.damage.broken[team]:
                        continue
                    exposed = self.cable_exposed(wire, entry, first)
                    normal = entry.frame[:3] if first else -entry.frame[:3]
                    direction = normal @ self.data.xmat[self.body[team]].reshape(3, 3)
                    unloaded = self.wire_contacts.unloaded_depth((wire, obstacle), direction, -float(entry.dist),
                                                                 exposed=exposed)
                    if exposed:
                        route = self.wire_tethers.routes[team].get(index)
                        load = self.wire_contact_load(wire, obstacle, entry, first, released_route=route,
                                                      unloaded_depth=unloaded)
                        if load.ratio >= 1. and (key not in cuts or load.ratio > cuts[key][2].ratio):
                            cuts[key] = wire, obstacle, load
                continue
            if entry.efc_address >= 0:
                mj.mj_contactForce(self.model, self.data, c, contact_force)
                if contact_force[0] > peak_vehicle_force:
                    first, second = self.geom_entity[a], self.geom_entity[b]
                    if first in TEAMS and second in TEAMS and first != second:
                        peak_vehicle_force = float(contact_force[0])
                if contact_force[0] > .015:
                    contacts.append((a, b))
                    if (a in self.block_names and b in self.block_names and
                            self.data.efc_vel[entry.efc_address] < -1.e-6):
                        self.record_block_push(entry, self.block_names[a], self.block_names[b])
                    if impact_audio is not None:
                        impact_audio.add_contact(loads, a, b, entry, float(contact_force[0]))
                if contact_force[0] > 0. and (a in self.damage.contact_geoms or b in self.damage.contact_geoms):
                    axes = entry.frame.reshape(3, 3)
                    force, torque = contact_force.reshape(2, 3) @ axes
                    closing = -float(self.data.efc_vel[entry.efc_address])
                    normal = contact_force[0] * axes[0]
                    if a in self.damage.contact_geoms:
                        self.damage.collect(a, b, entry.pos, -force, -torque, closing, normal=-normal)
                    if b in self.damage.contact_geoms:
                        self.damage.collect(b, a, entry.pos, force, torque, closing, normal=normal)
        if impact_audio is not None:
            if limited_impact is not None:
                impact_audio.add_load(loads, ("metal", "cars"), *limited_impact)
            impact_audio.finish_tick(loads)
        self.contact_guard.record_force(peak_vehicle_force)
        # Contacts and forces above came from this step's solve. Refresh the
        # integrated transforms for sensors, the referee and the replay.
        hits = self.damage.failures(self.off_field)
        mj.mj_kinematics(self.model, self.data)
        self.damage_events = self.damage.detach(hits) if hits else []
        if self.damage_events:
            # Detachment calls mj_forward, which regenerates contact coefficients.
            self.prepare_contacts(off_field=self.off_field)
        if self.damage.case_events:
            self.damage.fracture(self.damage.case_events)
            self.damage_events.extend(self.damage.case_events)
        self.wire_damage_events = self.damage.sever(
            {wire: collider for wire, collider, _ in cuts.values()},
            {wire: load for wire, _, load in cuts.values()},
        )
        if grounded_debris:
            self.damage.remove_grounded_debris(grounded_debris)
        if self.damage_events or grounded_debris:
            mj.mj_kinematics(self.model, self.data)
        if any(self.wire_tethers.routes.values()) or any(self.damage.tethered_wires.values()):
            self.sync_released_wires()
        return contacts

    def update_support(self, contacts):
        ground = set()
        support = {t: [False] * 4 for t in TEAMS}
        for a, b in contacts:
            for surface, item in ((a, b), (b, a)):
                entity = self.geom_entity[item]
                if surface == self.floor_geom and entity:
                    ground.add(entity)
        for team in TEAMS:
            if team in self.off_field:
                continue
            if team in ground:
                self.on_stage[team] = False
            on_top = []
            for index, wheel in enumerate(self.wheel_geom[team]):
                x, y, z = self.data.geom_xpos[wheel]
                axis_z = abs(float(self.data.geom_xmat[wheel][8]))
                radius, half_width = self.model.geom_size[wheel][:2]
                bottom = z - radius * math.sqrt(max(0., 1 - axis_z**2)) - half_width * axis_z
                on_stage = max(abs(x), abs(y)) <= STAGE and bottom >= HEIGHT - .0025
                on_top.append(on_stage)
                if on_stage:
                    support[team][index] = bool(bottom <= HEIGHT + .0025)
                else:
                    support[team][index] = bool(bottom <= .0025)
            if team in ground or not all(on_top) or not any(support[team]):
                self.climb_support[team] = 0
            elif not self.on_stage[team]:
                self.climb_support[team] += 1
                if self.climb_support[team] >= CLIMB_SUPPORT_TICKS:
                    self.on_stage[team] = True
        self.support = support
        return ground
