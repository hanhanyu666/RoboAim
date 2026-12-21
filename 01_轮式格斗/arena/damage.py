from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .catalog import SENSORS
from . import deke, reference_mounts
from .component_strength import (DAMAGE_EPISODES_REQUIRED, IMPACT_WINDOW_S, IMPULSE_GAP_S, IMPULSE_MIN_FORCE,
                                 MAX_CONTACT_FORCE, MIN_CLOSING_SPEED, MIN_CONTACT_DURATION_S, MIN_IMPACT_FORCE,
                                 RESPONSE_S, Strength, strength_for)
from .hardware import MOTOR_CHANNELS, pcb_suffix, sensor_housings, supply_node
from .referee_native import native_backend


def cross3(left, right):
    """Cross products of one vector or a batch of three-component rows."""
    ax, ay, az = left.T
    bx, by, bz = right.T
    return np.array((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)).T


def length3(vector):
    # The one-dimensional norm uses this same dot product and square root.
    return float(np.sqrt(vector.dot(vector)))


def rotation_matrix(quat):
    matrix = np.empty((3, 3))
    mj.mju_quat2Mat(matrix.ravel(), quat)
    return matrix


def devices(team, robot):
    if not robot.hardware:
        if robot.deke_drive and robot.design is None:
            for row in reference_mounts.assembly(robot)["devices"]:
                yield row["id"], row["kind"], f"{team}_ref_{row['id']}", row["mass"]
        if not robot.adc_mount_parts:
            return
    else:
        for module in robot.hardware.modules:
            yield module.id, module.kind, f"{team}_hardware_{module.id}", module.mass
    for sensor in robot.sensors:
        if not robot.hardware and sensor["kind"] != "adc":
            continue
        housings = sensor_housings(sensor, robot.design)
        mass = sensor.get("mass", SENSORS[sensor["kind"]][0]) / max(1, len(housings))
        for housing in housings:
            yield housing.id, sensor["kind"], f"{team}_sensor_{housing.id}", mass


def nuts(robot, device):
    if robot.hardware:
        fastener = robot.hardware.fasteners.get(device, {})
        if fastener.get("method") == "locknuts":
            return "nut", fastener["axial_centers"]
    else:
        for row in reference_mounts.assembly(robot).get("devices", ()):
            if row["id"] == device:
                for fastener in row.get("fasteners", ()):
                    if fastener["kind"] == "probe_locknuts":
                        return "locknut", fastener["axial_centers"]
    return "nut", ()


def add_debris(world, chassis, team, robot):
    geoms = {g.get("name"): g for g in chassis.iter("geom")}
    for device, _, geom_name, _ in devices(team, robot):
        geom = geoms[geom_name]
        name = f"{team}_debris_{device}"
        body = ET.SubElement(world, "body", name=name, pos="0 0 10", gravcomp="1")
        ET.SubElement(body, "freejoint", name=name)
        # The spare body is held aloft until detached. The affinity covers the
        # arena, cars and blocks. Detached pieces can rest on their own chassis.
        shape = {k: geom.attrib[k] for k in ("type", "size", "mesh") if k in geom.attrib}
        boards = []
        while (board := geoms.get(geom_name + pcb_suffix(len(boards)))) is not None:
            boards.append(board)
        if boards:
            # Preserve the installed mass and pose of every PCB layer when the module detaches.
            orientation = rotation_matrix(np.fromstring(geom.get("quat"), sep=" "))
            head_center = np.fromstring(geom.get("pos"), sep=" ")
            for index, board in enumerate(boards):
                center = orientation.T @ (np.fromstring(board.get("pos"), sep=" ") - head_center)
                ET.SubElement(body, "geom", name=name+pcb_suffix(index), type="box", size=board.get("size"),
                              pos=" ".join(map(str,center)), mass=board.attrib["mass"],
                              contype="0", conaffinity="15", group="5")
        ET.SubElement(body, "geom", name=name, **shape,
                      mass=geom.attrib["mass"], contype="0",
                      conaffinity="0" if geom_name+"_case_0" in geoms else "15", group="5")
        case_index = 0
        while (part_geom := geoms.get(f"{geom_name}_case_{case_index}")) is not None:
            ET.SubElement(body, "geom", name=f"{name}_case_{case_index}", type="mesh", mesh=part_geom.get("mesh"),
                          mass="0", contype="0", conaffinity="15", group="5")
            case_index += 1
        part, centers = nuts(robot, device)
        for i, axial in enumerate(centers):
            ET.SubElement(body, "geom", name=f"{name}_nut_{i}", type="cylinder",
                          size=geoms[f"{geom_name}_{part}_{i}"].get("size"), pos=f"0 0 {axial}",
                          mass="0", contype="0", conaffinity="15", group="5")


@dataclass(frozen=True)
class Device:
    team: str
    name: str
    geom: int
    debris_geom: int
    body: int
    qpos: int
    qvel: int
    mass: float
    fittings: tuple


@dataclass(frozen=True)
class Component:
    team: str
    name: str
    kind: str
    frame: int
    strength: Strength
    board_axis: int | None
    axial_support: float


class Damage:
    def __init__(self, model, data, teams, robots, fixtures, *, component_damage):
        self.model, self.data = model, data
        self.by_geom = {}
        self.by_debris = {}
        self.disabled_geoms = set()
        self.dropped = {team: {} for team in teams}
        self.fractured = {team: set() for team in teams}
        self.offline = {team: frozenset() for team in teams}
        self.unpowered = {team: frozenset() for team in teams}
        self.cables = {team: [] for team in teams}
        self.tethered_wires = {team: {} for team in teams}
        self.tethered_parts = {team: set() for team in teams}
        self.carried_parts = {team: set() for team in teams}
        self.parked_solids = {team: {} for team in teams}
        self.network_revision = 0
        self.broken = {team: {} for team in teams}
        self.by_wire = {}
        self.diagnostics = {}
        self.wire_diagnostics = []
        self.components = []
        self.case_by_geom = {}
        self.motor_supports = {}
        self.encoders = {}
        self.practice_power = {}
        for team, robot in zip(teams, robots):
            self.encoders[team] = {
                s["id"]: f"motor/{s['wheel']}" for s in robot.sensors if s["kind"] == "encoder" and "wheel" in s
            }
            for name, kind, geom_name, mass in devices(team, robot):
                geom = model.geom(geom_name).id
                debris = model.geom(f"{team}_debris_{name}").id
                body = int(model.geom_bodyid[debris])
                joint = model.joint(f"{team}_debris_{name}")
                part, centers = nuts(robot, name)
                fittings = tuple((model.geom(f"{geom_name}_{part}_{i}").id,
                                  model.geom(f"{team}_debris_{name}_nut_{i}").id)
                                 for i in range(len(centers)))
                fastener_count = len(fittings)
                pcb_index = 0
                while (pcb := mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, geom_name+pcb_suffix(pcb_index))) >= 0:
                    loose = model.geom(f"{team}_debris_{name}{pcb_suffix(pcb_index)}").id
                    fittings += ((pcb, loose),)
                    pcb_index += 1
                index = 0
                while (case := mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"{geom_name}_case_{index}")) >= 0:
                    fittings += ((case, model.geom(f"{team}_debris_{name}_case_{index}").id),)
                    index += 1
                self.by_geom[geom] = Device(team, name, geom, debris, body, int(joint.qposadr[0]),
                                            int(joint.dofadr[0]), mass, fittings)
                self.by_debris[debris] = self.by_geom[geom]
                if component_damage:
                    # Mounting nuts transmit fixture load without being part of the case.
                    axial_support = sum(centers) / len(centers) if centers else 0.
                    self.add_component(team, name, kind, geom, (geom, *(g for g, _ in fittings[fastener_count:])),
                                       axial_support=axial_support)
            if component_damage and robot.adc_mount_parts:
                self.add_practice_components(team, robot)
            if component_damage and not robot.passive_shovel and (robot.deke_drive or robot.hardware):
                self.add_motor_components(team)
            for i, cable in enumerate(robot.cables):
                geoms = [model.geom(f"{team}_wire_{i}_{j}").id for j in range(len(cable.points) - 1)]
                self.cables[team].append((cable, geoms))
                for j, geom in enumerate(geoms):
                    self.by_wire[geom] = (team, i, j, cable.target)
        self.pieces = tuple(self.by_geom.values())
        for piece in self.pieces:
            for fitted, loose in piece.fittings:
                self.by_geom[fitted] = self.by_debris[loose] = piece
        self.contact_geoms = self.by_geom.keys() | self.case_by_geom.keys()
        # MuJoCo stores a rigid link's collision hierarchy in its original
        # inertial frame. Keep those boxes so repeated detachments never inflate
        # them cumulatively or rotate the broad phase away from the actual car.
        self.collision_trees = {}
        for link in {int(model.geom_bodyid[p.geom]) for p in self.pieces}:
            start, count = int(model.body_bvhadr[link]), int(model.body_bvhnum[link])
            if count:
                nodes = slice(start, start + count)
                self.collision_trees[link] = (nodes, model.bvh_aabb[nodes].copy(),
                                              model.body_ipos[link].copy(), rotation_matrix(model.body_iquat[link]))
        self.index = {p.geom: i for i, p in enumerate(self.pieces)}
        self.fixtures = [fixtures[p.team, p.name] for p in self.pieces]
        self.bounds = np.array([f.bound for f in self.fixtures])
        self.movable_mounts = tuple((i, p.geom) for i, p in enumerate(self.pieces)
                                    if not self.fixtures[i].locked)
        self.native = native_backend()
        if self.native is not None:
            self.mount_rows = np.array([i for i, _ in self.movable_mounts], dtype=np.int32)
            self.mount_geoms = np.array([g for _, g in self.movable_mounts], dtype=np.int32)
        self.mass = np.array([p.mass for p in self.pieces])[:, None]
        self.inertia, self.mass_offsets = [], []
        for piece in self.pieces:
            # The free copy contains every rigidly attached part, including the
            # optical head and its offset PCB. Resolve its inertia into the
            # primary geom's frame, where external contact wrenches are summed.
            geom_rotation = rotation_matrix(model.geom_quat[piece.debris_geom])
            principal = geom_rotation.T @ rotation_matrix(model.body_iquat[piece.body])
            self.inertia.append((principal * model.body_inertia[piece.body]) @ principal.T)
            self.mass_offsets.append((model.body_ipos[piece.body] - model.geom_pos[piece.debris_geom]) @ geom_rotation)
        self.inertia = np.asarray(self.inertia).reshape(-1,3,3)
        self.mass_offsets = np.asarray(self.mass_offsets).reshape(-1,3)
        self.offset_pieces = np.flatnonzero(np.any(abs(self.mass_offsets) > 1e-8,axis=1))
        self.direct = np.zeros((len(self.pieces), 6))
        # Local wrench, signed contact normals, and absolute contact normals.
        self.case_direct = np.zeros((len(self.components), 12))
        self.case_filtered = np.zeros_like(self.case_direct)
        self.case_impulse = np.zeros(len(self.components))
        self.case_last_contact = np.full(len(self.components), -np.inf)
        self.case_load_since = np.full(len(self.components), np.inf)
        self.case_damage_count = np.zeros(len(self.components), dtype=np.uint8)
        self.case_episode_counted = np.zeros(len(self.components), dtype=bool)
        self.case_response = -np.expm1(-model.opt.timestep / RESPONSE_S)
        self.case_strongest = {}
        self.case_strikes = {}
        self.case_events = []
        self.case_warnings = []
        self.acceleration = np.zeros_like(self.direct)
        self.velocity = np.zeros_like(self.direct)
        # Approximate load transfer through the chassis and fixture. A single
        # 1 ms rigid-body acceleration spike is not a sustained mount load.
        self.transmitted = np.zeros_like(self.direct)
        self.contact_transmitted = np.zeros_like(self.direct)
        self.recent_collider = {}
        self.shock_response = -np.expm1(-model.opt.timestep/.012)
        self.strongest = {}
        self.unsupported = set()

    def add_component(self, team, name, kind, frame, geoms, *, axial_support=0.):
        strength = strength_for(kind)
        axis = int(np.argmin(self.model.geom_size[frame])) if strength.board else None
        index = len(self.components)
        self.components.append(Component(team, name, kind, frame, strength, axis, axial_support))
        for geom in geoms:
            self.case_by_geom[geom] = index

    def add_practice_components(self, team, robot):
        # This built-in car has solid electronics and sensors with a fixed
        # supply topology, rather than a contestant wiring declaration.
        probes = [(sensor, sensor_housings(sensor, robot.design)) for sensor in robot.sensors]
        self.practice_power[team] = tuple(device for s, housings in probes
                                          for device in (tuple(h.id for h in housings) or (s["id"],)))
        for name, kind in (("battery", "battery"), ("drive", "motor_driver"), ("controller", "stm32h7")):
            geom = self.model.geom(f"{team}_{name}").id
            self.add_component(team, name, kind, geom, (geom,))
        for sensor, housings in probes:
            if sensor["kind"] == "adc":
                continue
            for housing in housings:
                geom = self.model.geom(f"{team}_sensor_{housing.id}").id
                self.add_component(team, housing.id, sensor["kind"], geom, (geom,))

    def add_motor_components(self, team):
        # Track direct strikes to exposed metal motor/gearbox housings only.
        # Rubber-tire sidewall contacts do not snap gearbox output shafts.
        for channel in MOTOR_CHANNELS:
            prefix = f"{team}_{channel}"
            motor = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, f"{prefix}_drive")
            if motor < 0:
                continue
            housings = tuple(self.model.geom(f"{prefix}_motor_{i}").id for i in range(len(deke.motor_hulls())))
            if housings:
                self.add_component(team, "motor/" + channel, "motor", motor, housings)

    def reset_motion(self, team):
        for i, piece in enumerate(self.pieces):
            if piece.team == team:
                self.transmitted[i] = 0.
                self.contact_transmitted[i] = 0.
                self.recent_collider.pop(piece.geom, None)
        for i, part in enumerate(self.components):
            if part.team == team:
                self.case_filtered[i] = 0.
                self.case_impulse[i] = 0.
                self.case_last_contact[i] = -np.inf
                self.case_load_since[i] = np.inf
                self.case_strikes.pop(i, None)

    def loose_transform(self, part):
        """Map an installed point or axis to the same point on the loose copy."""
        installed = self.data.geom_xmat[part.geom].reshape(3, 3)
        released = self.data.geom_xmat[part.debris_geom].reshape(3, 3)
        rotation = released @ installed.T
        offset = self.data.geom_xpos[part.debris_geom] - rotation @ self.data.geom_xpos[part.geom]
        return rotation, offset

    def carry_with_car(self, team, old_pose, new_pose):
        if not self.carried_parts[team]:
            return
        inverse = old_pose[3:].copy()
        inverse[1:] *= -1
        rotation = np.empty(4)
        mj.mju_mulQuat(rotation, new_pose[3:], inverse)
        axes = rotation_matrix(rotation)
        for name in self.carried_parts[team]:
            part = self.dropped[team][name]
            pose = self.data.qpos[part.qpos:part.qpos+7]
            pose[:3] = new_pose[:3] + axes @ (pose[:3] - old_pose[:3])
            mj.mju_mulQuat(pose[3:], rotation, pose[3:].copy())
            self.data.qvel[part.qvel:part.qvel+6] = 0.
            self.data.qacc_warmstart[part.qvel:part.qvel+6] = 0.

    def park_carried_parts(self, team):
        model = self.model
        saved = self.parked_solids[team]
        for name in self.carried_parts[team]:
            part = self.dropped[team][name]
            for geom in (part.debris_geom, *(loose for _, loose in part.fittings)):
                saved.setdefault(geom, (int(model.geom_contype[geom]), int(model.geom_conaffinity[geom]),
                                        int(model.geom_group[geom])))
                model.geom_contype[geom] = model.geom_conaffinity[geom] = 0
                model.geom_group[geom] = 5

    def restore_carried_parts(self, team):
        model = self.model
        saved = self.parked_solids[team]
        for geom, (contype, affinity, group) in saved.items():
            if geom not in self.disabled_geoms:
                model.geom_contype[geom], model.geom_conaffinity[geom], model.geom_group[geom] = contype, affinity, group
        saved.clear()

    def collect(self, geom, other, position, force, torque, closing=0., *, normal=None):
        # Use one current housing frame across all of this device's contact solids.
        piece = self.by_geom.get(geom)
        loose = self.by_debris.get(geom)
        index = self.case_by_geom.get(geom)
        if piece is None and loose is None and index is None:
            return
        normal = force if normal is None else normal
        reference = (piece.geom if piece is not None else loose.debris_geom if loose is not None
                     else self.components[index].frame)
        if (support := self.motor_supports.get(index)) is not None:
            wheel, chassis, side = support
            axes = self.data.xmat[chassis].reshape(3, 3)
            lateral = axes[:, 1]
            if geom == wheel and (normal @ lateral)**2 < .5 * (normal @ normal):
                return  # Tread loads are carried by the wheel without a side strike.
            # The gearbox reacts the side load at the inboard end of the hub.
            origin = self.data.geom_xpos[wheel] - side * self.model.geom_size[wheel, 1] * lateral
        else:
            axes = self.data.geom_xmat[reference].reshape(3, 3)
            origin = self.data.geom_xpos[reference]
        local_force = force @ axes
        local_moment = (torque + cross3(position - origin, force)) @ axes
        magnitude = float(force @ force)
        if piece is not None:
            wrench = self.direct[self.index[reference]]
            wrench[:3] += local_force
            wrench[3:] += local_moment
            if magnitude > self.strongest.get(reference, (-1., 0))[0]:
                self.strongest[reference] = (magnitude, other)
        if index is not None:
            load = self.case_direct[index]
            local_normal = normal @ axes
            load[:3] += local_force
            support = self.components[index].axial_support
            # A locknut pair reacts bending at the gripped section of the barrel.
            load[3:6] += local_moment
            if support:
                load[3] += support * local_force[1]
                load[4] -= support * local_force[0]
            load[6:9] += local_normal
            load[9:] += np.abs(local_normal)
            if magnitude > self.case_strongest.get(index, (-1., 0))[0]:
                self.case_strongest[index] = (magnitude, other)
            if closing >= MIN_CLOSING_SPEED and magnitude >= MIN_IMPACT_FORCE**2:
                self.case_strikes[index] = (self.data.time, closing)

    def case_failures(self, off_field, detachments):
        self.case_warnings = []
        if not self.components:
            return []
        now_t = self.data.time
        dt = self.model.opt.timestep
        gaps = now_t - self.case_last_contact
        expired = gaps > IMPULSE_GAP_S + 1e-9
        self.case_impulse[expired] = 0.
        self.case_episode_counted[expired] = False
        if not self.case_strongest:
            # Pending filtered loads still decay, but a tick with no contact
            # cannot sustain a load or record either damage episode.
            self.case_filtered += self.case_response * (self.case_direct - self.case_filtered)
            self.case_load_since.fill(np.inf)
            return []

        # Cap single-tick non-physical rigid CAD-wedging spikes before 20 ms
        # filtering and impulse integration (physical ceiling ~450 N/tick).
        capped = self.case_direct.copy()
        fn_mags = np.linalg.norm(capped[:, :3], axis=1)
        over = fn_mags > MAX_CONTACT_FORCE
        if np.any(over):
            scale = MAX_CONTACT_FORCE / fn_mags[over]
            capped[over, :3] *= scale[:, None]
            capped[over, 3:6] *= scale[:, None]
            fn_mags[over] = MAX_CONTACT_FORCE
        na_mags = np.linalg.norm(capped[:, 9:12], axis=1)
        over_n = na_mags > MAX_CONTACT_FORCE
        if np.any(over_n):
            scale_n = MAX_CONTACT_FORCE / na_mags[over_n]
            capped[over_n, 6:9] *= scale_n[:, None]
            capped[over_n, 9:12] *= scale_n[:, None]

        self.case_filtered += self.case_response * (capped - self.case_filtered)
        failures = []
        contacts = sorted(self.case_strongest)
        previous_loads = self.case_load_since[contacts]
        self.case_load_since.fill(np.inf)
        for i, load_since in zip(contacts, previous_loads):
            part = self.components[i]
            loose = self.dropped[part.team].get(part.name)
            active = loose.debris_geom if loose is not None else part.frame
            if (active in self.disabled_geoms or part.frame in detachments or part.team in off_field
                    or part.name in self.fractured[part.team]):
                continue

            f_inst = float(fn_mags[i])
            if part.strength.board:
                inst_face = (np.abs(capped[i, 6:9]) + capped[i, 9:12]) * .5
                f_inst = max(f_inst, length3(inst_face))

            if f_inst >= IMPULSE_MIN_FORCE:
                self.case_impulse[i] += f_inst * dt
                self.case_last_contact[i] = now_t

            force_limit = part.strength.force_limit
            if f_inst >= force_limit:
                self.case_load_since[i] = now_t if gaps[i] > 1.5 * dt or load_since == np.inf else load_since

            load_duration = now_t - self.case_load_since[i] + dt
            if (self.case_episode_counted[i] or self.case_damage_count[i] >= DAMAGE_EPISODES_REQUIRED
                    or load_duration + 1e-9 < MIN_CONTACT_DURATION_S):
                continue
            force, moment, normals, normal_total = self.case_filtered[i].reshape(4, 3)
            contact_force = length3(force)
            if part.strength.board:
                filt_face = (np.abs(normals) + normal_total) * .5
                contact_force = max(contact_force, length3(filt_face))
            impulse_limit = part.strength.impulse_limit
            impulse = float(self.case_impulse[i])
            if contact_force < force_limit or impulse < impulse_limit:
                continue

            _, collider = self.case_strongest[i]
            started, closing = self.case_strikes.get(i, (-np.inf, 0.))
            impact = now_t - started <= IMPACT_WINDOW_S
            bend = moment.copy()
            if part.board_axis is not None:
                bend[part.board_axis] *= .5
            bending_moment = length3(bend)
            ratio = min(contact_force / force_limit, impulse / impulse_limit)
            other = self.model.geom(collider).name
            self.case_episode_counted[i] = True
            self.case_damage_count[i] += 1
            count = int(self.case_damage_count[i])
            details = self.diagnostics[part.team, part.name] = {
                "damage_count": count,
                "damage_required": DAMAGE_EPISODES_REQUIRED,
                "component_kind": part.kind,
                "housing_load_type": "impact" if impact else "crush",
                "force_local_n": force.round(4).tolist(),
                "moment_local_nm": moment.round(6).tolist(),
                "direct_force_local_n": self.case_direct[i, :3].round(4).tolist(),
                "housing_force_n": round(contact_force, 4),
                "housing_moment_nm": round(bending_moment, 6),
                "impulse_ns": round(impulse, 4),
                "impact_speed_m_s": round(closing, 4) if impact else None,
                "housing_force_limit_n": force_limit,
                "impulse_limit_ns": impulse_limit,
                "housing_load_ratio": round(float(ratio), 4),
            }
            if part.frame in self.index and (method := self.fixtures[self.index[part.frame]].method):
                details["fastener"] = method
            event = (part.team, part.name, other)
            if count < DAMAGE_EPISODES_REQUIRED:
                self.case_warnings.append(event)
            else:
                details["damage_mode"] = "housing_fracture" if part.kind == "adc" else "component_failure"
                failures.append(event)
        self.case_direct.fill(0.)
        self.case_strongest.clear()
        return failures

    def failures(self, off_field):
        self.diagnostics.clear()
        self.case_events = []
        if not self.pieces:
            self.case_events = self.case_failures(off_field, {}) if self.components else []
            return {}
        m, d = self.model, self.data
        # mj_objectAcceleration includes the -gravity convention. Thus a
        # freely falling device has zero apparent weight, a parked one has mg.
        if self.native is not None:
            self.native.mount_motion(m, d, self.mount_geoms, self.mount_rows, self.acceleration, self.velocity)
        else:
            mj.mj_rnePostConstraint(m, d)
            for i, geom in self.movable_mounts:
                mj.mj_objectAcceleration(m, d, mj.mjtObj.mjOBJ_GEOM, geom, self.acceleration[i], 1)
                mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, geom, self.velocity[i], 1)
        inertia_load = np.empty_like(self.direct)
        inertia_load[:, :3] = -self.mass * self.acceleration[:, 3:]
        spin = self.velocity[:, :3]
        alpha = self.acceleration[:, :3]
        inertia_load[:, 3:] = -(self.inertia @ alpha[:,:,None])[:,:,0] - cross3(spin, (self.inertia @ spin[:,:,None])[:,:,0])
        idx = self.offset_pieces
        if idx.size:
            r = self.mass_offsets[idx]
            inertia_load[idx, :3] -= self.mass[idx] * (
                cross3(alpha[idx], r) + cross3(spin[idx], cross3(spin[idx], r)))
            inertia_load[idx, 3:] += cross3(r, inertia_load[idx, :3])
        self.transmitted += self.shock_response * (inertia_load - self.transmitted)
        # Filter both sides of the same force balance over the mount response
        # time; an unfiltered 1 ms solver reaction cannot be compared with
        # filtered inertial load or a material's sustained breakaway force.
        self.contact_transmitted += self.shock_response * (self.direct - self.contact_transmitted)
        for geom, (_, collider) in self.strongest.items():
            self.recent_collider[geom] = collider
        loads = self.contact_transmitted + self.transmitted
        failures = {}
        candidates = set(np.flatnonzero(np.sum(self.bounds * np.abs(loads), axis=1) >= 1.))
        # Even a light solver-confirmed touch releases an unsecured piece.
        loose_hits = {self.index[g] for g in self.strongest
                      if self.fixtures[self.index[g]].rest_normal is not None}
        for i in sorted(candidates | self.unsupported | loose_hits):
            p = self.pieces[i]
            if p.team in off_field or p.geom in self.disabled_geoms:
                continue
            fixture = self.fixtures[i]
            if fixture.locked:
                continue
            lost_support = i in self.unsupported
            loose_impact = i in loose_hits
            ratios = fixture.load_ratios(loads[i], m.geom_friction[p.geom, 0])
            mode = int(np.argmax(ratios))
            ratio = float(ratios[mode])
            if not (loose_impact or lost_support) and ratio <= 1.:
                continue
            mode_name = "rock" if fixture.modes[mode, 3:].any() else "slide_or_pull"
            mode_name = fixture.tie_failure_mode(mode) or mode_name
            inertia_dominates = fixture.modes[mode] @ (self.transmitted[i] - self.contact_transmitted[i]) > 0.
            collider = self.recent_collider.get(p.geom)
            source = m.geom(collider).name if collider is not None else "chassis_inertia"
            if loose_impact:
                mode_name = "unsecured_contact"
            elif fixture.rest_normal is not None:
                mode_name = "unsecured_motion"
            if inertia_dominates and not loose_impact:
                source = "chassis_inertia"
            if lost_support:
                source = "mount_detached"
            failures[p.geom] = source
            self.diagnostics[p.team, p.name] = {
                "force_local_n": loads[i, :3].round(4).tolist(),
                "moment_local_nm": loads[i, 3:].round(6).tolist(),
                "direct_force_local_n": self.direct[i, :3].round(4).tolist(),
                "transmitted_contact_n": self.contact_transmitted[i, :3].round(4).tolist(),
                "mount_load_ratio": None if lost_support or loose_impact else round(ratio, 4),
                "mount_mode": "support_lost" if lost_support else mode_name,
                "support_geoms": sorted(fixture.supports),
            }
            if fixture.method:
                self.diagnostics[p.team, p.name]["fastener"] = fixture.method
        if self.components:
            self.case_events = self.case_failures(off_field, failures)
        self.direct.fill(0.)
        self.strongest.clear()
        return failures

    def fracture(self, hits):
        for team, device, _ in hits:
            self.fractured[team].add(device)
        for team in {team for team, _, _ in hits}:
            self.update_network(team)

    def disable(self, geom):
        self.model.geom_contype[geom] = self.model.geom_conaffinity[geom] = 0
        self.model.geom_group[geom] = 5
        self.disabled_geoms.add(geom)

    def sever(self, contacts, loads=None):
        changed = set()
        events = []
        self.wire_diagnostics.clear()
        for geom, other in contacts.items():
            team, cable, segment, port = self.by_wire[geom]
            if cable in self.broken[team] or geom in self.disabled_geoms:
                continue
            self.broken[team][cable] = segment
            if cable in self.tethered_wires[team]:
                # The disconnected hanging run no longer spans its terminals.
                for shape in self.cables[team][cable][1]:
                    self.disable(shape)
            else:
                self.disable(geom)
            changed.add(team)
            events.append((team, port, self.model.geom(other).name or "structure"))
            line = self.cables[team][cable][0]
            details = loads[geom].report() if loads is not None else {}
            self.wire_diagnostics.append({
                "cable_index": cable, "segment_index": segment,
                "source": line.source, "target": line.target, "power": line.power, **details,
                **({"jacketed": True, "conductors": line.strands} if line.jacket_diameter else {}),
            })
        for team in changed:
            self.update_network(team)
        return events

    def remove_grounded_debris(self, geoms):
        for geom in geoms:
            part = self.by_debris[geom]
            if part.name in self.tethered_parts[part.team] or part.debris_geom in self.disabled_geoms:
                continue
            self.disable(part.debris_geom)
            for _, loose in part.fittings:
                self.disable(loose)
            self.model.body_gravcomp[part.body] = 1
            self.data.qpos[part.qpos:part.qpos+3] = (0., 0., -3.)
            self.data.qvel[part.qvel:part.qvel+6] = 0.
            self.data.qacc_warmstart[part.qvel:part.qvel+6] = 0.

    def remove_attached_mass(self, part):
        """Subtract the installed rigid solid about the remaining link's new centre of mass."""
        m = self.model
        link = m.geom_bodyid[part.geom]
        # Compiled meshes can have an offset between the housing frame and the
        # principal axes of the physical solid. Both copies use the same mesh.
        orientation = rotation_matrix(m.geom_quat[part.geom]) @ rotation_matrix(m.geom_quat[part.debris_geom]).T
        center = m.geom_pos[part.geom] + orientation @ (m.body_ipos[part.body] - m.geom_pos[part.debris_geom])
        piece_axes = orientation @ rotation_matrix(m.body_iquat[part.body])
        link_axes = rotation_matrix(m.body_iquat[link])
        inertia = (link_axes * m.body_inertia[link]) @ link_axes.T
        inertia -= (piece_axes * m.body_inertia[part.body]) @ piece_axes.T
        mass = m.body_mass[link]
        remaining = mass - part.mass
        delta = center - m.body_ipos[link]
        inertia -= (part.mass * mass / remaining) * ((delta @ delta) * np.eye(3) - np.outer(delta, delta))
        moments, axes = np.linalg.eigh(inertia)
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        m.body_mass[link] = remaining
        m.body_ipos[link] -= (part.mass / remaining) * delta
        m.body_inertia[link] = moments
        mj.mju_mat2Quat(m.body_iquat[link], axes.ravel())
        if link in self.collision_trees:
            nodes, original, origin, old_axes = self.collision_trees[link]
            rotation = old_axes.T @ axes
            m.bvh_aabb[nodes, :3] = original[:, :3] @ rotation + (origin - m.body_ipos[link]) @ axes
            m.bvh_aabb[nodes, 3:] = original[:, 3:] @ np.abs(rotation)
        # The compiler may have cached a coincident inertial frame for this link.
        m.body_sameframe[link] = mj.mjtSameFrame.mjSAMEFRAME_NONE
        for body_ids, frames in ((m.geom_bodyid, m.geom_sameframe), (m.site_bodyid, m.site_sameframe)):
            frames[(body_ids == link) & np.isin(frames, (int(mj.mjtSameFrame.mjSAMEFRAME_INERTIA),
                                                         int(mj.mjtSameFrame.mjSAMEFRAME_INERTIAROT)))] = 0

    def detach(self, hits):
        m, d = self.model, self.data
        changed = set()
        events = []
        # The solver has already applied the contact impulse. Transfer the
        # resulting rigid-body velocity exactly once when the two bodies split.
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        for geom, source in hits.items():
            part = self.by_geom[geom]
            geom = part.geom
            if geom in self.disabled_geoms or self.fixtures[self.index[geom]].locked:
                continue
            rotation = d.geom_xmat[geom]
            pos = d.qpos[part.qpos:part.qpos+7]
            velocity = d.qvel[part.qvel:part.qvel+6]
            pos[:3] = d.geom_xpos[geom]
            mj.mju_mat2Quat(pos[3:], rotation)
            if m.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH:
                # Both copies carry the compiler's mesh-to-principal-axis transform.
                # Solve for the original housing frame so the spare lands in place.
                inv_pos, inv_quat = np.empty(3), np.empty(4)
                mj.mju_negPose(inv_pos, inv_quat, m.geom_pos[part.debris_geom], m.geom_quat[part.debris_geom])
                mj.mju_mulPose(pos[:3], pos[3:], pos[:3].copy(), pos[3:].copy(), inv_pos, inv_quat)
            speed = np.empty(6)
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, geom, speed, 0)
            velocity[:3] = speed[3:]
            body_rot = np.empty(9)
            mj.mju_quat2Mat(body_rot, pos[3:])
            velocity[3:] = body_rot.reshape(3, 3).T @ speed[:3]
            velocity[:3] += cross3(speed[:3], pos[:3] - d.geom_xpos[geom])
            d.qacc_warmstart[part.qvel:part.qvel+6] = 0
            m.body_gravcomp[part.body] = 0
            m.geom_group[part.debris_geom] = 0
            self.remove_attached_mass(part)
            for fitted, loose in part.fittings:
                self.disable(fitted)
                if "_case_" not in m.geom(loose).name:
                    m.geom_group[loose] = 0
            for fitted, loose in ((geom, part.debris_geom), *part.fittings):
                if fitted in self.case_by_geom:
                    self.case_by_geom[loose] = self.case_by_geom[fitted]
                    self.contact_geoms.add(loose)
            self.disable(geom)
            self.dropped[part.team][part.name] = part
            changed.add(part.team)
            events.append((part.team, part.name, source))
            self.unsupported.discard(self.index[geom])
            # Sensors can be seated on another device. Its patch stops carrying
            # load from the next physics step once that device has left the car.
            support = m.geom(geom).name
            for i, fixture in enumerate(self.fixtures):
                if fixture.supports.pop(support, None) is not None:
                    fixture.refresh()
                    self.bounds[i] = fixture.bound
                    lost_seat = fixture.rest_normal is not None and fixture.primary == support
                    if not fixture.locked and (lost_seat or not fixture.supports):
                        if self.pieces[i].geom not in self.disabled_geoms:
                            self.unsupported.add(i)
        if changed:
            # Rebuild subtree masses and solver constants at the reference pose,
            # without resetting live joint positions, velocities or the match clock.
            mj.mj_setConst(m, mj.MjData(m))
            mj.mj_forward(m, d)
        for team in changed:
            self.update_network(team)
        return events

    def update_network(self, team):
        self.network_revision += 1
        dropped = self.dropped[team]
        connections = {}
        tethers = {}
        wired = set()
        unavailable = set(self.fractured[team])
        unpowered = set(unavailable)
        feeds = {}

        def internal_port(device, node):
            if node != device:
                # Separate inputs share the board's case, not its power rail.
                feeds.setdefault(device, []).append((node, False))
                if device in self.fractured[team]:
                    unpowered.add(node)

        for i, (cable, geoms) in enumerate(self.cables[team]):
            source, device = cable.start_device, cable.end_device
            wired.update((source, device))
            if i not in self.broken[team]:
                connections.setdefault(source, set()).add(device)
                connections.setdefault(device, set()).add(source)
                if source in dropped or device in dropped:
                    tethers[i] = (dropped.get(source), dropped.get(device))
            if device == "drive" and not cable.power and cable.target in ("drive.left", "drive.right"):
                device = cable.target
            source_node = supply_node(source, cable.source)
            target_node = supply_node(device, cable.target)
            internal_port(source, source_node)
            internal_port(device, target_node)
            if i in self.broken[team]:
                unavailable.add(target_node)
                if cable.power:
                    unpowered.add(target_node)
            feeds.setdefault(source_node, []).append((target_node, cable.power))
        self.tethered_wires[team] = tethers
        self.tethered_parts[team] = set(dropped) & connections.keys()
        reachable = connections.keys() - dropped.keys()
        frontier = list(reachable)
        while frontier:
            device = frontier.pop()
            added = connections[device] - reachable
            reachable.update(added)
            frontier.extend(added)
        self.carried_parts[team] = set(dropped) & reachable
        # Practice assemblies without simulated leads have no remaining
        # electrical connection to a physically released module.
        released = dropped.keys() - wired
        unavailable.update(released)
        unpowered.update(released)
        if team in self.practice_power:
            devices = ("drive", "controller", *self.practice_power[team])
            feeds.setdefault("battery", []).extend((name, True) for name in devices)
        for sensor, motor in self.encoders[team].items():
            if motor in self.fractured[team]:
                unavailable.add(sensor)

        def downstream(failed, *, power_only):
            pending = list(failed)
            while pending:
                for device, carries_power in feeds.get(pending.pop(), ()):
                    if device not in failed and (carries_power or not power_only):
                        failed.add(device)
                        pending.append(device)
            return frozenset(failed)

        self.offline[team] = downstream(unavailable, power_only=False)
        self.unpowered[team] = downstream(unpowered, power_only=True)
