from collections import deque
import math

import mujoco as mj
import numpy as np

from .camera import (DEFAULT_FPS, WIDTH, HEIGHT as IMAGE_HEIGHT, TAG_FACES, TAG_FOVY,
                     face_pixels, frame_due, resolved_tag_cells, visible_face_boundary)
from .catalog import SENSORS, WHEEL_CHANNELS
from .hardware import FLAT_EDGE_RANGE, LIDAR_MAX_RANGE, LIDAR_MIN_RANGE, camera_axes, rangefinder_axes, sensor_housings
from .physics import BLOCKS, HEIGHT, STAGE, START_DEPTH, START_WIDTH, START_ZONES, TEAMS
from .protocol import ADC_HISTORY_SIZE
from .referee_native import native_backend
from .reference_2026 import (CAMERA_AIM, CAMERA_ORIGIN, CAMERA_UP,
                             LIDAR_ORIGIN,
                             RANGEFINDER_MOUNTS, lidar_structure)


ANGLES = np.arange(500) * (math.tau / 500)
SCAN = np.column_stack((np.cos(ANGLES), np.sin(ANGLES), np.zeros(500)))
REFERENCE_ECHOES = np.array([np.inf if distance is None else distance / 1000 for distance in lidar_structure()])
RPM = 60 / math.tau
GRAY_STOP_POSITIONS = (0., .23, .56, .84, 1.)
GRAY_STAGE_REFLECTION = (.86, .49, .12, .045, .025)
# GP2Y0A02YK0F model used by the 2025 reference. Distance/voltage points
# from Sharp E4-A00101EN, Fig. 2. Below 10 cm is extrapolated.
ADC_DISTANCES = (0., .05, .10, .15, .20, .25, .30, .40, .50, .60, .80, 1., 1.50)
ADC_VOLTAGES = (0., 1.10, 2.33, 2.75, 2.45, 2.23, 1.99, 1.54, 1.25, 1.05, .82, .66, .40)
ADC_IDLE_VOLTAGE = .40
ADC_REFERENCE_VOLTAGE = 3.3
ADC_MEASUREMENT_MS = 38
# The preset detectors sit on the nose, ahead of the stowed blade.
ADC_MOUNTS = ((.149, -.066, -.55), (.149, 0., 0.), (.149, .066, .55))
ADC_OFFSETS = (-.28, -.19, -.09, 0., .09, .19, .28)
ADC_DIRECTIONS = tuple((math.cos(offset), math.sin(offset), 1. - abs(offset)) for offset in ADC_OFFSETS)
ADC_PATTERN = np.asarray(ADC_DIRECTIONS)


def rotation_angles(rotation):
    return (math.atan2(rotation[2, 1], rotation[2, 2]),
            math.asin(max(-1., min(1., -rotation[2, 0]))),
            math.atan2(rotation[1, 0], rotation[0, 0]))


DOWN_PROBES = ("edge", "edge_yellow", "gray")


class Sensors:
    def __init__(self, world, team, *, trace_adc=False, trace_down=False):
        self.world = world
        self.team = team
        self.native = native_backend()
        if self.native is not None:
            self.adc_candidate = np.empty(2)
        self.robot = world.robots[TEAMS.index(team)]
        self.body = world.body[team]
        self.shovel_body = world.model.body(f"{team}_lift").id if self.robot.shovel == "lift" else self.body
        # These are views of MuJoCo's live poses, so they follow integration
        # and resets while avoiding repeated indexing and reshape per ray.
        data = world.data
        self.body_frame = data.xpos[self.body], data.xmat[self.body].reshape(3, 3)
        self.shovel_frame = data.xpos[self.shovel_body], data.xmat[self.shovel_body].reshape(3, 3)
        self.visible = np.ones(6, dtype=np.uint8)
        self.visible[5] = 0
        self.external = self.visible.copy()
        self.external[1 + TEAMS.index(team)] = 0
        self.hit = np.empty(1, dtype=np.int32)
        self.history = {s["id"]: deque(maxlen=ADC_HISTORY_SIZE if s["kind"] == "adc" else 1)
                        for s in self.robot.sensors}
        self.housings = {}
        self.apertures = {}
        self.laser_masks = {}
        self.device_ids = {}
        if self.robot.hardware or self.robot.reference_adc_housings:
            for sensor in self.robot.sensors:
                if not (self.robot.hardware or self.robot.adc_mount_parts) and sensor["kind"] not in ("adc", "tag"):
                    continue
                housings = sensor_housings(sensor, self.robot.design)
                self.housings[sensor["id"]] = [
                    world.model.geom(f"{team}_sensor_{housing.id}").id
                    for housing in housings
                ]
                self.device_ids[sensor["id"]] = tuple(h.id for h in housings) or (sensor["id"],)
        elif self.robot.deke_drive and self.robot.design is None:
            self.tag_housing = world.model.geom(f"{team}_ref_tag/body").id
            for sensor in self.robot.sensors:
                if sensor["kind"] in ("laser", "edge", "edge_yellow"):
                    self.device_ids[sensor["id"]] = (f'{sensor["id"]}/1', f'{sensor["id"]}/2')
            # The coarse contact hulls fill the four real optical openings.
            # Omit only that probe's housing and the hull containing its opening.
            for name, hull in (("edge/body", "blade"), ("edge_yellow/shovel", "guard_front")):
                if name in self.device_ids:
                    self.apertures[name] = world.model.geom(f"{team}_{hull}").id
                    self.housings[name] = [world.model.geom(f"{team}_ref_{device}").id
                                           for device in self.device_ids[name]]
            # The aligned CAD clears the full optical faces. Only these two
            # solid contact proxies fill holes on the front and rear beam paths.
            for mount, proxies in (("fore_aft", ("blade_2", "assist_0")), ("sides", (None, None))):
                masks = []
                for index, proxy in enumerate(proxies, 1):
                    mask = [world.model.geom(f"{team}_ref_laser/{mount}/{index}").id]
                    if proxy:
                        mask.append(world.model.geom(f"{team}_{proxy}").id)
                    masks.append(mask)
                self.laser_masks[mount] = masks
        elif self.robot.passive_shovel:
            for sensor in self.robot.sensors:
                if not sensor.get("rays"):
                    continue
                name, count = sensor["id"], len(sensor["rays"])
                ids = tuple(f"{name}/{i+1}" for i in range(count)) if count > 1 else (name,)
                self.device_ids[name] = ids
                mounted = [mj.mj_name2id(world.model, mj.mjtObj.mjOBJ_GEOM, f"{team}_ref_{device}")
                           for device in ids]
                if any(geom >= 0 for geom in mounted):
                    self.housings[name] = mounted
        self.offline = frozenset()
        self.adc_samples = {}
        self.adc_hits = {} if trace_adc else None
        self.down_hits = {} if trace_down else None
        self.last_reset = -1

    def clear(self):
        for history in self.history.values():
            history.clear()
        self.adc_samples.clear()
        if self.adc_hits is not None:
            self.adc_hits.clear()
        if self.down_hits is not None:
            self.down_hits.clear()
        self.last_reset = -1

    def ray(self, origin, direction):
        self.world.sync_wires()
        return mj.mj_ray(self.world.model, self.world.data, origin, direction,
                         self.visible, True, -1, self.hit)

    def laser_value(self, origin, direction, ignore=()):
        if ignore:
            groups = self.world.model.geom_group
            index = ignore[0] if len(ignore) == 1 else ignore
            saved = groups[index]
            groups[index] = 5
            try:
                distance = self.ray(origin, direction)
            finally:
                groups[index] = saved
        else:
            distance = self.ray(origin, direction)
        return round(distance * 1000) if .018 <= distance <= 4.5 else -1

    def lidar(self, origin, directions, structure=None):
        self.world.sync_wires()
        model, data = self.world.model, self.world.data
        groups = self.visible if structure is None else self.external
        distances = np.empty(len(directions))
        # Batched angular culling can skip the nearest surface and report a farther hit.
        if self.native is not None:
            self.native.scan_distances(model, data, origin, directions, groups, LIDAR_MAX_RANGE, self.hit, distances)
        else:
            for i, direction in enumerate(np.ascontiguousarray(directions)):
                distance = mj.mj_ray(model, data, origin, direction, groups, True, -1, self.hit)
                distances[i] = distance if 0 <= distance <= LIDAR_MAX_RANGE and self.hit[0] >= 0 else np.inf
        if structure is not None:
            np.minimum(distances, structure, out=distances)
        # A body panel or wire in range reflects a normal return. A hit inside
        # the near blind range still hides everything behind it.
        return [round(distance*1000) if LIDAR_MIN_RANGE <= distance <= LIDAR_MAX_RANGE else -1
                for distance in distances]

    def mounted_rays(self, sensor):
        for origin, aim, _ in self.ray_frames(sensor):
            yield origin, aim

    def ray_frames(self, sensor):
        name = sensor.get("id")
        ids = self.device_ids.get(name, (name,))
        for i, ray in enumerate(sensor["rays"]):
            base, rot = self.frame(ray.get("mount", sensor["mount"]), ids[i] if len(ids) > 1 else ids[0])
            up = rot[:, 2]
            if sensor["kind"] == "adc" and (ray.get("roll") or ray["dir"][2]):
                up = rot @ rangefinder_axes(ray["dir"], ray.get("roll", 0.))[1]
            yield base + rot @ ray["pos"], rot @ ray["dir"], up

    def gray_reflection(self, geom, point):
        x, y, z = point
        if geom == self.world.stage_geom:
            if z < HEIGHT - .001:
                return .12  # The stage wall has its own finish.
            if max(abs(x), abs(y)) <= .245:
                return .20  # Approximate the centre decal as a single printed surface.
            radius = math.hypot(x, y) / (math.sqrt(2.) * STAGE)
            return float(np.interp(radius, GRAY_STOP_POSITIONS, GRAY_STAGE_REFLECTION))
        if geom == self.world.floor_geom:
            for (px, py), reflectance in zip(START_ZONES.values(), (.10, .68)):
                if abs(x-px) <= START_DEPTH / 2 and abs(y-py) <= START_WIDTH / 2:
                    return reflectance
        return .04

    def down_value(self, origin, direction, kind, limit, hits=None):
        distance = self.ray(origin, direction)
        if hits is not None:
            hits.append((None, None) if distance < 0. else
                        (self.world.model.geom(int(self.hit[0])).name, round(distance*1000)))
        if kind in ("edge", "edge_yellow"):
            return int(0 <= distance <= limit)
        if distance < 0:
            return 0
        reflection = self.gray_reflection(self.hit[0], origin + direction * distance)
        return round(65535 * reflection * min(1., (.017 / max(.004, distance))**2))

    def adc_value(self, origin, aim, axis, hits=None):
        side = np.cross(axis, aim)
        if self.native is not None:
            self.world.sync_wires()
            hit_geom = self.native.adc_best(self.world.model, self.world.data, origin, aim, side, self.visible,
                                            ADC_PATTERN, ADC_DISTANCES[-1], self.hit, self.adc_candidate)
            hit_distance, gain = self.adc_candidate
        else:
            best = float("inf")
            hit_distance, gain = ADC_DISTANCES[-1], 1.
            hit_geom = -1
            for cosine, sine, weight in ADC_DIRECTIONS:
                direction = aim*cosine + side*sine
                distance = self.ray(origin, direction)
                score = distance / weight
                if 0. <= distance <= ADC_DISTANCES[-1] and score < best:
                    best = score
                    hit_distance, gain = distance, weight
                    hit_geom = int(self.hit[0])
        if hits is not None:
            hits.append((None, None) if hit_geom < 0 else
                        (self.world.model.geom(hit_geom).name, round(hit_distance*1000)))
        on_axis = np.interp(hit_distance, ADC_DISTANCES, ADC_VOLTAGES)
        voltage = ADC_IDLE_VOLTAGE + gain * (on_axis - ADC_IDLE_VOLTAGE)
        return round(65535 * min(1., max(0., voltage / ADC_REFERENCE_VOLTAGE)))

    def mask_for(self, device, installed):
        part = self.world.damage.dropped[self.team].get(device)
        return [part.debris_geom, *(loose for _, loose in part.fittings)] if part is not None else installed

    def with_mask(self, mask, read):
        if not mask:
            return read()
        groups = self.world.model.geom_group
        index = mask[0] if len(mask) == 1 else mask
        saved = groups[index]
        groups[index] = 5
        try:
            return read()
        finally:
            groups[index] = saved

    def custom(self, sensor, hits=None):
        name = sensor.get("id")
        housings = self.housings.get(name, [])
        ids = self.device_ids.get(name, (name,))
        rays = list(self.ray_frames(sensor))
        aperture = self.apertures.get(name)

        def read(probe_rays, device, mask):
            if aperture is not None:
                mask = [*mask, aperture]
            return self.with_mask(self.mask_for(device, mask),
                                  lambda: self.custom_readings(sensor, probe_rays, hits))

        if len(housings) > 1:
            return [read([ray], device, [housing] if housing >= 0 else [])[0]
                    for ray, housing, device in zip(rays, housings, ids, strict=True)]
        return read(rays, ids[0], housings)

    def custom_readings(self, sensor, rays, hits=None):
        kind = sensor["kind"]
        if kind in DOWN_PROBES:
            limit = sensor.get("switch_range_m", FLAT_EDGE_RANGE)
            return [self.down_value(origin, aim, kind, limit, hits) for origin, aim, _ in rays]
        if kind == "laser":
            return [self.laser_value(origin, aim) for origin, aim, _ in rays]
        if kind == "adc":
            return [self.adc_value(origin, aim, up, hits) for origin, aim, up in rays]
        origin, aim, up = rays[0]
        if kind in ("tag", "camera"):
            ray = sensor["rays"][0]
            _, rotation = self.frame(ray.get("mount", sensor["mount"]), sensor.get("id"))
            up = rotation @ camera_axes(ray["dir"])[1]
            return self.tag(origin, aim, up, sensor.get("fovy_deg", TAG_FOVY))
        # Rotate the 2D scan plane with the mount. Its first beam is the declared axis.
        side = np.cross(up, aim)
        side /= np.linalg.norm(side)
        directions = SCAN[:, :1]*aim + SCAN[:, 1:2]*side
        return self.lidar(origin, directions)

    def frame(self, mount, device=None):
        origin, axes = self.shovel_frame if mount == "shovel" else self.body_frame
        if (part := self.world.damage.dropped[self.team].get(device)) is not None:
            rotation, offset = self.world.damage.loose_transform(part)
            return rotation @ origin + offset, rotation @ axes
        return origin, axes

    def down(self, kind, mount, limit=FLAT_EDGE_RANGE, hits=None):
        base, rot = self.frame(mount)
        if mount == "shovel":
            # Keep the optical origin above the deck even when the blade scrapes it.
            x, z = (.101, -.038) if self.robot.shovel == "lift" else (.139, -.046)
            half_spacing = .070
        else:
            x, z = (-.112 if mount == "rear" else .108), -.041
            half_spacing = .070
        offsets = (half_spacing, -half_spacing) if kind == "edge" else (-.070, 0, .070)
        direction = -rot[:, 2].copy()
        return [self.down_value(base + rot @ (x, y, z), direction, kind, limit, hits) for y in offsets]

    def outward(self, kind, mount, device=None):
        pos, rot = self.frame("body", device)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        if kind == "lidar":
            if self.robot.deke_drive and self.robot.design is None:
                echoes = None if device in self.world.damage.dropped[self.team] else REFERENCE_ECHOES
                return self.with_mask(self.mask_for(device, []),
                                      lambda: self.lidar(pos + rot @ LIDAR_ORIGIN, SCAN @ rot.T, structure=echoes))
            base = pos + rot @ (0, 0, .042)
            # A full delivered frame uses the current horizontal pose.
            rotation = np.array(((math.cos(yaw), math.sin(yaw), 0),
                                 (-math.sin(yaw), math.cos(yaw), 0), (0, 0, 1)))
            return self.lidar(base, SCAN @ rotation)
        if kind == "adc":
            return self.adc(pos, rot)
        if self.robot.deke_drive:
            values = []
            for i, ((point, aim, _), mask) in enumerate(zip(RANGEFINDER_MOUNTS[mount],
                                                            self.laser_masks.get(mount, ((), ())), strict=True), 1):
                probe = f"laser/{mount}/{i}"
                origin, axes = self.frame("body", probe)
                values.append(self.laser_value(origin + axes @ point, axes @ aim, self.mask_for(probe, mask)))
            return values
        angles = (0., math.pi) if mount == "fore_aft" else (math.pi / 2, -math.pi / 2)
        values = []
        for angle in angles:
            base = pos + rot @ (.095 * math.cos(angle), .091 * math.sin(angle), -.025)
            direction = np.array((math.cos(yaw + angle), math.sin(yaw + angle), 0.))
            values.append(self.laser_value(base, direction))
        return values

    def adc(self, pos, rot, hits=None):
        readings = []
        for x, y, axis in ADC_MOUNTS:
            origin = pos + rot @ (x, y, .027)
            direction = rot @ (math.cos(axis), math.sin(axis), 0.)
            readings.append(self.adc_value(origin, direction, rot[:, 2], hits))
        return readings

    def tag(self, origin=None, aim=None, image_up=None, fovy=TAG_FOVY, *, device=None):
        if origin is None:
            base, rot = self.frame("body", device)
            if self.robot.deke_drive and self.robot.design is None:
                origin, aim, image_up = base + rot @ CAMERA_ORIGIN, rot @ CAMERA_AIM, rot @ CAMERA_UP
            else:
                origin, aim, image_up = base + rot @ (.060, 0, .09), rot[:, 0], rot[:, 2]
        aim = np.asarray(aim) / np.linalg.norm(aim)
        right = np.cross(aim, image_up)
        right /= np.linalg.norm(right)
        up = np.cross(right, aim)
        focal = IMAGE_HEIGHT / (2 * math.tan(math.radians(fovy)/2))
        pixel_center = np.array([(WIDTH-1)/2, (IMAGE_HEIGHT-1)/2])
        basis = np.column_stack((right, -up, aim))
        detections = []
        self.world.sync_wires()
        for tag, name in enumerate(BLOCKS):
            if name not in self.world.alive:
                continue
            body = self.world.block_body[name]
            offset = self.world.data.xpos[body] - origin
            if not .02 < np.linalg.norm(offset) <= 1.5:
                continue
            block_rot = self.world.data.xmat[body].reshape(3, 3)
            offset_cam = offset @ basis
            block_to_cam = block_rot.T @ basis
            geom = self.world.model.body_geomadr[body]
            support = self.block_support(geom)
            for face in TAG_FACES:
                if (offset + block_rot @ face.center) @ (block_rot @ face.normal) >= 0.:
                    continue
                quad_cam = offset_cam + face.corners @ block_to_cam
                if np.any(quad_cam[:,2] <= 0.):
                    continue
                quad = pixel_center + focal*quad_cam[:,:2]/quad_cam[:,2,None]
                if np.any(quad < -.5) or np.any(quad >= (WIDTH-.5, IMAGE_HEIGHT-.5)):
                    continue
                grid_cam = offset_cam + face.code_grid @ block_to_cam
                grid = pixel_center + focal*grid_cam[:,:,:2]/grid_cam[:,:,2,None]
                if not resolved_tag_cells(grid):
                    continue
                outer = self.world.data.xpos[body] + face.corners @ block_rot.T
                visible = visible_face_boundary(outer, support)
                if len(visible) < 3:
                    continue
                if visible is outer:
                    boundary = offset + face.witness_points @ block_rot.T
                else:
                    # Pixels below the supporting floor are the solver contact seam.
                    edges = visible - origin
                    mid = edges.mean(axis=0)
                    edges = mid + (edges-mid)*(1-1e-6)
                    boundary = np.vstack((edges, (edges+np.roll(edges,1,axis=0))/2, mid))
                    vcam = (visible-origin) @ basis
                    quad = pixel_center + focal*vcam[:,:2]/vcam[:,2,None]
                if not all(self.ray(origin, r/np.linalg.norm(r)) >= 0 and self.hit[0] == geom for r in boundary):
                    continue
                u, v = face_pixels(quad)
                rays = aim + ((u-pixel_center[0])/focal)[:,None]*right - ((v-pixel_center[1])/focal)[:,None]*up
                if self.rays_hit_face(origin, rays, geom):
                    printed = grid[(0, 0, -1, -1), (0, -1, -1, 0)]
                    corners = np.floor(printed+.5).astype(int)
                    detections.extend((tag, *corners.ravel().tolist()))
        return detections

    def block_support(self, geom):
        contacts = self.world.data.contact
        geoms = contacts.geom
        for surface, height in ((self.world.stage_geom, HEIGHT), (self.world.floor_geom, 0.)):
            first = (geoms[:,0] == geom) & (geoms[:,1] == surface) & (contacts.frame[:,2] < -.99)
            second = (geoms[:,0] == surface) & (geoms[:,1] == geom) & (contacts.frame[:,2] > .99)
            active = (first | second) & (contacts.dist < 0.)
            if np.any(active):
                return height, -float(contacts.dist[active].min())
        return None

    def rays_hit_face(self, origin, rays, geom):
        if not len(rays):
            return False
        unit = rays / np.linalg.norm(rays, axis=1)[:,None]
        self.world.sync_wires()
        model, data = self.world.model, self.world.data
        # A batched hit on the tag can hide a nearer surface culled by MuJoCo.
        if self.native is not None:
            return self.native.face_visible(model, data, origin, unit, self.visible, geom, self.hit)
        return all(mj.mj_ray(model, data, origin, direction, self.visible, True, -1, self.hit) >= 0
                   and self.hit[0] == geom for direction in np.ascontiguousarray(unit))

    def sample(self, kind, mount, wheel=None, yaw=0., *, device=None, switch_range_m=FLAT_EDGE_RANGE, hits=None):
        if kind in ("edge", "gray"):
            return self.down(kind, mount, switch_range_m, hits)
        if kind in ("lidar", "adc", "laser"):
            return self.outward(kind, mount, device)
        if kind == "tag":
            housing = getattr(self, "tag_housing", None)
            return self.with_mask(self.mask_for(device, [] if housing is None else [housing]),
                                  lambda: self.tag(device=device))
        if kind == "encoder":
            if wheel is not None:
                joint = self.world.wheels[self.team][WHEEL_CHANNELS.index(wheel)]
                return [round(self.world.data.joint(joint).qvel[0] * RPM)]
            return [round(v * RPM) for v in self.world.rpm(self.team)]
        if kind == "power":
            p = self.world.powers[self.team]
            return [round(p.voltage * 1000), round(p.current * 1000), round((25 + p.heat * 65) * 100)]
        _, rot = self.frame(mount, device)
        sin, cos = math.sin(yaw), math.cos(yaw)
        mount_rotation = np.array(((cos, -sin, 0), (sin, cos, 0), (0, 0, 1)))
        rot = rot @ mount_rotation
        angles = rotation_angles(rot)
        speed = np.empty(6)
        body = self.shovel_body if mount == "shovel" else self.body
        # The IMU follows the chassis or shovel frame, not the principal inertia axes.
        part = self.world.damage.dropped[self.team].get(device)
        if part is None:
            mj.mj_objectVelocity(self.world.model, self.world.data, mj.mjtObj.mjOBJ_XBODY, body, speed, 1)
            gyro = mount_rotation.T @ speed[:3]
        else:
            mj.mj_objectVelocity(self.world.model, self.world.data, mj.mjtObj.mjOBJ_XBODY, part.body, speed, 0)
            gyro = rot.T @ speed[:3]
        return [round(math.degrees(a)*100) for a in (*angles, *gyro)]

    def update(self, now):
        if not self.world.controller_online(self.team):
            if self.last_reset != -1:
                self.clear()
            return
        reset = self.world.reset_serial[self.team]
        offline = self.world.damage.offline[self.team]
        changed = offline ^ self.offline if offline is not self.offline else ()
        for s in self.robot.sensors:
            name, kind = s["id"], s["kind"]
            queue = self.history[name]
            ids = self.device_ids.get(name, (name,))
            is_adc = kind == "adc"
            trace = self.adc_hits if is_adc else self.down_hits if kind in DOWN_PROBES else None
            if reset != self.last_reset or (changed and any(k in changed for k in ids)):
                queue.clear()
                self.adc_samples.pop(name, None)
                if trace is not None:
                    trace.pop(name, None)
            missing = [i for i, name in enumerate(ids) if name in offline] if offline else []
            if len(missing) == len(ids):
                continue
            if is_adc:
                # The controller can read the same analog voltage several times per measurement.
                sample = self.adc_samples.get(name)
                if sample is None or now - sample[0] >= ADC_MEASUREMENT_MS:
                    hits = [] if trace is not None else None
                    readings = (self.custom(s, hits) if "rays" in s else
                                self.adc(*self.frame("body"), hits=hits))
                    sample = self.adc_samples[name] = (now, readings, tuple(hits) if hits is not None else None)
            if kind in ("tag", "camera"):
                due = frame_due(now, s.get("fps", DEFAULT_FPS))
            else:
                due = not queue or now % SENSORS[kind][1] == 0
            if due:
                if is_adc:
                    acquired, readings, hits = sample
                    if missing:
                        readings = readings.copy()
                else:
                    acquired = now
                    hits = [] if trace is not None else None
                    readings = self.custom(s, hits) if "rays" in s else self.sample(
                        kind, s["mount"], s.get("wheel"), s.get("yaw", 0.), device=name,
                        switch_range_m=s.get("switch_range_m", FLAT_EDGE_RANGE), hits=hits)
                if self.robot.hardware and kind == "gray":
                    readings = [int(value >= 32768) for value in readings]
                for i in missing:
                    readings[i] = -1 if kind == "laser" else 0
                queue.append((now, readings))
                if trace is not None:
                    if missing:
                        hits = tuple(None if i in missing else hit for i, hit in enumerate(hits))
                    trace[name] = (acquired, tuple(hits))
        self.last_reset = reset
        self.offline = offline

    def observation(self):
        if not self.world.controller_online(self.team):
            return {}
        return {sensor_id: list(history) for sensor_id, history in self.history.items()
                if not self.offline or any(device not in self.offline
                                           for device in self.device_ids.get(sensor_id, (sensor_id,)))}
