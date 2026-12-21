import math

from .physics import BLOCKS, DT, TEAMS
from .protocol import CrewAction, VehicleState


RESET_COST = 3
UNAUTHORIZED_RESET_COST = 4
RESET_SERVICE_MS = 3000
RESET_APPROVAL_MS = 200
OCCUPATION_PERIOD_MS = 10_000
# The rule leaves indistinguishable falls to the referee. Use a short contact window.
DOUBLE_DROP_WINDOW_MS = 150
TICK_MS = round(DT * 1000)
PASSIVE_MS = 10_000
REFEREE_SAMPLE_MS = 20
STILL_SPEED = .020  # m/s
STILL_ANGULAR_SPEED = .18  # rad/s
STILL_DISTANCE = .010  # m from the first slow sample
STILL_QUAT_DOT = math.cos(math.radians(5) / 2)
RULINGS = frozenset(("no_show", "false_start", "intrusion", "forfeit", "disqualification"))


class Referee:
    def __init__(self, world):
        self.world = world
        self.scores = dict.fromkeys(TEAMS, 0)
        self.last_touch = {n: set() for n in BLOCKS}
        self.events = []
        self.occupant = None
        self.since = None
        self.occupation_paid = 0
        self.pending_resets = set()
        self.reset_request_ms = {}
        self.reset_ready_ms = {}
        self.approved_resets = set()
        self.waiting_start = set()
        self.has_climbed = set()
        self.pre_climb_reset_cost = dict.fromkeys(TEAMS, 0)
        self.last_car_contact_ms = None
        self.pending_drop = None
        self.lift_started = dict.fromkeys(TEAMS)
        self.pitch_marked = dict.fromkeys(TEAMS, False)
        self.blade_marked = dict.fromkeys(TEAMS, False)
        self.power_states = dict.fromkeys(TEAMS, "normal")
        self.still_start = {}
        self.both_down_since = None
        self.false_starts = dict.fromkeys(TEAMS, 0)
        self.disqualified = set()

    def event(self, kind, team=None, points=0, **data):
        if points:
            self.scores[team] += points
        self.events.append({"ms": self.world.tick * TICK_MS,
                            "kind": kind, "team": team, "points": points, **data})

    def apply_ruling(self, kind, team, duration_ms):
        other = TEAMS[1-TEAMS.index(team)]
        if kind == "false_start":
            self.false_starts[team] += 1
            self.event(kind, team, attempts=self.false_starts[team])
            if self.false_starts[team] >= 3:
                self.disqualified.add(team)
                self.event("disqualification", team, reason=kind)
        elif kind == "intrusion":
            self.event(kind, other, 1, actor=team)
        elif kind == "disqualification":
            self.disqualified.add(team)
            self.event(kind, team)
        else:
            self.disqualified.add(team)
            points = 12 if self.world.tick == 0 else (duration_ms-self.world.tick*TICK_MS)//10_000
            self.event(kind, other, points, actor=team)

    def vehicle_state(self, team):
        if team in self.reset_ready_ms:
            return VehicleState.RESETTING
        if team in self.approved_resets:
            return VehicleState.RESET_APPROVED
        if team in self.pending_resets:
            return VehicleState.RESET_REQUESTED
        if team in self.waiting_start:
            return VehicleState.WAITING_START
        return VehicleState.RUNNING

    def reset_remaining_ms(self, team):
        return max(0, self.reset_ready_ms.get(team, 0) - self.world.tick*TICK_MS)

    def clear_reset_request(self, team):
        self.pending_resets.discard(team)
        self.reset_request_ms.pop(team, None)
        self.approved_resets.discard(team)

    def both_down_eligible(self):
        return (not (self.world.off_field or self.approved_resets or self.waiting_start) and
                not any(self.world.on_stage.values()))

    def both_down_remaining_ms(self):
        if self.both_down_since is None or not self.both_down_eligible():
            return None
        return max(0, PASSIVE_MS - (self.world.tick*TICK_MS - self.both_down_since))

    def return_reset_vehicles(self, manual_teams):
        now = self.world.tick*TICK_MS
        launched = set()
        for team, ready in tuple(self.reset_ready_ms.items()):
            if now < ready or not self.world.place_robot(team):
                continue
            del self.reset_ready_ms[team]
            self.event("reset_ready", team)
            if team in manual_teams:
                self.waiting_start.add(team)
            else:
                launched.add(team)
                self.event("launch", team)
        return launched

    def process_crew(self, decisions, manual_teams, *, launch_only=False):
        now = self.world.tick*TICK_MS
        launched = set()
        for team in TEAMS:
            if team in self.reset_ready_ms:
                continue
            state = self.vehicle_state(team)
            action = decisions.get(team, CrewAction.WAIT)
            if launch_only and (state != VehicleState.WAITING_START or action != CrewAction.START):
                continue
            if state == VehicleState.WAITING_START:
                if action == CrewAction.START:
                    self.waiting_start.remove(team)
                    launched.add(team)
                    self.event("launch", team)
                elif action in (CrewAction.RESTART, CrewAction.FORCE_RESET):
                    self.waiting_start.remove(team)
                    self.begin_reset(team, now, authorized=False)
                continue
            if action == CrewAction.REQUEST_RESET and state == VehicleState.RUNNING:
                self.pending_resets.add(team)
                self.reset_request_ms[team] = now
                self.event("reset_request", team)
                continue
            if action == CrewAction.CANCEL_RESET and state in (VehicleState.RESET_REQUESTED,
                                                               VehicleState.RESET_APPROVED):
                self.clear_reset_request(team)
                self.event("reset_cancelled", team)
                continue
            if action in (CrewAction.RESTART, CrewAction.FORCE_RESET):
                self.begin_reset(team, now, authorized=state == VehicleState.RESET_APPROVED)
                continue
            if (state == VehicleState.RESET_REQUESTED and now >= self.reset_request_ms[team]+RESET_APPROVAL_MS
                    and self.world.spawn_clear(team)):
                self.pending_resets.remove(team)
                self.approved_resets.add(team)
                self.event("reset_approved", team)
                if team not in manual_teams:
                    self.begin_reset(team, now, authorized=True)
        return launched

    def begin_reset(self, team, now, authorized):
        points = RESET_COST if authorized else UNAUTHORIZED_RESET_COST
        if team not in self.has_climbed:
            previous = self.pre_climb_reset_cost[team]
            self.pre_climb_reset_cost[team] = max(previous, points)
            points = max(0, points-previous)
        self.schedule_restart(team, now, "reset" if authorized else "reset_unauthorized", points)

    def schedule_restart(self, team, now, reason, points=0):
        if self.pending_drop is not None and self.pending_drop[1] == team:
            # Removing the remaining car ends its opportunity to land during the window.
            self.settle_drop()
        self.last_car_contact_ms = None
        self.clear_reset_request(team)
        self.waiting_start.discard(team)
        self.still_start.pop(team, None)
        self.both_down_since = None
        other = TEAMS[1-TEAMS.index(team)]
        self.world.take_robot_off_field(team)
        self.update_occupation()
        self.reset_ready_ms[team] = now+RESET_SERVICE_MS
        penalty = reason in ("reset", "reset_unauthorized", "passive_restart")
        self.event(reason, other if penalty else team, points, actor=team)

    def update_inactivity(self):
        now = self.world.tick * TICK_MS
        if now % REFEREE_SAMPLE_MS:
            return
        self.both_down_since = self.continuous(self.both_down_since, self.both_down_eligible(), now)
        if self.both_down_since is not None and now - self.both_down_since >= PASSIVE_MS:
            for team in TEAMS:
                self.schedule_restart(team, now, "both_down_restart")
            return
        for team in TEAMS:
            if self.stationary_on_stage(team, now):
                self.schedule_restart(team, now, "passive_restart", 1)

    def stationary_on_stage(self, team, now):
        joint = self.world.data.joint(f"{team}_joint")
        speed = joint.qvel
        if (not self.world.on_stage[team] or team in self.world.off_field
                or speed[:3] @ speed[:3] > STILL_SPEED**2
                or speed[3:] @ speed[3:] > STILL_ANGULAR_SPEED**2):
            self.still_start.pop(team, None)
            return False
        pose = joint.qpos
        if team in self.still_start:
            since, origin = self.still_start[team]
            travel = pose[:3] - origin[:3]
            # Catch slow pushing and turning, including motion across the yaw wrap.
            if (travel @ travel < STILL_DISTANCE**2
                    and abs(pose[3:] @ origin[3:]) > STILL_QUAT_DOT):
                return now - since > PASSIVE_MS
        self.still_start[team] = (now, pose.copy())
        return False

    @staticmethod
    def continuous(since, active, now):
        return (now if since is None else since) if active else None

    def occupation_ms(self):
        return (self.world.tick - self.since) * TICK_MS if self.since is not None else 0

    def update_occupation(self):
        solo = [t for t in TEAMS if self.world.on_stage[t]]
        owner = solo[0] if len(solo) == 1 else None
        if self.occupant is not None:
            due = self.occupation_ms() // OCCUPATION_PERIOD_MS
            if due > self.occupation_paid:
                self.event("occupation", self.occupant, due - self.occupation_paid)
                self.occupation_paid = due
        if owner != self.occupant:
            self.occupant, self.since = owner, self.world.tick if owner else None
            self.occupation_paid = 0

    def settle_drop(self):
        if self.pending_drop is not None:
            loser, survivor, landed_ms = self.pending_drop
            self.pending_drop = None
            self.event("drop", survivor, 1, actor=loser, landed_ms=landed_ms)

    def update_drops(self, was, car_contact):
        now = self.world.tick * TICK_MS
        if car_contact:
            self.last_car_contact_ms = now
        drops = [t for t in TEAMS if was[t] and not self.world.on_stage[t]]
        if self.pending_drop is not None:
            loser, survivor, landed_ms = self.pending_drop
            deadline = landed_ms + DOUBLE_DROP_WINDOW_MS
            if survivor in drops and not self.world.on_stage[loser] and now <= deadline:
                self.pending_drop = None
                self.event("double_drop", landed_ms=landed_ms)
                return
            if now >= deadline or self.world.on_stage[loser]:
                self.settle_drop()
        if len(drops) == 2:
            self.event("double_drop", landed_ms=now)
        elif drops:
            loser = drops[0]
            other = TEAMS[1-TEAMS.index(loser)]
            score = int(was[other] and self.world.on_stage[other])
            recent_contact = (self.last_car_contact_ms is not None and
                              now - self.last_car_contact_ms <= DOUBLE_DROP_WINDOW_MS)
            if score and recent_contact:
                self.pending_drop = (loser, other, now)
            else:
                self.event("drop", other, score, actor=loser, landed_ms=now)

    def update(self, contacts, actions):
        was = dict(self.world.on_stage)
        grounded = self.world.update_support(contacts)
        for t in TEAMS:
            if self.world.on_stage[t] and not was[t]:
                self.has_climbed.add(t)
                self.event("climb", t)
        pair = any(self.world.geom_entity[a] in TEAMS and self.world.geom_entity[b] in TEAMS
                   and self.world.geom_entity[a] != self.world.geom_entity[b] for a, b in contacts)
        self.update_drops(was, pair)
        self.update_occupation()
        self.update_blocks(contacts, grounded)
        self.update_telemetry(contacts, pair)
        self.update_inactivity()

    def update_blocks(self, contacts, grounded):
        touched = {}
        pairs = set()
        blocks = self.world.block_names
        for a, b in contacts:
            if a in blocks and b in blocks:
                pairs.add((blocks[a], blocks[b]))
            elif a in blocks and (team := self.world.geom_entity[b]) in TEAMS:
                touched.setdefault(blocks[a], set()).add(team)
            elif b in blocks and (team := self.world.geom_entity[a]) in TEAMS:
                touched.setdefault(blocks[b], set()).add(team)
        if pairs:
            self.transfer_block_pushes(pairs, touched)
        else:
            self.last_touch.update(touched)
        for name in BLOCKS:
            if name not in self.world.alive or f"block:{name}" not in grounded:
                continue
            authors = self.last_touch[name]
            author = next(iter(authors)) if len(authors) == 1 else None
            if author == name:
                self.event("own_block", TEAMS[1-TEAMS.index(author)], 5, block=name, actor=author)
            elif author:
                self.event("block", author, 1 if name == "neutral" else 3, block=name)
            else:
                self.event("block_unscored", block=name)
            self.world.remove_block(name)

    def transfer_block_pushes(self, pairs, touched):
        pushes = self.world.block_pushes
        paths = {name: set() for name in BLOCKS}
        sources = dict(touched)
        for a, b in pairs:
            for source, target in ((a, b), (b, a)):
                if (source, target) in pushes:
                    paths[source].add(target)
                    sources.setdefault(source, self.last_touch[source])
                elif (target, source) not in pushes:
                    # Resting neighbours can transmit a current push through
                    # a chain. Resting contact alone never creates a source.
                    paths[source].add(target)
        credited = {}
        for source, teams in sources.items():
            pending = [source]
            seen = {source}
            while pending:
                name = pending.pop()
                credited.setdefault(name, set()).update(teams)
                neighbours = paths[name] - seen
                pending.extend(neighbours)
                seen.update(neighbours)
        self.last_touch.update(credited)

    def update_telemetry(self, contacts, pair):
        for team in TEAMS:
            power = self.world.powers[team]
            status = "stopped" if power.shutdown else "limited" if power.limited else "normal"
            if status != self.power_states[team]:
                kind = {"stopped": "shutdown", "limited": "power_limit", "normal": "power_recovered"}[status]
                self.event(kind, team)
                self.power_states[team] = status
            supported = self.world.support[team]
            pitch = self.world.data.xmat[self.world.body[team]][6]
            wheel_ids = self.world.wheel_geom[team]
            heights = [self.world.data.geom_xpos[i][2] for i in wheel_ids]
            gap = min(heights[:2]) - max(heights[2:])
            tilted = pair and gap > .003 and not any(supported[:2]) and any(supported[2:]) and pitch > .025
            if tilted and self.lift_started[team] is None:
                self.lift_started[team] = self.world.tick
            if not tilted:
                self.lift_started[team] = None
                if gap < .0015:
                    self.pitch_marked[team] = False
            if tilted and not self.pitch_marked[team] and (self.world.tick - self.lift_started[team]) * TICK_MS >= 20:
                self.event("nose_lift", team)
                self.pitch_marked[team] = True
            blade = self.world.lift_angle(team)
            blade_touched = any(
                (a in self.world.lift_geoms[team] or b in self.world.lift_geoms[team]) and
                any(self.world.geom_entity[g] in TEAMS and self.world.geom_entity[g] != team for g in (a, b))
                for a, b in contacts
            )
            lifted = blade_touched and blade > .14 and any(supported[:2])
            if lifted and not self.blade_marked[team]:
                self.event("blade_lift", team)
                self.blade_marked[team] = True
            if blade < .07:
                self.blade_marked[team] = False
