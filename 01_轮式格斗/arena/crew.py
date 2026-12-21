from collections import deque
import math

from .bots import ContestantProcess
from .catalog import validate_block
from .protocol import CrewAction, Occupant, VehicleState, encode_crew_step


CREW_INTERVAL_MS = 200


class StarterCrew:
    replay_label = "基准场边队员"
    protocol_version = 2

    def __init__(self, *, stuck_after_ms=1600):
        self.stuck_after_ms = stuck_after_ms

    def start_match(self, team):
        self.still_since = None
        self.positions = deque()
        self.last_request = -10_000

    def stationary(self, now, status):
        position, attitude = status.own_position, status.own_attitude
        samples = self.positions
        if position is None or attitude is None:
            samples.clear()
            return False
        x, y, yaw = position.x_m, position.y_m, attitude.yaw_deg
        samples.append((now, x, y, yaw))
        cutoff = now - 500
        while len(samples) > 1 and samples[1][0] <= cutoff:
            samples.popleft()
        at, start_x, start_y, start_yaw = samples[0]
        if at > cutoff:
            return False
        if at < cutoff:
            next_at, next_x, next_y, next_yaw = samples[1]
            fraction = (cutoff - at) / (next_at - at)
            start_x += (next_x - start_x) * fraction
            start_y += (next_y - start_y) * fraction
            start_yaw += math.remainder(next_yaw - start_yaw, 360) * fraction
        window = [(cutoff, start_x, start_y, start_yaw), *list(samples)[1:]]
        return all((x - px)**2 + (y - py)**2 < .03**2 and abs(math.remainder(yaw - angle, 360)) < 10
                   for _, px, py, angle in window)

    def step(self, now, status):
        state = status.own_vehicle_state
        stationary = self.stationary(now, status)
        if state == VehicleState.WAITING_START:
            self.still_since = None
            return CrewAction.START
        if status.own_on_stage or not status.opponent_on_stage or not stationary:
            self.still_since = None
            if state in (VehicleState.RESET_REQUESTED, VehicleState.RESET_APPROVED):
                return CrewAction.CANCEL_RESET
            return CrewAction.WAIT
        if state == VehicleState.RESET_APPROVED:
            return CrewAction.RESTART
        if state != VehicleState.RUNNING:
            return CrewAction.WAIT
        if self.still_since is None:
            self.still_since = now
        if (status.own_reset_pending or now - self.last_request < 10_000
                or now - self.still_since < self.stuck_after_ms):
            return CrewAction.WAIT
        period = status.occupation_period_ms
        conceded = ((status.occupation_ms + status.remaining_ms) // period - status.occupation_ms // period
                    if status.occupant == Occupant.OPPONENT else 0)
        if status.remaining_ms <= 20_000 or status.own_score > status.opponent_score + conceded:
            return CrewAction.WAIT
        self.last_request = now
        return CrewAction.REQUEST_RESET

    def close(self):
        pass


class ReferenceCrew(StarterCrew):
    def __init__(self, *, block=None, stuck_after_ms=2200):
        super().__init__(stuck_after_ms=stuck_after_ms)
        # With the car facing in from the start zone, negative lateral is right.
        self.block = (1.00, -1.00) if block is None else block

    def placement(self, _suggested):
        return self.block


class ProcessCrew(ContestantProcess):
    replay_label = "参赛场边程序"

    def start_match(self, team):
        self.start(f"CREW_INIT {team}\n", ready_versions=True)

    def placement(self, block):
        if self.protocol_version == 1:
            return block
        def parse(fields):
            if fields == ["PLACE", "DEFAULT"]:
                return block
            if len(fields) != 3 or fields[0] != "PLACE":
                raise ValueError("invalid block placement")
            return validate_block(tuple(map(float, fields[1:])))
        return self.exchange(f"CREW_PLACE {block[0]} {block[1]}\n", parse, block)

    def place_start(self, suggested):
        def parse(fields):
            if fields == ["START_POSE", "DEFAULT"]:
                return suggested
            if len(fields) != 4 or fields[0] != "START_POSE":
                raise ValueError("invalid start pose response")
            return tuple(map(float, fields[1:]))

        inward, lateral, heading = suggested
        return self.exchange(f"CREW_START_POSE {inward} {lateral} {heading}\n", parse, suggested)

    def step(self, now, status):
        parse = self.parse_request if self.protocol_version == 1 else self.parse_action
        return self.exchange(encode_crew_step(now, status, self.protocol_version), parse, CrewAction.WAIT)

    @staticmethod
    def parse_request(fields):
        if fields not in (["RESET", "0"], ["RESET", "1"]):
            raise ValueError
        return fields[1] == "1"

    @staticmethod
    def parse_action(fields):
        actions = {"WAIT": CrewAction.WAIT, "REQUEST_RESET": CrewAction.REQUEST_RESET,
                   "START": CrewAction.START, "RESTART": CrewAction.RESTART,
                   "FORCE_RESET": CrewAction.FORCE_RESET, "CANCEL_RESET": CrewAction.CANCEL_RESET}
        if len(fields) != 2 or fields[0] != "CREW_ACTION" or fields[1] not in actions:
            raise ValueError("invalid crew action")
        return actions[fields[1]]
