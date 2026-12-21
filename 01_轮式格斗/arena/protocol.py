from dataclasses import astuple, dataclass
from enum import IntEnum


UART_WRITE_LIMIT = 512
MAX_SENSORS = 256
ADC_HISTORY_SIZE = 4
MAX_SENSOR_ROWS = MAX_SENSORS * ADC_HISTORY_SIZE


def uart_response_limit(devices):
    # Hex is only the simulator's process envelope. The virtual wire carries bytes.
    return 256 + sum(len(name) + 2 * UART_WRITE_LIMIT + 2 for name in devices)


def parse_uart_writes(fields, devices):
    if not fields:
        return {}
    if fields[0] != "UART" or len(fields) % 2 == 0 or len(fields) == 1:
        raise ValueError("expected UART device bytes")
    writes = {}
    for device, encoded in zip(fields[1::2], fields[2::2], strict=True):
        if device not in devices or device in writes or len(encoded) > UART_WRITE_LIMIT * 2:
            raise ValueError("invalid UART destination or write size")
        writes[device] = bytes.fromhex(encoded)
    return writes


class Occupant(IntEnum):
    NONE = 0
    OWN = 1
    OPPONENT = 2


class CrewAction(IntEnum):
    WAIT = 0
    REQUEST_RESET = 1
    START = 2
    RESTART = 3
    FORCE_RESET = 4
    CANCEL_RESET = 5


class VehicleState(IntEnum):
    WAITING_START = 0
    RUNNING = 1
    RESET_REQUESTED = 2
    RESET_APPROVED = 3
    RESETTING = 4


@dataclass(frozen=True)
class CrewAttitude:
    roll_deg: float
    pitch_deg: float
    yaw_deg: float


@dataclass(frozen=True)
class CrewPosition:
    x_m: float
    y_m: float
    z_m: float


@dataclass(frozen=True)
class CrewDriveCommand:
    left: float
    right: float


@dataclass(frozen=True)
class MatchStatus:
    # Keep field order aligned with CREW_STEP in sdk/crew.hpp.
    remaining_ms: int
    own_score: int
    opponent_score: int
    own_on_stage: bool
    opponent_on_stage: bool
    occupant: Occupant
    occupation_ms: int
    occupation_period_ms: int
    reset_cost: int
    own_reset_pending: bool
    neutral_block_remaining: bool
    own_block_remaining: bool
    opponent_block_remaining: bool
    own_vehicle_state: VehicleState = VehicleState.RUNNING
    reset_remaining_ms: int = 0
    own_attitude: CrewAttitude | None = None
    own_position: CrewPosition | None = None
    opponent_position: CrewPosition | None = None
    opponent_attitude: CrewAttitude | None = None
    own_command: CrewDriveCommand | None = None
    opponent_command: CrewDriveCommand | None = None


def encode_step(now, sensors):
    rows = [(name, stamp, values) for name, history in sensors.items() for stamp, values in history]
    if len(rows) > MAX_SENSOR_ROWS:
        raise ValueError(f"controller observation exceeds {MAX_SENSOR_ROWS} sample rows")
    lines = [f"STEP {now} {len(rows)}"]
    lines.extend(f"{name} {stamp} {len(values)} " + " ".join(map(str, values))
                 for name, stamp, values in rows)
    return "\n".join(lines) + "\n"


def encode_crew_step(now, status, version=1):
    *fields, attitude, own_xyz, opponent_xyz, opponent_attitude, own_command, opponent_command = astuple(status)
    if version < 5:
        # Preserve the removed movement fields as unavailable in old binary packets.
        fields[10:10] = (-1, -1)
    if version == 1:
        del fields[-2:]
    if version >= 4:
        fields.extend(crew_sample(attitude, 3, 100))
    if version >= 5:
        fields.extend(crew_sample(own_xyz, 3, 1_000_000))
        fields.extend(crew_sample(opponent_xyz, 3, 1_000_000))
        fields.extend(crew_sample(opponent_attitude, 3, 100))
        fields.extend(crew_sample(own_command, 2, 1_000_000))
        fields.extend(crew_sample(opponent_command, 2, 1_000_000))
    return f"CREW_STEP {now} " + " ".join(str(int(value)) for value in fields) + "\n"


def crew_sample(values, count, scale):
    return (0,) * (count + 1) if values is None else (1, *(round(value * scale) for value in values))
