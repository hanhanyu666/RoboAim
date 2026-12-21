"""Battery state and the available power along a validated drive feed."""

from dataclasses import dataclass, replace
from math import inf, sqrt


PACK_AMPS = 45.
PACK_CAPACITY_AH = 4.2
PACK_RESISTANCE = 6 * .016  # P42A typical DC impedance, 10 A / 1 s, per cell.
PACK_CUTOFF = 6 * 2.5
DEFAULT_EFFICIENCY = .90
DRIVER_POWER = 1000.
BMS_MILD_SECONDS = .125
BMS_SEVERE_SECONDS = .045
BMS_UNDERVOLT_SECONDS = .050
BMS_COOL_SECONDS = .200
BMS_HOLD_SECONDS = 1.800
# Rounded open-circuit approximation from the low-rate P42A discharge curve,
# in 10% increments of charge. The complete pack still needs a load test.
CELL_VOLTS = (2.5, 3.22, 3.43, 3.55, 3.62, 3.69, 3.77, 3.84, 3.93, 4.04, 4.2)
PACK_FULL_V = 25.2


@dataclass(frozen=True)
class BatteryPack:
    amps: float
    capacity_ah: float
    resistance: float
    cutoff_voltage: float
    cell_volts: tuple[float, ...] = CELL_VOLTS


HIGH_BATTERY = BatteryPack(PACK_AMPS, PACK_CAPACITY_AH, PACK_RESISTANCE, PACK_CUTOFF)
# Capacity, resistance and the discharge curve are simulation estimates for the small pack.
LIGHT_BATTERY = BatteryPack(30., 3.0, .120, 16.8, (2.8, *CELL_VOLTS[1:]))
BATTERY_PACKS = {"high": HIGH_BATTERY, "light": LIGHT_BATTERY}


def pack_voltage(used_ah, pack=HIGH_BATTERY):
    position = min(1., max(0., 1. - used_ah / pack.capacity_ah)) * (len(pack.cell_volts) - 1)
    index = min(int(position), len(pack.cell_volts) - 2)
    first, second = pack.cell_volts[index:index+2]
    voltage = 6 * (first + (second - first) * (position - index))
    return max(pack.cutoff_voltage, min(PACK_FULL_V, voltage))


def battery_snapshot(used_ah, pack=HIGH_BATTERY):
    return {"used_ah": used_ah, "soc": 1. - used_ah / pack.capacity_ah,
            "open_circuit_v": pack_voltage(used_ah, pack)}


def bms_window(amps, volts, pack=HIGH_BATTERY):
    undervoltage = amps > 0. and volts <= pack.cutoff_voltage + 1e-4
    if amps > pack.amps:
        scale = pack.amps / PACK_AMPS
        severe = min(1., max(0., (amps - 70. * scale) / (20. * scale)))
        window = BMS_MILD_SECONDS + (BMS_SEVERE_SECONDS - BMS_MILD_SECONDS) * severe
        if not undervoltage or window <= BMS_UNDERVOLT_SECONDS:
            return window, "overcurrent"
    if undervoltage:
        return BMS_UNDERVOLT_SECONDS, "undervoltage"
    return BMS_COOL_SECONDS, None


def current_for_power(watts, voltage, resistance):
    if watts <= 0.:
        return 0.
    return 2 * watts / (voltage + sqrt(max(0., voltage**2 - 4 * resistance * watts)))


@dataclass(frozen=True)
class PowerStep:
    resistance: float
    auxiliary_amps: float
    minimum_voltage: float
    pass_through: float = inf
    regulator_voltage: float = 0.
    regulator_amps: float = 0.
    efficiency: float = DEFAULT_EFFICIENCY
    # Each load's rated current referred to this side of the drive feed.
    auxiliary_loads: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class DriveRail:
    voltage: float
    current_limit: float
    resistance: float = 0.
    input_steps: tuple = ()

    @property
    def max_power(self):
        return self.current_limit * (self.voltage - self.current_limit * self.resistance)

    def source_current(self, drive_current):
        for auxiliary, input_voltage, resistance, output_voltage, efficiency in reversed(self.input_steps):
            if output_voltage:
                watts = drive_current * output_voltage / efficiency
                drive_current = current_for_power(watts, input_voltage, resistance)
            drive_current += auxiliary
        return drive_current


OFF_RAIL = DriveRail(0., 0.)


@dataclass(frozen=True)
class DriveFeed:
    steps: tuple = ()
    battery: BatteryPack = HIGH_BATTERY

    @property
    def regulated(self):
        return any(step.regulator_voltage for step in self.steps)

    def without_unpowered_loads(self, unpowered):
        if not unpowered:
            return self
        steps = []
        for step in self.steps:
            if any(device in unpowered for device, _ in step.auxiliary_loads):
                amps = sum(current for device, current in step.auxiliary_loads if device not in unpowered)
                step = replace(step, auxiliary_amps=amps)
            steps.append(step)
        return replace(self, steps=tuple(steps))

    def rail(self, used_ah=0.):
        battery = self.battery
        if used_ah >= battery.capacity_ah:
            return OFF_RAIL
        voltage, resistance = pack_voltage(used_ah, battery), battery.resistance
        regulated = self.regulated
        cap = (voltage - battery.cutoff_voltage) / resistance
        if regulated:
            cap = min(battery.amps, cap)
        inputs = []
        for step in self.steps:
            # The drive can lose its current allowance at low charge while
            # the separately wired electronics still draw from the pack.
            auxiliary = step.auxiliary_amps
            voltage -= auxiliary * resistance
            cap = max(0., cap - auxiliary)
            resistance += step.resistance
            if regulated and voltage < step.minimum_voltage:
                inputs.append((auxiliary, 0., 0., 0., step.efficiency))
                return DriveRail(0., 0., resistance, tuple(inputs))
            if resistance:
                cap = min(cap, voltage / (2 * resistance))
                if regulated:
                    cap = min(cap, (voltage - step.minimum_voltage) / resistance)
            if regulated:
                cap = min(cap, step.pass_through)
            inputs.append((auxiliary, voltage, resistance, step.regulator_voltage, step.efficiency))
            if step.regulator_voltage:
                watts = (voltage - cap * resistance) * cap
                cap = min(step.regulator_amps, step.efficiency * watts / step.regulator_voltage)
                voltage, resistance = step.regulator_voltage, 0.
        if regulated and (voltage - cap * resistance) * cap > DRIVER_POWER:
            cap = current_for_power(DRIVER_POWER, voltage, resistance)
        return DriveRail(voltage, cap, resistance, tuple(inputs))
