"""Delivery of camera tag detections and two independent UART byte streams."""

from .bots import ContestantProcess
from .protocol import parse_uart_writes, uart_response_limit


UART_BAUD = 115200
UART_FIFO_BYTES = 4096
UART_BYTE_BITS = 10  # 8N1 framing on the wire.


class ProcessVision(ContestantProcess):
    def __init__(self, exe, devices):
        super().__init__(exe, response_limit=uart_response_limit(devices))
        self.devices = devices

    def reset(self, team):
        fields = " ".join((team, str(len(self.devices)), *self.devices))
        self.start(f"VISION_INIT {fields}\n")

    def step(self, now, frames, received):
        lines = [f"VISION_STEP {now} {len(received)} {len(frames)}"]
        lines.extend(f"{device} {data.hex()}" for device, data in received.items())
        for device, (stamp, values) in frames.items():
            lines.append(" ".join(map(str, (device, stamp, len(values)//9, *values))))
        return self.exchange("\n".join(lines) + "\n", self.parse, {})

    def parse(self, fields):
        if not fields or fields[0] != "VISION":
            raise ValueError("expected VISION response")
        return parse_uart_writes(fields[1:], self.devices)


class VisionLink:
    def __init__(self, processor, control_interval_ms):
        self.processor = processor
        self.devices = processor.devices
        self.byte_budget = UART_BAUD * control_interval_ms // (1000 * UART_BYTE_BITS)
        self.clear()

    def clear(self):
        self.frames = {}
        self.to_bot = {name: bytearray() for name in self.devices}
        self.to_vision = {name: bytearray() for name in self.devices}
        self.online = ()

    def capture(self, history, now, offline):
        self.online = tuple(name for name in self.devices if name not in offline)
        for name in self.devices:
            if name not in self.online:
                self.to_bot[name].clear()
                self.to_vision[name].clear()
                self.frames.pop(name, None)
        if not self.processor.error:
            for name in self.online:
                if history[name] and history[name][-1][0] == now:
                    self.frames[name] = history[name][-1]

    def step(self, now):
        # Drain before calling the board so new writes arrive on a later tick.
        incoming = self.receive(self.to_bot)
        if self.online and not self.processor.error:
            outgoing = self.processor.step(now, self.frames, self.receive(self.to_vision))
            self.queue(self.to_bot, outgoing)
        self.frames.clear()
        return {f"uart/{name}": [(now, list(data))] for name, data in incoming.items()}

    def send(self, writes):
        if not self.processor.error:
            self.queue(self.to_vision, writes)

    def queue(self, streams, writes):
        for name, data in writes.items():
            if name in self.online:
                stream = streams[name]
                stream.extend(data[:UART_FIFO_BYTES - len(stream)])

    def receive(self, streams):
        received = {}
        for name in self.online:
            stream = streams[name]
            if stream:
                received[name] = bytes(stream[:self.byte_budget])
                del stream[:self.byte_budget]
        return received
