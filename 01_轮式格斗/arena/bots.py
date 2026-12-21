import math
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from queue import Empty, Full, Queue
import subprocess
from threading import Thread

from .isolation import AppContainer
from .physics import Action
from .protocol import encode_step, parse_uart_writes, uart_response_limit


def values(observation, id, default=()):
    readings = observation.get(id)
    return readings[-1][1] if readings else default


class Starter:
    def __init__(self, robot, style):
        self.robot = robot
        self.style = style
        self.started = 0

    def reset(self, team, now):
        self.started = now
        self.escape_started = None
        self.escape_direction = -1
        self.deployed_at = None
        self.surface_since = None
        self.adc_seen_at = None
        self.adc_turn = 0.

    def front_entry(self, now, elapsed, has_deck):
        if self.deployed_at is None:
            if has_deck and elapsed >= 840:
                if self.surface_since is None:
                    self.surface_since = now
                elif now - self.surface_since >= 140:
                    self.deployed_at = now
            else:
                self.surface_since = None
            if self.deployed_at is None:
                attempt_ms = elapsed % 3500
                speed = -.55 if 1580 <= attempt_ms < 1960 else .98
                return Action(speed, speed)
        since = now - self.deployed_at
        if since < 400:
            return Action()
        if since < 810:
            return Action(.65, -.65)

    def step(self, now, obs):
        elapsed = now - self.started
        approach = 1100 if self.robot.assist == "front" else 1460
        gray = values(obs, "gray/body")
        if gray and self.robot.assist == "front":
            deck = sorted(gray)[len(gray) // 2] > 5600
            entry = self.front_entry(now, elapsed, deck)
            if entry is not None:
                return entry
        elif elapsed < approach:
            direction = -1 if self.robot.assist == "rear" else 1
            return Action(direction * .96, direction * .96)
        if not gray and self.robot.assist == "front" and elapsed < approach + 420:
            return Action()  # Stop and deploy the shovel before using its switch.
        if not gray and self.robot.assist == "front" and elapsed < approach + 810:
            return Action(.65, -.65)  # Turn inward from the offset starting lane.
        if elapsed < 1990 and self.robot.assist == "rear":
            return Action(-.48, .48)
        edge = next((v for mount in ("body", "shovel")
                     if (v := values(obs, f"edge/{mount}"))), ())
        if self.escape_started is not None:
            delta = now - self.escape_started
            if delta < 220:
                return Action(-.48, -.48)
            if delta < 1140:
                turn = .78 * self.escape_direction
                return Action(-turn, turn)
            self.escape_started = None
        if edge and not all(edge):
            # Edge values are [left, right]; steer toward the side that still sees ground.
            if len(edge) == 2:
                self.escape_direction = 1 if edge[0] else -1 if edge[1] else self.escape_direction
            self.escape_started = now
            return Action(-.48, -.48)
        if self.style == "adc":
            adc = values(obs, "adc/body", (0, 0, 0))
            right, front, left = adc if len(adc) == 3 else (0, adc[0], 0)
            if max(left, front, right) >= 18000:
                self.adc_seen_at = now
                self.adc_turn = max(-.55, min(.55, (left - right) / 50000))
                speed = .68 if front >= 32000 else .36
                return Action(min(1., speed-self.adc_turn), min(1., speed+self.adc_turn))
            if self.adc_seen_at is not None and now - self.adc_seen_at < 140:
                return Action(.27-self.adc_turn, .27+self.adc_turn)
        else:
            lidar = values(obs, "lidar/body")
            if lidar:
                hits = [(d, n if n <= 250 else n-500) for n, d in enumerate(lidar)
                        if 180 < d < 620 and (n < 65 or n > 435)]
                if hits:
                    _, index = min(hits)
                    turn = max(-.49, min(.49, index / 84))
                    return Action(min(1., .55-turn), min(1., .55+turn))
        turn = (.065 if elapsed % 5600 < 3300 else -.11) if self.style == "adc" else (
            .17 if elapsed % 4700 < 3200 else -.31)
        return Action(.36-turn, .36+turn)

    def close(self):
        pass


class ContestantProcess:
    def __init__(self, exe: Path, timeout=.8, *, response_limit=256):
        self.exe = exe.resolve()
        self.timeout = timeout
        self.response_limit = response_limit
        self.process = None
        self.container = None
        self.error = None

    def start(self, init, ready_versions=False):
        self.close()
        self.error = None
        self.protocol_version = 1
        self.container = AppContainer()
        try:
            command = self.container.stage(self.exe)
            self.process = subprocess.Popen(command, cwd=self.container.directory, stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                            text=True, encoding="ascii", bufsize=1,
                                            creationflags=subprocess.CREATE_NO_WINDOW)
        except BaseException:
            self.close()
            raise
        self.queue = Queue(maxsize=16)
        self.outgoing = Queue(maxsize=2)
        process, queue, outgoing = self.process, self.queue, self.outgoing

        def collect():
            while True:
                try:
                    line = process.stdout.readline(self.response_limit + 1)
                    queue.put_nowait(line if not line or (len(line) <= self.response_limit
                                                         and line.endswith("\n")) else None)
                    if not line:
                        return
                except (OSError, ValueError):
                    return
                except Full:
                    process.kill()
                    return

        def write():
            while (data := outgoing.get()) is not None:
                try:
                    stream = process.stdin.buffer if isinstance(data, bytes) else process.stdin
                    stream.write(data)
                    stream.flush()
                except (OSError, ValueError):
                    return

        self.reader = Thread(target=collect, daemon=True)
        self.writer = Thread(target=write, daemon=True)
        self.reader.start()
        self.writer.start()
        if self.send(init):
            try:
                reply = self.receive(max(3, self.timeout))
                if ready_versions and reply in ("READY 2\n", "READY 3\n", "READY 4\n", "READY 5\n"):
                    self.protocol_version = int(reply.split()[1])
                elif reply != "READY\n":
                    self.error = "program failed to start or return READY in AppContainer"
            except Empty:
                self.error = "initialization timed out"
        if self.error:
            self.close()

    def send(self, data):
        try:
            self.outgoing.put_nowait(data)
            return True
        except Full:
            self.error = "program stopped reading commands"
            return False

    def process_status(self):
        code = self.process.poll() if self.process is not None else None
        if code == 240:  # Reserved by launch_appcontainer.cpp; child exit codes cannot set it.
            raise RuntimeError("the host could not launch or monitor the entrant AppContainer")
        return code

    def receive(self, timeout):
        try:
            reply = self.queue.get(timeout=timeout)
        except Empty:
            self.process_status()
            raise
        if reply == "":
            # The launcher also owns the stdout pipe. EOF means it has closed its handles.
            # Give Windows a moment to publish its final status before attributing the exit.
            try:
                self.process.wait(timeout=.2)
            except subprocess.TimeoutExpired:
                pass
            self.process_status()
        return reply

    def poll_error(self):
        if not self.error and self.process_status() is not None:
            self.error = "program exited"
        return self.error

    def exchange(self, message, parse, default):
        if self.error:
            return default
        if not self.send(message):
            self.close()
            return default
        try:
            return parse((self.receive(self.timeout) or "").split())
        except Empty:
            self.error = "decision timed out"
        except ValueError:
            self.error = "invalid response or program exited"
        self.close()
        return default

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            try:
                self.outgoing.put_nowait(None)
            except Full:
                pass
            self.writer.join(timeout=1)
            self.reader.join(timeout=1)
            with suppress(OSError):
                self.process.stdin.close()
            self.process.stdout.close()
            self.process = None
        if self.container is not None:
            self.container.close()
            self.container = None


class ProcessBot(ContestantProcess):
    def __init__(self, exe: Path, robot, timeout=.8, *, vision=None):
        self.vision = vision
        self.uart_devices = vision.devices if vision is not None else ()
        self.uart_writes = {}
        super().__init__(exe, timeout, response_limit=uart_response_limit(self.uart_devices))
        self.robot = robot

    def reset(self, team, now):
        robot = self.robot
        mounts = [sensor["id"] for sensor in robot.sensors]
        shovel = "passive" if robot.shovel == "lift" else robot.shovel
        config = (team, robot.assist, shovel, now, robot.chassis, robot.motor,
                  robot.battery, *robot.block, len(mounts), *mounts)
        self.start("INIT " + " ".join(map(str, config)) + "\n")
        self.uart_writes = {}
        if self.vision is not None and not self.error:
            self.vision.reset(team)

    def set_block(self, block):
        self.robot = replace(self.robot, block=block)

    def step(self, now, obs):
        self.uart_writes = {}
        return self.exchange(encode_step(now, obs), self.parse_step, Action())

    def parse_step(self, fields):
        if len(fields) > 4 and fields[4] == "UART" and self.uart_devices:
            action = self.parse_action(fields[:4])
            self.uart_writes = parse_uart_writes(fields[4:], self.uart_devices)
            return action
        return self.parse_action(fields)

    def close(self):
        try:
            if self.vision is not None:
                self.vision.close()
        finally:
            super().close()

    @staticmethod
    def parse_action(fields):
        if len(fields) not in (4, 5) or fields[0] != "ACTION":
            raise ValueError
        if len(fields) == 5 and fields[4] not in ("0", "1"):
            raise ValueError
        left, right, lift = map(float, fields[1:4])
        if not all(map(math.isfinite, (left, right, lift))) or abs(left) > 1 or abs(right) > 1 or not 0 <= lift <= 1:
            raise ValueError
        # Old binaries may still send a fifth token. Only the crew channel can request a reset.
        return Action(left, right, lift)
