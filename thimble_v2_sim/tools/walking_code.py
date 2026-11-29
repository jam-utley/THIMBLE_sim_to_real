#!/usr/bin/env python3
"""
This is the walking code for the robot THIMBLE.
It takes in inputs from a PS3 Controller,
	reads the results from training to know how to move,
	then commands the servo busses to move.
 
The neck will remain motionless for this code.
 
Useful information:
BusLinker Serial Numbers and bus assignments
 
Leg_Left:                 usb-1a86_USB_Single_Serial_5C4C126738-if00
 
scapula_left         |   11
hip_left             |   12
roll_to pitch_left   |   13
knee_left            |   14
ankle left           |   15
 
Leg_Right:                usb-1a86_USB_Single_Serial_5C4C125142-if00
 
scapula_right        |   21
hip_right            |   22
roll_to pitch_right  |   23
knee_right           |   24
ankle right          |   25
 
Neck:                     usb-1a86_USB_Single_Serial_5C4C127708-if00
 
neck_c7_vertibra     |    1
head_pitch           |    2
head_yaw             |    3
head_roll            |    4
 
-------------------------------------------------------------------------------
Runtime notes (added)
-------------------------------------------------------------------------------
Matches the THIMBLE repo, commit 4ea4d2a (Nov 19 2026):
  task   Thimble-Velocity-Flat-v0 (ThimbleFlatEnvCfg)
  obs    39 = base_ang_vel(3) + projected_gravity(3) + velocity_commands(3)
              + joint_pos_rel(10) + joint_vel_rel(10) + last_action(10)
         (base_lin_vel and height_scan are removed in the flat cfg)
  action 10 leg joints, target = default_pos + 0.5 * action   (JointPositionAction)
  rate   sim.dt 0.005 * decimation 4 = 0.02 s  ->  50 Hz policy
 
Hardware this needs beyond what is listed above:
  * an IMU on the trunk (gyro + gravity direction). The policy has 6 IMU inputs
    and will not balance without them. A BNO055 driver is included.
  * a PS3 (DualShock 3 / Sixaxis) controller paired over Bluetooth (hid-sony).
 
Commands:
  python3 walking_code.py export-npz policy.onnx policy.npz   # on the dev PC
  python3 walking_code.py test-gamepad                        # check sticks/buttons
  python3 walking_code.py calibrate                           # once, robot on a stand
  python3 walking_code.py check                               # servos + IMU health
  python3 walking_code.py walk --policy policy.npz            # run
 
Gamepad in `walk`:  X = start walking   O = stop and stand   SELECT / PS = e-stop (limp)
                    left stick = motion (see stick_to_command)
 
Dependencies (Pi):  numpy, pyserial, evdev, adafruit-circuitpython-bno055 (+ adafruit-blinka)
                    onnxruntime is optional (only to run a .onnx file directly).
"""
from __future__ import annotations
 
import argparse
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
 
import numpy as np
 
# =============================================================================
# 0. CONFIGURATION  (values copied from the THIMBLE repo; edit here, not below)
# =============================================================================
 
# ---- policy / MDP (thimble_v2_sim_velocity_env_cfg.py, thimble_v2_sim_env_cfg.py)
POLICY_DT = 0.005 * 4          # sim.dt * decimation = 0.02 s (50 Hz)
ACTION_SCALE = 0.5             # JointPositionActionCfg(scale=0.5, use_default_offset=True)
ACTION_CLIP = 5.0              # match clip_actions in rsl_rl_ppo_cfg.py; None = no clip.
                               # (Commented out in the repo as of 4ea4d2a. If the policy you
                               # deploy was trained unclipped, the clip only acts as a safety cap.)
OBS_DIM = 39
ACT_DIM = 10
 
# Policy joint order. MUST equal the order Isaac Lab used, which for PhysX is the
# articulation's breadth-first order, NOT the LEG_JOINTS list order in the cfg
# (find_joints() defaults to preserve_order=False). This list is the breadth-first
# order predicted from thimble_v2.usd. VERIFY IT: run thimble_v2_sim/inspect_joints.py
# and copy the line "Joints the policy drives: [...]" here. A wrong order does not
# crash anything: the robot just gets scrambled joint data and falls.
POLICY_JOINT_ORDER = [
    "scapula_left", "scapula_right",
    "hip_left", "hip_right",
    "roll_to_pitch_left", "roll_to_pitch_right",
    "knee_left", "knee_right",
    "ankle_left", "ankle_right",
]
NECK_JOINTS = ["neck_c7_vertebra", "head_pitch", "head_yaw", "head_roll"]
 
# Default pose = thimble_cfg.py init_state.joint_pos (radians). The policy's actions and
# joint_pos_rel observations are relative to this pose.
DEFAULT_JOINT_POS = {
    "scapula_left": 0.0,
    "hip_left": 0.0,
    "roll_to_pitch_left": math.radians(-25),
    "knee_left": math.radians(60),
    "ankle_left": math.radians(-35),
    "scapula_right": 0.0,
    "hip_right": 0.0,
    "roll_to_pitch_right": math.radians(25),
    "knee_right": math.radians(60),
    "ankle_right": math.radians(-35),
    "neck_c7_vertebra": math.radians(35),
    "head_pitch": math.radians(-35),
    "head_yaw": 0.0,
    "head_roll": 0.0,
}
 
# Joint limits in degrees, read from thimble_v2.usd (physics:lower/upperLimit).
JOINT_LIMITS_DEG = {
    "scapula_left": (-30, 30),        "scapula_right": (-30, 30),
    "hip_left": (-25, 25),            "hip_right": (-25, 25),
    "roll_to_pitch_left": (-70, 30),  "roll_to_pitch_right": (-30, 70),
    "knee_left": (-90, 90),           "knee_right": (-90, 90),
    "ankle_left": (-90, 90),          "ankle_right": (-90, 90),
    "neck_c7_vertebra": (-20, 60),    "head_pitch": (-45, 45),
    "head_yaw": (-160, 160),          "head_roll": (-30, 30),
}
 
# ---- servo buses. Ports by USB serial number, so left/right/neck can never swap.
BUS_BAUD = 115_200             # default baud for every servo (your servos answer at 115200)
SERVO_BAUD: dict[str, int] = {}  # exceptions, joint -> baud, e.g. {"knee_left": 1_000_000}.
                                 # The port switches baud for that servo only (see HiwonderBus).
                                 # Same as --servo-baud knee_left=1000000 on the command line.
BUSES = {
    "leg_left": {
        "port": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C4C126738-if00",
        "servos": {"scapula_left": 11, "hip_left": 12, "roll_to_pitch_left": 13,
                   "knee_left": 14, "ankle_left": 15},
    },
    "leg_right": {
        "port": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C4C125142-if00",
        "servos": {"scapula_right": 21, "hip_right": 22, "roll_to_pitch_right": 23,
                   "knee_right": 24, "ankle_right": 25},
    },
    "neck": {
        "port": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C4C127708-if00",
        "servos": {"neck_c7_vertebra": 1, "head_pitch": 2, "head_yaw": 3, "head_roll": 4},
    },
}
LEG_BUSES = ["leg_left", "leg_right"]
 
# HX-35HM: 0..1500 ticks = 0..360 deg (reseller listings). The older 0..1000 = 240 deg
# spec gives the same 4.167 ticks/deg, so the scale holds either way; only the range differs.
TICKS_PER_RAD = 1500.0 / (2.0 * math.pi)
TICK_MIN, TICK_MAX = 0, 1500
TICK_SPAN = TICK_MAX - TICK_MIN    # one full turn; tick 0 and tick 1500 are the same physical angle
TICK_MARGIN = 20                   # keep targets this far (~5 deg) from the 0/1500 wrap point
DEFAULT_TOL_DEG = 5.0              # a leg joint whose default pose is at most this far outside its
                                   # reachable range is held at the nearest reachable angle (warning)
USD_LIMITS_DEG = dict(JOINT_LIMITS_DEG)   # the joints' real ranges; JOINT_LIMITS_DEG may be narrowed
                                          # to what the servo can reach (apply_reachable_limits)
 
 
def reachable_limits_deg(joint: str, c: dict) -> tuple[float, float] | None:
    """Part of the joint's USD range that maps inside ticks [MARGIN, 1500 - MARGIN].
 
    A joint whose calibrated zero sits near the servo's 0/1500 point can't be commanded past
    that point without the servo turning the long way round, so targets must stay on one side.
    """
    a = c["dir"] * (TICK_MIN + TICK_MARGIN - c["zero_tick"]) / TICKS_PER_RAD
    b = c["dir"] * (TICK_MAX - TICK_MARGIN - c["zero_tick"]) / TICKS_PER_RAD
    r0, r1 = sorted((math.degrees(a), math.degrees(b)))
    lo, hi = USD_LIMITS_DEG[joint]
    lo2, hi2 = max(lo, r0), min(hi, r1)
    return (lo2, hi2) if lo2 < hi2 else None
 
 
def apply_reachable_limits(calib: dict, joints) -> list[str]:
    """Narrow JOINT_LIMITS_DEG to the reachable part. Returns problems (default pose unreachable)."""
    problems, rows = [], []
    for j in joints:
        r = reachable_limits_deg(j, calib[j])
        lo, hi = USD_LIMITS_DEG[j]
        if r is None:
            problems.append(f"{j}: no part of its range [{lo}, {hi}] deg fits inside ticks 0-1500 "
                            f"(zero_tick {calib[j]['zero_tick']}) -> re-mount the horn near tick 750")
            continue
        JOINT_LIMITS_DEG[j] = r
        d = math.degrees(DEFAULT_JOINT_POS[j])
        if not (r[0] <= d <= r[1]):
            near = min(max(d, r[0]), r[1])
            if j in NECK_JOINTS:
                print(f"[range] note: {j} held at {near:+.0f} deg instead of {d:+.0f} deg "
                      "(the policy never moves the neck)")
            elif abs(near - d) <= DEFAULT_TOL_DEG:
                print(f"[range] WARNING: {j} default {d:+.0f} deg is past the servo's 0/1500 point; "
                      f"held at {near:+.0f} deg instead ({abs(near - d):.0f} deg off; re-horn later)")
            else:
                problems.append(f"{j}: default pose {d:+.0f} deg is beyond the servo's 0/1500 point "
                                f"(reachable {r[0]:+.0f}..{r[1]:+.0f} deg) -> re-mount the horn near tick 750")
        if r != (lo, hi):
            rows.append(f"  {j:20s} usable {r[0]:+6.0f} .. {r[1]:+5.0f} deg  (full range {lo:+4.0f} .. {hi:+4.0f})")
    if rows:
        print("[range] joints whose zero sits close to the servo's 0/1500 point; targets are limited to:")
        print("\n".join(rows))
    return problems
CALIBRATION_FILE = "thimble_calibration.json"   # written by `calibrate`
 
# ---- servo timing
WALK_MOVE_MS = 20              # servo's own interpolation time per policy step (= POLICY_DT)
STAND_MOVE_MS = 600            # walking -> standing
STARTUP_MOVE_MS = 2500         # power-up -> default pose (slow on purpose)
READ_DEADLINE_S = 0.006        # per position read; a miss reuses the last value
 
# ---- operator commands (thimble_v2_sim_env_cfg.py: commands.base_velocity.ranges)
VX_MAX = 0.3                   # trained lin_vel_x = (0.0, 0.3)
VX_REVERSE_MAX = 0.3           # only used with --allow-reverse (NOT trained, see below)
WZ_MAX = 0.5                   # trained ang_vel_z = (-0.5, 0.5)
STICK_DEADZONE = 0.12
CMD_ACCEL = (0.6, 0.0, 2.0)    # max change per second of (vx m/s, vy m/s, wz rad/s)
 
# ---- safety
MAX_TILT_DEG = 45.0            # trunk tilt that counts as a fall
MIN_VIN_MV = 9600              # 3S pack: stop well above cell damage
MAX_TEMP_C = 70
MAX_CONSECUTIVE_READ_FAILS = 5
HEALTH_EVERY_N_STEPS = 25      # one voltage + temperature read per leg bus, round-robin
JOINT_VEL_ALPHA = 0.6          # low-pass weight of the newest finite-difference sample
 
# ---- IMU (BNO055). PLACEHOLDERS until the IMU is mounted:
# R_BASE_FROM_IMU rotates IMU-frame vectors into the sim's `root` body frame.
R_BASE_FROM_IMU = np.eye(3)
GRAVITY_SIGN = +1.0            # +1 if the sensor reads +9.8 on the axis pointing UP when level
IMU_UPRIGHT_TOL = 0.15         # startup check: |projected_gravity - (0,0,-1)| must be below this
 
# ---- gamepad (hid-sony). Verify the codes with `test-gamepad`; older kernels map differently.
GAMEPAD_NAME_HINT = "PLAYSTATION(R)3"
BUTTONS = {                    # evdev key code name -> action
    "BTN_SOUTH": "walk",       # X (cross)
    "BTN_EAST": "stand",       # O (circle)
    "BTN_SELECT": "estop",
    "BTN_MODE": "estop",       # PS button
}
 
 
# =============================================================================
# 1. HARDWARE DRIVERS
# =============================================================================
 
# ---- 1a. Hiwonder bus servo protocol (same framing as servo_move_tests/HiWonder_bus_2.py)
MOVE_TIME_WRITE = 1
TEMP_READ = 26
VIN_READ = 27
POS_READ = 28
LOAD_OR_UNLOAD_WRITE = 31
 
 
def _checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF
 
 
def build_packet(sid: int, cmd: int, params: bytes = b"") -> bytes:
    body = bytes([sid, len(params) + 3, cmd]) + params
    return b"\x55\x55" + body + bytes([_checksum(body)])
 
 
class HiwonderBus:
    """One BusLinker. Not thread-safe: each bus is used by one worker at a time."""
 
    def __init__(self, port: str, baud: int, servo_bauds: dict[int, int] | None = None):
        import serial  # pyserial
        self.port = port
        self.baud = baud
        self.servo_bauds = servo_bauds or {}   # servo ID -> baud, for servos not at `baud`
        self.ser = serial.Serial(port, baud, timeout=0)
 
    def close(self):
        self.ser.close()
 
    def _use(self, sid: int):
        """Switch the port to the baud this servo listens at (no-op when all servos match).
 
        A 1 Mbps servo can't decode 115200 traffic as valid frames (its bit edges are 8.7x too
        slow), and a 1 Mbps packet lasts ~0.1 ms, about one 115200 byte time, so the 115200
        servos can't assemble a valid frame from it either. The switch waits for the previous
        bytes to leave the adapter first, so the change never cuts a packet.
        """
        b = self.servo_bauds.get(sid, self.baud)
        if b != self.ser.baudrate:
            self.ser.flush()
            time.sleep(0.0015)                 # bytes still in the USB adapter's FIFO
            self.ser.baudrate = b
 
    def _send(self, sid: int, cmd: int, params: bytes = b""):
        self._use(sid)
        self.ser.write(build_packet(sid, cmd, params))
 
    def _query(self, sid: int, cmd: int, deadline_s: float) -> bytes | None:
        self.ser.reset_input_buffer()          # drop stale replies / echoes
        self._send(sid, cmd)
        self.ser.flush()
        end = time.perf_counter() + deadline_s
        buf = bytearray()
        while time.perf_counter() < end:
            n = self.ser.in_waiting
            if n:
                buf += self.ser.read(n)
            else:
                time.sleep(0.0002)
                continue
            while len(buf) >= 6:
                if buf[0] != 0x55 or buf[1] != 0x55:
                    del buf[0]
                    continue
                frame_len = buf[3] + 3
                if len(buf) < frame_len:
                    break
                frame = bytes(buf[:frame_len])
                del buf[:frame_len]
                body = frame[2:-1]
                if _checksum(body) != frame[-1]:
                    continue
                # reply must come from the servo we asked, for the command we sent;
                # LEN == 3 frames are our own request echoed back by the half-duplex line
                if body[0] == sid and body[2] == cmd and body[1] > 3:
                    return body[3:]
        return None
 
    def move(self, sid: int, ticks: int, ms: int):
        ticks = int(min(max(ticks, TICK_MIN), TICK_MAX))
        self._send(sid, MOVE_TIME_WRITE,
                   bytes([ticks & 0xFF, ticks >> 8, ms & 0xFF, (ms >> 8) & 0xFF]))
 
    def torque(self, sid: int, on: bool):
        self._send(sid, LOAD_OR_UNLOAD_WRITE, bytes([1 if on else 0]))
 
    def read_pos(self, sid: int, deadline_s: float = READ_DEADLINE_S) -> int | None:
        r = self._query(sid, POS_READ, deadline_s)
        return None if r is None else int.from_bytes(r[:2], "little", signed=True)
 
    def read_vin_mv(self, sid: int, deadline_s: float = 0.02) -> int | None:
        r = self._query(sid, VIN_READ, deadline_s)
        return None if r is None else int.from_bytes(r[:2], "little")
 
    def read_temp_c(self, sid: int, deadline_s: float = 0.02) -> int | None:
        r = self._query(sid, TEMP_READ, deadline_s)
        return None if r is None else r[0]
 
 
class FakeBus:
    """Stand-in for a BusLinker (--fake-servos): servos reach targets instantly."""
 
    def __init__(self, port: str, baud: int, start_ticks: dict[int, int]):
        self.port = f"FAKE:{port.rsplit('_', 1)[-1]}"
        self.pos = dict(start_ticks)
        self.rng = np.random.default_rng(0)
 
    def close(self):
        pass
 
    def move(self, sid, ticks, ms):
        self.pos[sid] = int(min(max(ticks, TICK_MIN), TICK_MAX))
 
    def torque(self, sid, on):
        pass
 
    def read_pos(self, sid, deadline_s=READ_DEADLINE_S):
        time.sleep(0.0012)                      # rough USB round trip
        return self.pos[sid] + int(self.rng.integers(-1, 2))
 
    def read_vin_mv(self, sid, deadline_s=0.02):
        return 11400
 
    def read_temp_c(self, sid, deadline_s=0.02):
        return 38
 
 
# ---- 1b. Joint <-> tick conversion for one bus
class ServoGroup:
    """The servos on one bus, in joint units (radians, sim sign convention)."""
 
    def __init__(self, name: str, bus, servos: dict[str, int], calib: dict):
        self.name, self.bus, self.servos = name, bus, servos
        self.calib = calib
        self.last_q = {j: DEFAULT_JOINT_POS[j] for j in servos}
        self.fails = {j: 0 for j in servos}
        self.wrapped: set[str] = set()     # joints whose last reading was across the 0/1500 point
        self._health_i = 0
 
    def to_ticks(self, joint: str, q: float) -> int:
        c = self.calib[joint]
        return round(c["zero_tick"] + c["dir"] * q * TICKS_PER_RAD)
 
    def to_rad(self, joint: str, ticks: int) -> float:
        """Ticks -> joint angle, unwrapped by whole turns into the joint's real range.
 
        Readings a full turn off (e.g. -364 deg for a joint at -4 deg) happen when the joint sits
        just past the servo's 0/1500 point. Such joints are noted in self.wrapped, because the
        servo itself would also take the long way round if commanded from there.
        """
        c = self.calib[joint]
        lo, hi = (math.radians(a) for a in USD_LIMITS_DEG[joint])
        best = None
        for k in (0, -1, 1):                       # k = 0 first: ties keep the raw reading
            q = c["dir"] * (ticks + k * TICK_SPAN - c["zero_tick"]) / TICKS_PER_RAD
            dist = max(lo - q, 0.0, q - hi)
            if best is None or dist < best[0] - 1e-9:
                best = (dist, q, k)
        if best[2]:
            self.wrapped.add(joint)
        else:
            self.wrapped.discard(joint)
        return best[1]
 
    def read_q(self) -> dict[str, float]:
        for j, sid in self.servos.items():
            t = self.bus.read_pos(sid)
            if t is None:
                self.fails[j] += 1              # keep last value, count the miss
            else:
                self.fails[j] = 0
                self.last_q[j] = self.to_rad(j, t)
        return dict(self.last_q)
 
    def write_q(self, q: dict[str, float], ms: int):
        """Every command (walking, standing, start-up) is held inside the reachable range."""
        for j, sid in self.servos.items():
            if j in q:
                lo, hi = (math.radians(a) for a in JOINT_LIMITS_DEG[j])
                self.bus.move(sid, self.to_ticks(j, min(max(q[j], lo), hi)), ms)
 
    def torque(self, on: bool):
        for sid in self.servos.values():
            self.bus.torque(sid, on)
 
    def health_sample(self) -> tuple[str, int | None, int | None]:
        """Voltage + temperature of one servo, rotating through the bus."""
        joints = list(self.servos)
        j = joints[self._health_i % len(joints)]
        self._health_i += 1
        sid = self.servos[j]
        return j, self.bus.read_vin_mv(sid), self.bus.read_temp_c(sid)
 
    def worst_fail(self) -> tuple[str, int]:
        j = max(self.fails, key=self.fails.get)
        return j, self.fails[j]
 
 
# ---- 1c. IMU
class BNO055IMU:
    """Gyro (rad/s) and gravity direction from a BNO055 in NDOF fusion mode.
 
    Returns what Isaac Lab calls base_ang_vel (body frame, rad/s) and
    projected_gravity (unit gravity vector in the body frame; (0, 0, -1) upright).
    """
 
    def __init__(self, interface: str = "i2c", uart_port: str = "/dev/serial0"):
        import adafruit_bno055
        if interface == "uart":
            import serial
            self.sensor = adafruit_bno055.BNO055_UART(serial.Serial(uart_port, 115200, timeout=0.05))
        else:
            import board
            self.sensor = adafruit_bno055.BNO055_I2C(board.I2C())
        self.last = (np.zeros(3), np.array([0.0, 0.0, -1.0]))
        self.fails = 0
 
    def read(self) -> tuple[np.ndarray, np.ndarray]:
        try:
            gyro = self.sensor.gyro          # rad/s in current adafruit_bno055 releases
            grav = self.sensor.gravity       # m/s^2, gravity only (fusion output)
            if gyro is None or grav is None or None in gyro or None in grav:
                raise ValueError("empty IMU reading")
            g = np.asarray(grav, dtype=float)
            n = np.linalg.norm(g)
            if n < 1.0:
                raise ValueError("gravity vector not ready")
            ang_vel = R_BASE_FROM_IMU @ np.asarray(gyro, dtype=float)
            proj_g = R_BASE_FROM_IMU @ (-GRAVITY_SIGN * g / n)
            self.last = (ang_vel, proj_g)
            self.fails = 0
        except (OSError, ValueError, RuntimeError):
            self.fails += 1                  # BNO055 on a Pi I2C bus drops reads now and then
        return self.last
 
 
class FakeIMU:
    """Upright and still (--fake-imu). For bench tests with the robot on a stand only."""
 
    fails = 0
 
    def read(self):
        time.sleep(0.001)
        return np.zeros(3), np.array([0.0, 0.0, -1.0])
 
 
# ---- 1d. PS3 controller
class PS3Gamepad:
    """Reads the DualShock 3 in a background thread through evdev.
 
    hid-sony creates a separate 'Motion Sensors' device; that one is skipped.
    Axis ranges come from the device (0..255 on hid-sony), not hard-coded.
    """
 
    def __init__(self, name_hint: str = GAMEPAD_NAME_HINT):
        import evdev
        self.evdev = evdev
        self.name_hint = name_hint.lower()
        self.dev = None
        self.connected = False
        self.lx = self.ly = 0.0
        self._presses: list[str] = []
        self._raw_presses: list[str] = []
        self._lock = threading.Lock()
        self._codes = {}
        for code_name, action in BUTTONS.items():
            self._codes[getattr(evdev.ecodes, code_name)] = action
        threading.Thread(target=self._run, daemon=True).start()
 
    def _find(self):
        ec = self.evdev.ecodes
        for path in self.evdev.list_devices():
            d = self.evdev.InputDevice(path)
            name = d.name.lower()
            if self.name_hint in name and "motion" not in name:
                abs_codes = [c for c, _ in d.capabilities().get(ec.EV_ABS, [])]
                if ec.ABS_X in abs_codes and ec.ABS_Y in abs_codes:
                    return d
            d.close()
        return None
 
    @staticmethod
    def _norm(value, info) -> float:
        mid = 0.5 * (info.min + info.max)
        half = 0.5 * (info.max - info.min)
        return float(np.clip((value - mid) / half, -1.0, 1.0))
 
    def _run(self):
        ec = self.evdev.ecodes
        while True:
            if self.dev is None:
                self.dev = self._find()
                if self.dev is None:
                    time.sleep(1.0)
                    continue
                self.ax = {ec.ABS_X: self.dev.absinfo(ec.ABS_X), ec.ABS_Y: self.dev.absinfo(ec.ABS_Y)}
                self.connected = True
                print(f"[gamepad] connected: {self.dev.name} ({self.dev.path})", flush=True)
            try:
                for ev in self.dev.read_loop():
                    if ev.type == ec.EV_ABS and ev.code in self.ax:
                        v = self._norm(ev.value, self.ax[ev.code])
                        if ev.code == ec.ABS_X:
                            self.lx = v
                        else:
                            self.ly = v
                    elif ev.type == ec.EV_KEY and ev.value == 1:
                        with self._lock:
                            self._raw_presses.append(f"{ec.BTN.get(ev.code, ev.code)}({ev.code})")
                            if ev.code in self._codes:
                                self._presses.append(self._codes[ev.code])
            except OSError:                    # controller switched off / out of range
                self.connected = False
                self.lx = self.ly = 0.0
                print("[gamepad] DISCONNECTED", flush=True)
                try:
                    self.dev.close()
                except Exception:
                    pass
                self.dev = None
 
    def stick(self) -> tuple[float, float]:
        """Left stick: x right-positive, y UP-positive, both in [-1, 1]."""
        return self.lx, -self.ly             # evdev ABS_Y grows downward
 
    def consume_presses(self) -> set[str]:
        with self._lock:
            p, self._presses = set(self._presses), []
        return p
 
    def consume_raw_presses(self) -> list[str]:
        with self._lock:
            p, self._raw_presses = self._raw_presses, []
        return p
 
 
class ScriptedGamepad:
    """Fake controller for --fake-gamepad: a fixed drive script, for dry runs."""
 
    SCRIPT = [  # (start s, action or None, stick x, stick y)
        (0.5, "walk", 0.0, 0.0),
        (1.0, None, 0.0, 1.0),     # forward
        (3.0, None, -1.0, 0.0),    # stick left: turn left in place
        (4.0, None, 0.7, 0.7),     # forward + right: arc to the right
        (5.0, None, 0.0, -1.0),    # backward (clamped to 0 unless --allow-reverse)
        (6.0, None, 0.0, 0.0),
        (6.5, "stand", 0.0, 0.0),
    ]
 
    def __init__(self):
        self.t0 = time.perf_counter()
        self.connected = True
        self.done = set()
 
    def _now(self):
        return time.perf_counter() - self.t0
 
    def stick(self):
        x = y = 0.0
        for t, _, sx, sy in self.SCRIPT:
            if self._now() >= t:
                x, y = sx, sy
        return x, y
 
    def consume_presses(self):
        out = set()
        for i, (t, act, _, _) in enumerate(self.SCRIPT):
            if act and i not in self.done and self._now() >= t:
                self.done.add(i)
                out.add(act)
        return out
 
 
# =============================================================================
# Read PS3 controller inputs.
	#Left Joystick = Motion input
		# Fully forward = straight line walking.
		# Fully Left or right = turning in place.
		# Fully backward = straight reverse.
		# A combination of forward/backward with left/right causes it to turn generally in that direciton of motion.
# =============================================================================
 
def _deadzone(x: float, y: float, dz: float) -> tuple[float, float]:
    """Radial deadzone, rescaled so output still reaches 1 at full deflection."""
    r = math.hypot(x, y)
    if r < dz:
        return 0.0, 0.0
    k = min(1.0, (r - dz) / (1.0 - dz)) / r
    return x * k, y * k
 
 
def stick_to_command(x: float, y: float, allow_reverse: bool) -> np.ndarray:
    """Left stick -> velocity command (vx, vy, wz) in the robot's base frame.
 
    forward  (y=+1)        -> vx = +VX_MAX, straight
    left/right (x=-1/+1)   -> vx = 0, wz = +/-WZ_MAX, turn in place
                              (+wz = counter-clockwise from above = turn left, Isaac Lab z-up)
    diagonal               -> vx and wz together = an arc toward that side
    backward (y=-1)        -> vx < 0 only with allow_reverse; the flat policy was trained on
                              lin_vel_x in [0, 0.3], so negative vx is outside its training data.
                              Reversing flips the turn sign (like backing a car) so that
                              back-left travels toward the back-left; the flip is blended
                              in over the first half of the backward stick travel so it is smooth.
    """
    x, y = _deadzone(x, y, STICK_DEADZONE)
    turn = -x                                  # stick left -> +wz
    if y >= 0.0:
        vx = y * VX_MAX
        steer_sign = 1.0
    else:
        vx = y * VX_REVERSE_MAX if allow_reverse else 0.0
        steer_sign = 1.0 - 2.0 * min(1.0, -y / 0.5) if allow_reverse else 1.0
    wz = turn * WZ_MAX * steer_sign
    return np.array([vx, 0.0, wz])             # vy is always 0: trained lin_vel_y = (0, 0)
 
 
class RateLimiter:
    """Limits how fast the command can change (sim command steps happen only every 10 s)."""
 
    def __init__(self, max_rate=CMD_ACCEL):
        self.max_rate = np.asarray(max_rate, dtype=float)
        self.value = np.zeros(3)
 
    def reset(self):
        self.value[:] = 0.0
 
    def step(self, target: np.ndarray, dt: float) -> np.ndarray:
        d = np.clip(target - self.value, -self.max_rate * dt, self.max_rate * dt)
        self.value = self.value + d
        return self.value.copy()
 
 
# =============================================================================
# Translate PS3 inputs via exported simulator training weights.
# =============================================================================
 
class MLPPolicy:
    """RSL-RL actor: Linear -> ELU -> ... -> Linear, run in numpy (works on a 32-bit Pi)."""
 
    def __init__(self, weights: list[np.ndarray], biases: list[np.ndarray],
                 obs_mean: np.ndarray | None = None, obs_std: np.ndarray | None = None):
        self.W = [w.astype(np.float32) for w in weights]
        self.b = [b.astype(np.float32) for b in biases]
        self.obs_mean, self.obs_std = obs_mean, obs_std
        self.obs_dim = self.W[0].shape[1]
        self.act_dim = self.W[-1].shape[0]
 
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = obs.astype(np.float32)
        if self.obs_mean is not None:
            x = (x - self.obs_mean) / self.obs_std
        last = len(self.W) - 1
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            x = w @ x + b
            if i < last:
                x = np.where(x > 0, x, np.expm1(x))   # ELU, alpha = 1
        return x
 
 
class OnnxPolicy:
    def __init__(self, path: str):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        self.obs_dim = inp.shape[-1]
        self.act_dim = self.sess.get_outputs()[0].shape[-1]
 
    def __call__(self, obs):
        return self.sess.run(None, {self.in_name: obs.astype(np.float32)[None]})[0][0]
 
 
def load_policy(path: str):
    if path.endswith(".npz"):
        d = np.load(path)
        n = sum(1 for k in d.files if k.startswith("W"))
        pol = MLPPolicy([d[f"W{i}"] for i in range(n)], [d[f"b{i}"] for i in range(n)],
                        d["obs_mean"] if "obs_mean" in d.files else None,
                        d["obs_std"] if "obs_std" in d.files else None)
    elif path.endswith(".onnx"):
        pol = OnnxPolicy(path)
    else:
        sys.exit(f"policy must be .npz or .onnx (got {path}); run export-npz first")
    if (pol.obs_dim, pol.act_dim) != (OBS_DIM, ACT_DIM):
        sys.exit(f"policy is {pol.obs_dim}->{pol.act_dim}, this script builds {OBS_DIM}->{ACT_DIM}. "
                 "The training observations changed; update build_observation().")
    return pol
 
 
def export_npz(src: str, dst: str):
    """Pull actor weights out of exported/policy.onnx or an RSL-RL model_XXXX.pt (dev PC)."""
    W, B, extra = [], [], {}
    if src.endswith(".onnx"):
        import onnx
        from onnx import numpy_helper
        m = onnx.load(src)
        init = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
        for node in m.graph.node:
            if node.op_type == "Gemm":
                attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
                if attrs.get("alpha", 1.0) != 1.0 or attrs.get("beta", 1.0) != 1.0 or attrs.get("transA", 0):
                    sys.exit("unexpected Gemm attributes; export from the .pt instead")
                w = init[node.input[1]]
                W.append(w if attrs.get("transB", 0) else w.T)    # store as (out, in)
                B.append(init[node.input[2]])
            elif node.op_type not in ("Elu", "Identity"):
                sys.exit(f"ONNX graph has a {node.op_type} node (obs normalizer?); export from the .pt")
    elif src.endswith(".pt"):
        import re
        import torch
        ckpt = torch.load(src, map_location="cpu", weights_only=False)   # your own file
        sd = ckpt.get("model_state_dict", ckpt)
        idx = sorted(int(m.group(1)) for k in sd if (m := re.match(r"^actor\.(\d+)\.weight$", k)))
        for i in idx:
            W.append(sd[f"actor.{i}.weight"].numpy())
            B.append(sd[f"actor.{i}.bias"].numpy())
        if "actor_obs_normalizer._mean" in sd:                       # rsl_rl EmpiricalNormalization
            extra["obs_mean"] = sd["actor_obs_normalizer._mean"].numpy().reshape(-1)
            extra["obs_std"] = sd["actor_obs_normalizer._std"].numpy().reshape(-1) + 1e-2
    else:
        sys.exit("source must be .onnx or .pt")
    if not W:
        sys.exit("no actor layers found")
    np.savez(dst, **{f"W{i}": w for i, w in enumerate(W)}, **{f"b{i}": b for i, b in enumerate(B)}, **extra)
    print(f"wrote {dst}: " + " -> ".join(str(w.shape[1]) for w in W) + f" -> {W[-1].shape[0]}"
          + (" (+ obs normalizer)" if extra else ""))
 
 
def build_observation(ang_vel, proj_g, cmd, q, qd, last_action) -> np.ndarray:
    """Same terms, same order as ObservationsCfg.PolicyCfg in the flat task."""
    q_rel = np.array([q[j] - DEFAULT_JOINT_POS[j] for j in POLICY_JOINT_ORDER])   # joint_pos_rel
    qd_rel = np.array([qd[j] for j in POLICY_JOINT_ORDER])                        # joint_vel_rel
    return np.concatenate([ang_vel, proj_g, cmd, q_rel, qd_rel, last_action]).astype(np.float32)
 
 
def action_to_targets(action: np.ndarray) -> dict[str, float]:
    """JointPositionAction: target = default + scale * action, then held inside joint limits."""
    out = {}
    for j, a in zip(POLICY_JOINT_ORDER, action):
        lo, hi = JOINT_LIMITS_DEG[j]
        out[j] = float(np.clip(DEFAULT_JOINT_POS[j] + ACTION_SCALE * a, math.radians(lo), math.radians(hi)))
    return out
 
 
# =============================================================================
# Send movement commands to leg_left and leg_right servo busses.
	#Commands address servo by serial number
# =============================================================================
 
def load_calibration(path: str, required: bool) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            calib = json.load(f)
        missing = [j for b in BUSES.values() for j in b["servos"] if j not in calib]
        if missing and required:
            sys.exit(f"{path} has no entry for {missing}; run `calibrate --joints ...`")
        for j in missing:
            calib[j] = {"zero_tick": 750, "dir": 1}
        return calib
    if required:
        sys.exit(f"{path} not found. Run `python3 walking_code.py calibrate` first: without it the "
                 "script does not know which servo tick equals sim angle 0, or which way is +.")
    return {j: {"zero_tick": 750, "dir": 1} for b in BUSES.values() for j in b["servos"]}
 
 
def servo_bauds(args) -> dict[str, int]:
    """SERVO_BAUD from the config plus --servo-baud JOINT=BAUD from the command line."""
    out = dict(SERVO_BAUD)
    for item in getattr(args, "servo_baud", None) or []:
        try:
            j, b = item.split("=")
            out[j.strip()] = int(b)
        except ValueError:
            sys.exit(f"--servo-baud expects JOINT=BAUD, got {item!r}")
    known = {j for b in BUSES.values() for j in b["servos"]}
    bad = [j for j in out if j not in known]
    if bad:
        sys.exit(f"--servo-baud: unknown joint(s) {bad}; names are {sorted(known)}")
    return out
 
 
def open_groups(args, calib: dict, names=("leg_left", "leg_right", "neck")) -> dict[str, ServoGroup]:
    groups = {}
    for name in names:
        cfg = BUSES[name]
        if args.fake_servos:
            start = {sid: calib[j]["zero_tick"] for j, sid in cfg["servos"].items()}
            bus = FakeBus(cfg["port"], args.baud, start)
        else:
            if not os.path.exists(cfg["port"]):
                sys.exit(f"{name}: {cfg['port']} not found (BusLinker unplugged or not in USB mode?)")
            sb = servo_bauds(args)
            bus = HiwonderBus(cfg["port"], args.baud,
                              {sid: sb[j] for j, sid in cfg["servos"].items() if j in sb})
        groups[name] = ServoGroup(name, bus, cfg["servos"], calib)
    return groups
 
 
def preflight(groups: dict[str, ServoGroup], imu) -> None:
    """Every servo answers, supply and temperature are sane, trunk is upright."""
    problems = []
    for g in groups.values():
        problems += apply_reachable_limits(g.calib, list(g.servos))
    for g in groups.values():
        for j, sid in g.servos.items():
            t = g.bus.read_pos(sid, deadline_s=0.05)
            if t is None:
                problems.append(f"{g.name}: {j} (ID {sid}) did not answer")
                continue
            q = g.to_rad(j, t)
            if j in g.wrapped:
                problems.append(f"{j}: raw tick {t} is on the far side of the servo's 0/1500 point "
                                f"(joint at {math.degrees(q):+.0f} deg). Moving it now could make the servo "
                                "turn the long way. With torque off, nudge it by hand toward its default "
                                "pose until preflight passes.")
            vin = g.bus.read_vin_mv(sid)
            temp = g.bus.read_temp_c(sid)
            lo, hi = USD_LIMITS_DEG[j]
            print(f"  {g.name:9s} {j:20s} ID {sid:2d}  {math.degrees(q):+7.1f} deg  "
                  f"{(vin or 0) / 1000:5.2f} V  {temp} C")
            if vin is not None and vin < MIN_VIN_MV:
                problems.append(f"{j}: supply {vin} mV < {MIN_VIN_MV} mV")
            if temp is not None and temp > MAX_TEMP_C:
                problems.append(f"{j}: {temp} C > {MAX_TEMP_C} C")
            if not (lo - 15 <= math.degrees(q) <= hi + 15):
                problems.append(f"{j}: reads {math.degrees(q):+.0f} deg, far outside [{lo}, {hi}] "
                                "-> calibration wrong or horn slipped")
    ang_vel, g_vec = imu.read()
    print(f"  IMU  ang_vel {np.round(ang_vel, 3)}  projected_gravity {np.round(g_vec, 3)}")
    if np.linalg.norm(g_vec - np.array([0.0, 0.0, -1.0])) > IMU_UPRIGHT_TOL:
        problems.append(f"projected_gravity {np.round(g_vec, 2)} is not (0, 0, -1): robot not upright, "
                        "or R_BASE_FROM_IMU / GRAVITY_SIGN wrong")
    if problems:
        sys.exit("PREFLIGHT FAILED:\n  " + "\n  ".join(problems))
    print("  preflight OK")
 
 
def run_walk(args):
    calib = load_calibration(args.calib, required=not args.fake_servos)
    policy = load_policy(args.policy)
    groups = open_groups(args, calib)
    legs = [groups[n] for n in LEG_BUSES]
    imu = FakeIMU() if args.fake_imu else BNO055IMU(args.imu, args.imu_uart)
    pad = ScriptedGamepad() if args.fake_gamepad else PS3Gamepad()
    pool = ThreadPoolExecutor(max_workers=3)
    if args.fake_imu:
        print("WARNING: --fake-imu. The policy is blind to tilt; robot must be on a stand.")
 
    print("[preflight]")
    preflight(groups, imu)
 
    # ---- power up: every joint (legs AND neck) to the sim default pose, slowly.
    # The neck is held at its default pose for the whole run (in sim it was held there by its
    # actuators, so its mass sat in that place); "motionless" means stiff, not limp.
    for g in groups.values():
        g.torque(True)
        g.write_q(DEFAULT_JOINT_POS, STARTUP_MOVE_MS)
    print(f"[startup] moving to default pose over {STARTUP_MOVE_MS} ms ...")
    time.sleep(STARTUP_MOVE_MS / 1000 + 0.3)
 
    state = "STAND"
    limiter = RateLimiter()
    last_action = np.zeros(ACT_DIM, dtype=np.float32)
    q_prev = None
    qd = {j: 0.0 for j in POLICY_JOINT_ORDER}
    step = 0
    overruns = 0
    reverse_warned = False
    log = {k: [] for k in ("t", "state", "obs", "action", "cmd", "q", "target", "loop_ms")}
    fault = None
    print("[ready] X = walk, O = stand, SELECT/PS = e-stop, Ctrl-C = quit")
 
    t_next = time.perf_counter()
    t_start = t_next
    try:
        while args.max_steps is None or step < args.max_steps:
            t0 = time.perf_counter()
            presses = pad.consume_presses()
            if "estop" in presses:
                fault = "e-stop button"
                break
 
            # ---- sense: both leg buses and the IMU in parallel
            futs = [pool.submit(g.read_q) for g in legs]
            f_imu = pool.submit(imu.read)
            q = {}
            for f in futs:
                q.update(f.result())
            ang_vel, proj_g = f_imu.result()
            if step % HEALTH_EVERY_N_STEPS == 0:
                for j, vin, temp in pool.map(lambda g: g.health_sample(), legs):
                    if vin is not None and vin < MIN_VIN_MV:
                        fault = f"supply low: {vin} mV at {j}"
                    if temp is not None and temp > MAX_TEMP_C:
                        fault = f"{j} at {temp} C"
 
            dt = POLICY_DT if q_prev is None else max(1e-3, t0 - t_prev)
            if q_prev is not None:
                for j in POLICY_JOINT_ORDER:
                    qd[j] = (1 - JOINT_VEL_ALPHA) * qd[j] + JOINT_VEL_ALPHA * (q[j] - q_prev[j]) / dt
            q_prev, t_prev = q, t0
 
            # ---- safety
            tilt = math.degrees(math.acos(float(np.clip(-proj_g[2], -1.0, 1.0))))
            if tilt > MAX_TILT_DEG:
                fault = f"tilt {tilt:.0f} deg > {MAX_TILT_DEG} (fell?)"
            for g in legs:
                j, n = g.worst_fail()
                if n >= MAX_CONSECUTIVE_READ_FAILS:
                    fault = f"{g.name}: {j} missed {n} reads in a row"
            if imu.fails >= MAX_CONSECUTIVE_READ_FAILS:
                fault = f"IMU missed {imu.fails} reads in a row"
            for g in legs:
                if g.wrapped:
                    fault = f"{sorted(g.wrapped)} moved past the servo's 0/1500 point"
            if fault:
                break
 
            # ---- state machine
            cmd = np.zeros(3)
            target = None
            action = np.zeros(ACT_DIM, dtype=np.float32)
            obs = np.zeros(OBS_DIM, dtype=np.float32)
            if state == "STAND":
                if "walk" in presses and pad.connected:
                    state = "WALK"                  # start like a sim reset:
                    last_action[:] = 0.0            # last_action = 0, command ramps from 0
                    limiter.reset()
                    print("[walk]")
            if state == "WALK":
                if "stand" in presses or not pad.connected:
                    state = "STAND"
                    for g in legs:
                        g.write_q(DEFAULT_JOINT_POS, STAND_MOVE_MS)
                    print("[stand]" + ("" if pad.connected else " (controller lost)"))
                else:
                    sx, sy = pad.stick()
                    if sy < -STICK_DEADZONE and not args.allow_reverse and not reverse_warned:
                        print("[note] reverse ignored: policy trained on vx in [0, 0.3]. "
                              "Retrain with negative lin_vel_x, then use --allow-reverse.")
                        reverse_warned = True
                    cmd = limiter.step(stick_to_command(sx, sy, args.allow_reverse), POLICY_DT)
                    obs = build_observation(ang_vel, proj_g, cmd, q, qd, last_action)
                    action = np.asarray(policy(obs), dtype=np.float32)
                    if args.action_clip is not None:
                        action = np.clip(action, -args.action_clip, args.action_clip)
                    last_action = action            # obs term `actions` = mdp.last_action
                    target = action_to_targets(action)
                    for f in [pool.submit(g.write_q, target, WALK_MOVE_MS) for g in legs]:
                        f.result()
 
            # ---- bookkeeping
            loop_ms = (time.perf_counter() - t0) * 1000
            if args.log:
                log["t"].append(t0 - t_start)
                log["state"].append(state == "WALK")
                log["obs"].append(obs)
                log["action"].append(action)
                log["cmd"].append(cmd)
                log["q"].append([q[j] for j in POLICY_JOINT_ORDER])
                log["target"].append([target[j] if target else np.nan for j in POLICY_JOINT_ORDER])
                log["loop_ms"].append(loop_ms)
            if step % 25 == 0:
                print(f"  {state:5s} cmd vx {cmd[0]:+.2f} wz {cmd[2]:+.2f}  tilt {tilt:4.1f} deg  "
                      f"loop {loop_ms:5.1f} ms  overruns {overruns}", flush=True)
            step += 1
            t_next += POLICY_DT
            sleep = t_next - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                overruns += 1
                t_next = time.perf_counter()         # don't try to catch up with a burst
    except KeyboardInterrupt:
        print("\n[quit]")
    finally:
        if fault:
            print(f"[FAULT] {fault} -> legs limp")
            for g in groups.values():
                g.torque(False)
        elif args.limp_on_exit:
            for g in groups.values():
                g.torque(False)
        else:
            for g in legs:
                g.write_q(DEFAULT_JOINT_POS, STAND_MOVE_MS)
            print("[exit] holding default pose, torque ON. Cut servo power or run with --limp-on-exit.")
        time.sleep(0.05)
        for g in groups.values():
            g.bus.close()
        pool.shutdown(wait=False)
        if args.log and log["t"]:
            np.savez(args.log, joint_order=np.array(POLICY_JOINT_ORDER),
                     **{k: np.asarray(v) for k, v in log.items()})
            print(f"[log] {len(log['t'])} steps -> {args.log}")
        if log["loop_ms"]:
            lm = np.asarray(log["loop_ms"])
            print(f"[timing] loop work median {np.median(lm):.1f} ms, max {lm.max():.1f} ms, "
                  f"budget {POLICY_DT * 1000:.0f} ms, overruns {overruns}")
    if fault:
        sys.exit(1)
 
 
# =============================================================================
# 2. SETUP TOOLS: calibrate, check, test-gamepad
# =============================================================================
 
def run_calibrate(args):
    """Per joint: find the servo tick at sim angle 0, then the sign of sim-positive motion.
 
    Robot on a stand, legs hanging free. Sim angle 0 is the pose of the joint in
    thimble_v2.usd with all joints at 0 (the CAD assembly pose), NOT the standing pose.
    """
    calib = load_calibration(args.calib, required=False) if os.path.exists(args.calib) else {}
    groups = open_groups(args, {j: calib.get(j, {"zero_tick": 750, "dir": 1})
                                for b in BUSES.values() for j in b["servos"]})
    todo = args.joints or [j for b in BUSES.values() for j in b["servos"]]
    test = math.radians(15.0)        # small enough to stay inside every joint's limits either way
    saved = 0
 
    # find every servo first, so a wrong baud / unpowered bus shows up before any posing
    print(f"[ping] {args.baud} baud")
    missing = []
    for g in groups.values():
        for j, sid in g.servos.items():
            if j in todo:
                ok = g.bus.read_pos(sid, 0.05) is not None
                print(f"  {g.name:9s} {j:20s} ID {sid:2d}  {'ok' if ok else 'NO REPLY'}")
                if not ok:
                    missing.append(j)
    if missing:
        for g in groups.values():
            g.bus.close()
        other = 115200 if args.baud != 115200 else 1_000_000
        sys.exit(f"\n{len(missing)} servo(s) did not answer: {missing}\n"
                 f"Nothing was calibrated. If none answered, try --baud {other}; otherwise check "
                 "that bus's power, jumper cap and cable, and the IDs (HiWonder_bus.py scan).")
    try:
        for g in groups.values():
            for j, sid in g.servos.items():
                if j not in todo:
                    continue
                g.bus.torque(sid, False)
                input(f"\n[{g.name} / {j} / ID {sid}] limp. Move it to SIM ZERO "
                      "(USD pose with this joint at 0), hold it, press Enter")
                reads = [g.bus.read_pos(sid, 0.05) for _ in range(5)]
                reads = [r for r in reads if r is not None]
                if not reads:
                    print("  no reply, skipped")
                    continue
                zero = int(np.median(reads))
                worst = [reachable_limits_deg(j, {"zero_tick": zero, "dir": d}) for d in (1, -1)]
                lo, hi = USD_LIMITS_DEG[j]
                if any(r is None or r != (lo, hi) for r in worst):
                    print(f"  WARNING: zero tick {zero} is close to the servo's 0/1500 point; part of "
                          f"{j}'s range [{lo}, {hi}] deg may be unreachable. Best: re-mount the horn "
                          "with the servo near tick 750 and calibrate this joint again.")
                sign = 1.0 if DEFAULT_JOINT_POS[j] >= 0 else -1.0      # test toward the default pose
                g.bus.torque(sid, True)
                g.bus.move(sid, zero, 300)
                time.sleep(0.4)
                g.bus.move(sid, round(zero + sign * test * TICKS_PER_RAD), 1000)
                time.sleep(1.2)
                ans = input(f"  Moved to what should be {math.degrees(sign * test):+.0f} deg. In Isaac "
                            f"Sim, set {j} to {math.degrees(sign * test):+.0f} deg: same direction? [y/n] ")
                d = 1 if ans.strip().lower().startswith("y") else -1
                g.bus.move(sid, zero, 800)
                time.sleep(0.9)
                g.bus.torque(sid, False)
                calib[j] = {"zero_tick": zero, "dir": d}
                print(f"  {j}: zero_tick {zero}, dir {d:+d}")
                with open(args.calib, "w") as f:              # save after every joint
                    json.dump(calib, f, indent=2)
                saved += 1
    finally:
        for g in groups.values():
            g.bus.close()
    if saved:
        print(f"\nsaved {saved} joint(s) to {args.calib}")
    else:
        print(f"\nnothing calibrated; {args.calib} was not written")
 
 
def run_check(args):
    calib = load_calibration(args.calib, required=not args.fake_servos)
    groups = open_groups(args, calib)
    imu = FakeIMU() if args.fake_imu else BNO055IMU(args.imu, args.imu_uart)
    try:
        preflight(groups, imu)
        legs = [groups[n] for n in LEG_BUSES]
        t0 = time.perf_counter()
        n = 50
        for _ in range(n):
            list(ThreadPoolExecutor(2).map(lambda g: g.read_q(), legs))
        print(f"  reading all 10 leg joints (2 buses in parallel): "
              f"{(time.perf_counter() - t0) / n * 1000:.1f} ms per step (budget {POLICY_DT * 1000:.0f} ms)")
    finally:
        for g in groups.values():
            g.bus.close()
 
 
def run_test_gamepad(args):
    pad = PS3Gamepad()
    print("waiting for controller... (Ctrl-C to quit)")
    try:
        while True:
            sx, sy = pad.stick()
            cmd = stick_to_command(sx, sy, args.allow_reverse)
            raw = pad.consume_raw_presses()
            acts = pad.consume_presses()
            print(f"\r{'connected   ' if pad.connected else 'disconnected'} stick x {sx:+.2f} y {sy:+.2f}"
                  f" -> vx {cmd[0]:+.2f} wz {cmd[2]:+.2f}  {raw or ''} {acts or ''}      ",
                  end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()
 
 
def main():
    ap = argparse.ArgumentParser(description="THIMBLE walking controller")
    sub = ap.add_subparsers(dest="mode", required=True)
 
    def hw(p):
        p.add_argument("--calib", default=CALIBRATION_FILE)
        p.add_argument("--baud", type=int, default=BUS_BAUD)
        p.add_argument("--servo-baud", action="append", metavar="JOINT=BAUD",
                       help="one servo at a different baud, e.g. knee_left=1000000 (repeatable)")
        p.add_argument("--fake-servos", action="store_true", help="no BusLinkers (dry run)")
 
    p = sub.add_parser("walk")
    hw(p)
    p.add_argument("--policy", required=True, help="policy.npz (from export-npz) or policy.onnx")
    p.add_argument("--imu", choices=["i2c", "uart"], default="i2c")
    p.add_argument("--imu-uart", default="/dev/serial0")
    p.add_argument("--fake-imu", action="store_true", help="bench test only: IMU reads upright")
    p.add_argument("--fake-gamepad", action="store_true", help="scripted stick/buttons (dry run)")
    p.add_argument("--allow-reverse", action="store_true", help="send vx < 0 (not trained!)")
    p.add_argument("--limp-on-exit", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--log", default=None, help="save obs/actions/timing to this .npz")
    p.add_argument("--action-clip", type=float, default=ACTION_CLIP,
                   help="cap on |action| (default %(default)s); use ~1 for first tests on a stand")
 
    p = sub.add_parser("calibrate")
    hw(p)
    p.add_argument("--joints", nargs="*", help="only these joints (default: all 14)")
 
    p = sub.add_parser("check")
    hw(p)
    p.add_argument("--imu", choices=["i2c", "uart"], default="i2c")
    p.add_argument("--imu-uart", default="/dev/serial0")
    p.add_argument("--fake-imu", action="store_true")
 
    p = sub.add_parser("test-gamepad")
    p.add_argument("--allow-reverse", action="store_true")
 
    p = sub.add_parser("export-npz")
    p.add_argument("src", help="exported/policy.onnx or model_XXXX.pt")
    p.add_argument("dst")
 
    args = ap.parse_args()
    {"walk": run_walk, "calibrate": run_calibrate, "check": run_check,
     "test-gamepad": run_test_gamepad,
     "export-npz": lambda a: export_npz(a.src, a.dst)}[args.mode](args)
 
 
if __name__ == "__main__":
    main()
 