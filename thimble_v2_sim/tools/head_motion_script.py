#!/usr/bin/env python3
"""
THIMBLE head motion: play a programmable motion on the 4 neck joints, in a loop.
 
Imports walking_code.py (keep this file next to it) for the neck bus serial, servo IDs,
calibration, tick conversion, joint limits and the Hiwonder driver, so it talks to the
servos exactly the way the walking code does. Only the NECK bus is opened; the leg servos
are never sent anything. Moving the head shifts the robot's centre of mass, so run it on
a stand or in the harness.
 
How to make your own motion (section 3 of this file):
  * a motion is built from small blocks: Keyframes, Oscillate, Hold, Sequence, Add,
    Repeat, Speed;
  * angles are ABSOLUTE joint angles in degrees, in the sim's sign convention
    (the same numbers as DEFAULT_JOINT_POS / the USD limits). Neutral is
        neck = +35   pitch = -35   yaw = 0   roll = 0
  * joint names: neck, pitch, yaw, roll (or the full names neck_c7_vertebra, head_pitch,
    head_yaw, head_roll);
  * add the new motion to MOTIONS, then `preview` it before running it.
  Motions can also come from a JSON file (--file), see `from_spec` and example_motions.json.
 
Usage (from thimble_v2_sim/, where thimble_calibration.json is):
  python3 tools/head_motion.py list
  python3 tools/head_motion.py preview look_around --plot look_around.png
  python3 tools/head_motion.py run look_around --loops 3
  python3 tools/head_motion.py run idle --duration 60 --speed 0.7
  python3 tools/head_motion.py run demo --fake-servos --yes          # dry run, no hardware
  python3 tools/head_motion.py run --file my_motions.json --motion wave
  python3 tools/head_motion.py pose yaw=-20 pitch=-30                # go there and hold (sign check)
 
Every run: preflight (servos answer, voltage, temperature) -> slow move to neutral ->
program loops -> Ctrl-C or end -> slow move back to neutral -> hold (or --limp-on-exit).
Every command is clipped to the joint's reachable range and speed-limited (section 1).
"""
from __future__ import annotations
 
import argparse
import csv
import json
import math
import os
import sys
import time
 
import walking_code as wc
 
NECK = list(wc.NECK_JOINTS)            # neck_c7_vertebra, head_pitch, head_yaw, head_roll
NEUTRAL = {j: math.degrees(wc.DEFAULT_JOINT_POS[j]) for j in NECK}
ALIASES = {"neck": "neck_c7_vertebra", "pitch": "head_pitch", "yaw": "head_yaw", "roll": "head_roll"}
 
# =============================================================================
# 1. SETTINGS
# =============================================================================
CONTROL_HZ = 50                         # command rate; each command = servo move over 1/CONTROL_HZ s
MAX_SPEED_DEG_S = {                     # hard cap on commanded joint speed (rate limiter)
    "neck_c7_vertebra": 90.0,
    "head_pitch": 120.0,
    "head_yaw": 150.0,
    "head_roll": 90.0,
}
APPROACH_SPEED_DEG_S = 30.0             # start-up and finish moves to/from neutral
LIMIT_MARGIN_DEG = 10.0                  # stay this far inside the USD joint limits
HEAD_SERVO_BAUD = {"head_yaw": 1_000_000}   # head_yaw answers at 1 Mbps (Turn 118). Delete the entry
                                            # once it is set to 115200; --servo-baud overrides this.
HEALTH_EVERY_N_STEPS = 50               # voltage + temperature of one servo, round-robin (~1 s)
MAX_READ_FAILS = 10                     # consecutive missed position reads of one servo -> stop
TRACK_FAULT_DEG = 30.0                  # |measured - commanded| above this ...
TRACK_FAULT_S = 1.0                     # ... for this long -> stop (blocked / slipped horn)
PREVIEW_ENDLESS_S = 20.0                # how much of an endless motion `preview` samples
 
 
# =============================================================================
# 2. MOTION BUILDING BLOCKS
#    Every block has a duration (math.inf = endless) and sample(t, start) -> pose,
#    where pose and start are {joint: degrees} for all 4 neck joints and `start` is
#    the pose the head was in when the block began.
# =============================================================================
def _linear(u): return u
def _cosine(u): return 0.5 - 0.5 * math.cos(math.pi * u)
def _min_jerk(u): return u * u * u * (10 - 15 * u + 6 * u * u)   # zero speed AND accel at both ends
 
 
EASE = {"linear": _linear, "cosine": _cosine, "smooth": _min_jerk}
 
 
def joint_name(name: str) -> str:
    j = ALIASES.get(name, name)
    if j not in NECK:
        raise ValueError(f"unknown joint {name!r}; use {list(ALIASES)} or {NECK}")
    return j
 
 
class Motion:
    duration: float = math.inf
 
    def sample(self, t: float, start: dict) -> dict:
        raise NotImplementedError
 
    def end_pose(self, start: dict) -> dict:
        return self.sample(self.duration, start)
 
 
class Frame:
    """One keyframe: reach `pose` in move_s seconds (eased), then stay hold_s seconds."""
 
    def __init__(self, move_s: float, pose: dict, hold_s: float = 0.0, ease: str | None = None):
        if move_s < 0 or hold_s < 0:
            raise ValueError("move_s and hold_s must be >= 0")
        if ease is not None and ease not in EASE:
            raise ValueError(f"ease {ease!r} not in {list(EASE)}")
        self.move_s, self.hold_s, self.ease = move_s, hold_s, ease
        self.pose = {joint_name(k): float(v) for k, v in pose.items()}
 
 
def go(move_s: float, hold: float = 0.0, ease: str | None = None, **joints) -> Frame:
    """Shorthand: go(1.0, hold=0.5, yaw=-40, pitch=-25). Joints left out keep their angle."""
    return Frame(move_s, joints, hold, ease)
 
 
class Keyframes(Motion):
    """Pass through the frames in order, starting from wherever the head is."""
 
    def __init__(self, *frames: Frame, ease: str = "smooth"):
        if not frames:
            raise ValueError("Keyframes needs at least one frame")
        self.frames, self.ease = frames, ease
        self.duration = sum(f.move_s + f.hold_s for f in frames)
 
    def sample(self, t, start):
        pose, t0 = dict(start), 0.0
        for f in self.frames:
            target = {**pose, **f.pose}
            if f.move_s > 0 and t < t0 + f.move_s:
                e = EASE[f.ease or self.ease]((t - t0) / f.move_s)
                return {j: pose[j] + (target[j] - pose[j]) * e for j in pose}
            t0 += f.move_s
            if t < t0 + f.hold_s:
                return target
            t0 += f.hold_s
            pose = target
        return pose
 
 
class Hold(Motion):
    """Stay where the head is for `seconds` (math.inf = until stopped)."""
 
    def __init__(self, seconds: float):
        self.duration = seconds
 
    def sample(self, t, start):
        return dict(start)
 
 
class Oscillate(Motion):
    """Sine wave on one joint: center + amp * sin(2 pi t / period + phase).
 
    center=None -> oscillate about the joint's angle at the start. cycles=None -> endless.
    fade_s ramps the amplitude in (and out, if finite) so the start/end has no jump.
    """
 
    def __init__(self, joint: str, amp: float, period: float, cycles: float | None = None,
                 center: float | None = None, phase_deg: float = 0.0, fade_s: float = 0.0):
        if period <= 0:
            raise ValueError("period must be > 0")
        self.joint, self.amp, self.period = joint_name(joint), amp, period
        self.center, self.phase, self.fade_s = center, math.radians(phase_deg), fade_s
        self.duration = math.inf if cycles is None else cycles * period
 
    def sample(self, t, start):
        t = min(t, self.duration)
        env = 1.0
        if self.fade_s > 0:
            env = min(1.0, t / self.fade_s)
            if math.isfinite(self.duration):
                env = min(env, (self.duration - t) / self.fade_s)
        c = start[self.joint] if self.center is None else self.center
        return {**start, self.joint: c + max(env, 0.0) * self.amp *
                math.sin(2 * math.pi * t / self.period + self.phase)}
 
 
class Sequence(Motion):
    """Play motions one after another; each starts where the previous one ended."""
 
    def __init__(self, *motions: Motion):
        if any(not math.isfinite(m.duration) for m in motions[:-1]):
            raise ValueError("only the LAST motion of a Sequence may be endless")
        self.motions = motions
        self.duration = sum(m.duration for m in motions)
        self._cache: dict = {}
 
    def _starts(self, start):
        key = tuple(round(start[j], 6) for j in NECK)
        if key not in self._cache:
            starts, s = [], dict(start)
            for m in self.motions:
                starts.append(s)
                if math.isfinite(m.duration):
                    s = m.end_pose(s)
            self._cache = {key: starts}            # keep only the latest (loops reuse it)
        return self._cache[key]
 
    def sample(self, t, start):
        starts, t0 = self._starts(start), 0.0
        for m, s in zip(self.motions, starts):
            if t < t0 + m.duration or m is self.motions[-1]:
                return m.sample(min(t - t0, m.duration), s)
            t0 += m.duration
 
 
class Add(Motion):
    """First motion plus the others laid on top as offsets from NEUTRAL.
 
    Add(look_around, Oscillate("roll", 5, 2.0)) = look around with a roll wobble.
    Lasts as long as the first motion.
    """
 
    def __init__(self, base: Motion, *layers: Motion):
        self.base, self.layers = base, layers
        self.duration = base.duration
 
    def sample(self, t, start):
        pose = self.base.sample(t, start)
        for layer in self.layers:
            s = layer.sample(min(t, layer.duration), NEUTRAL)
            for j in NECK:
                pose[j] += s[j] - NEUTRAL[j]
        return pose
 
 
def Repeat(motion: Motion, n: int) -> Motion:
    return Sequence(*([motion] * n))
 
 
class Speed(Motion):
    """Play `motion` faster (factor > 1) or slower (factor < 1)."""
 
    def __init__(self, motion: Motion, factor: float):
        if factor <= 0:
            raise ValueError("speed factor must be > 0")
        self.motion, self.k = motion, factor
        self.duration = motion.duration / factor
 
    def sample(self, t, start):
        return self.motion.sample(t * self.k, start)
 
 
# =============================================================================
# 3. MOTION LIBRARY  <-- edit / add motions here
#    Neutral: neck +35, pitch -35, yaw 0, roll 0 (degrees, sim sign convention).
#    Which way "+" points on the real robot depends on the calibration; check each joint
#    once with the `pose` command (small angles) before trusting a motion's look.
# =============================================================================
def build_motions() -> dict[str, Motion]:
    nod = Keyframes(
        go(0.40, pitch=-25), go(0.40, pitch=-41),     # pitch limit is -45 (USD), so the
        go(0.40, pitch=-25), go(0.40, pitch=-41),     # nod can only go ~6 deg below neutral
        go(0.40, pitch=-35, hold=1.0),
    )
    shake = Keyframes(
        go(0.40, yaw=-25), go(0.65, yaw=25),          # min-jerk peak speed = 1.875 * angle / time
        go(0.65, yaw=-25), go(0.65, yaw=25),          # = 1.875 * 50 / 0.65 = 144 deg/s (< 150 cap)
        go(0.40, yaw=0, hold=1.0),
    )
    look_around = Keyframes(
        go(1.2, yaw=-70, pitch=-30, hold=0.8),
        go(1.8, yaw=70, pitch=-30, hold=0.8),
        go(1.0, yaw=0, neck=45, pitch=-20, hold=0.6),
        go(1.0, neck=35, pitch=-35, hold=1.0),
    )
    curious_tilt = Keyframes(
        go(0.6, roll=20, pitch=-25, hold=1.0),
        go(0.9, roll=-20, hold=1.0),
        go(0.6, roll=0, pitch=-35, hold=0.8),
    )
    figure8 = Add(                       # yaw at f, pitch at 2f -> figure-eight (Lissajous)
        Oscillate("yaw", amp=30, period=4.0, cycles=2, fade_s=1.0),
        Oscillate("pitch", amp=6, period=2.0, cycles=4, fade_s=1.0),
    )
    idle = Add(                          # endless slow "alive" drift; periods not multiples
        Oscillate("neck", amp=3, period=4.0, fade_s=2.0),        # of each other, so it
        Oscillate("yaw", amp=12, period=9.0, fade_s=2.0),        # rarely repeats exactly
        Oscillate("roll", amp=4, period=6.5, phase_deg=90, fade_s=2.0),
    )
    return {
        "center": Hold(2.0),
        "nod": nod,
        "shake": shake,
        "look_around": look_around,
        "curious_tilt": curious_tilt,
        "figure8": figure8,
        "idle": idle,
        "demo": Sequence(nod, Hold(0.5), look_around, curious_tilt, figure8, shake),
    }
 
 
# =============================================================================
# 4. JSON MOTIONS (--file). A file holds {"name": spec, ...}; a spec is one of
#   {"keyframes": [{"move": 1.0, "hold": 0.5, "ease": "smooth", "yaw": -40}, ...]}
#   {"oscillate": {"joint": "yaw", "amp": 20, "period": 3, "cycles": 2, "fade_s": 0.5}}
#   {"hold": 2.0}
#   {"sequence": [spec, ...]}       {"add": [spec, spec, ...]}
#   {"repeat": {"n": 3, "motion": spec}}   {"speed": {"factor": 0.5, "motion": spec}}
#   {"use": "nod"}                  (a motion from MOTIONS)
# =============================================================================
def from_spec(spec, library: dict[str, Motion]) -> Motion:
    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError(f"each motion spec must be a dict with one key, got {spec!r}")
    (kind, v), = spec.items()
    if kind == "keyframes":
        frames = []
        for f in v:
            f = dict(f)
            move, hold, ease = f.pop("move"), f.pop("hold", 0.0), f.pop("ease", None)
            frames.append(Frame(move, f, hold, ease))
        return Keyframes(*frames)
    if kind == "oscillate":
        return Oscillate(**v)
    if kind == "hold":
        return Hold(math.inf if v is None else float(v))
    if kind == "sequence":
        return Sequence(*(from_spec(s, library) for s in v))
    if kind == "add":
        return Add(*(from_spec(s, library) for s in v))
    if kind == "repeat":
        return Repeat(from_spec(v["motion"], library), int(v["n"]))
    if kind == "speed":
        return Speed(from_spec(v["motion"], library), float(v["factor"]))
    if kind == "use":
        if v not in library:
            raise ValueError(f"'use': no motion named {v!r}; known: {sorted(library)}")
        return library[v]
    raise ValueError(f"unknown motion type {kind!r}")
 
 
def load_motions(path: str | None) -> dict[str, Motion]:
    motions = build_motions()
    if path:
        with open(path) as f:
            specs = json.load(f)
        for name, spec in specs.items():
            try:
                motions[name] = from_spec(spec, motions)
            except (ValueError, TypeError, KeyError) as e:
                sys.exit(f"{path}: motion {name!r}: {e}")
    return motions
 
 
# =============================================================================
# 5. LIMITS, SPEED CAP, PROGRAM CHECK
# =============================================================================
def command_limits(calib: dict) -> dict[str, tuple[float, float]]:
    """USD limits minus LIMIT_MARGIN_DEG, intersected with what the servo can reach
    without crossing its 0/1500 point (wc.reachable_limits_deg)."""
    out = {}
    for j in NECK:
        lo, hi = wc.USD_LIMITS_DEG[j]
        r = wc.reachable_limits_deg(j, calib[j])
        if r is None:
            sys.exit(f"{j}: no part of its range is reachable (zero_tick {calib[j]['zero_tick']}); "
                     "re-mount the horn near tick 750 and re-run walking_code.py calibrate")
        out[j] = (max(lo + LIMIT_MARGIN_DEG, r[0]), min(hi - LIMIT_MARGIN_DEG, r[1]))
    return out
 
 
class Shaper:
    """Clip each target to the joint limits, then cap the change per step at the speed limit."""
 
    def __init__(self, limits, start: dict, max_speed=MAX_SPEED_DEG_S):
        self.limits, self.max_speed = limits, max_speed
        self.cmd = dict(start)
        self.clipped = {j: 0 for j in NECK}
        self.rate_limited = {j: 0 for j in NECK}
 
    def __call__(self, target: dict, dt: float, speed_cap: float | None = None) -> dict:
        for j in NECK:
            lo, hi = self.limits[j]
            x = min(max(target[j], lo), hi)
            self.clipped[j] += x != target[j]
            step = (speed_cap or self.max_speed[j]) * dt
            d = x - self.cmd[j]
            if abs(d) > step + 1e-9:
                d = math.copysign(step, d)
                self.rate_limited[j] += 1
            self.cmd[j] += d
        return dict(self.cmd)
 
 
def check_program(motion: Motion, limits, hz=CONTROL_HZ, loops=1):
    """Sample the program like the runner does. Returns (times, raw, shaped, report rows)."""
    dt = 1.0 / hz
    span = motion.duration * loops if math.isfinite(motion.duration) else PREVIEW_ENDLESS_S
    n = int(round(span * hz)) + 1
    shaper = Shaper(limits, {j: min(max(NEUTRAL[j], limits[j][0]), limits[j][1]) for j in NECK})
    times, raw, shaped = [], [], []
    start, k = dict(NEUTRAL), 0
    for i in range(n):
        t = i * dt
        if math.isfinite(motion.duration) and motion.duration > 0:
            while t - k * motion.duration >= motion.duration and k < loops - 1:
                start = motion.end_pose(start)
                k += 1
            tl = t - k * motion.duration
        else:
            tl = t
        p = motion.sample(tl, start)
        times.append(t)
        raw.append(p)
        shaped.append(shaper(p, dt))
    rows = []
    for j in NECK:
        xs = [p[j] for p in raw]
        v = max((abs(xs[i + 1] - xs[i]) * hz for i in range(len(xs) - 1)), default=0.0)
        rows.append((j, min(xs), max(xs), v, limits[j], shaper.clipped[j], shaper.rate_limited[j]))
    return times, raw, shaped, rows
 
 
def print_report(name: str, motion: Motion, rows, loops_note="") -> bool:
    d = "endless" if not math.isfinite(motion.duration) else f"{motion.duration:.2f} s per loop"
    print(f"motion '{name}': {d}{loops_note}")
    print(f"  {'joint':17s} {'program min..max':>18s} {'peak speed':>11s} {'allowed range':>17s}  notes")
    ok = True
    for j, lo, hi, v, (llo, lhi), nclip, nrate in rows:
        notes = []
        if nclip and abs(hi - lo) < 1e-9:
            notes.append(f"held at {min(max(lo, llo), lhi):+.1f} instead of {lo:+.1f} (out of range)")
        elif nclip:
            notes.append(f"CLIPPED to range ({nclip} samples)")
        if nrate:
            notes.append(f"speed-capped at {MAX_SPEED_DEG_S[j]:.0f} deg/s ({nrate} samples)")
        ok &= not notes
        print(f"  {j:17s} {lo:+7.1f} .. {hi:+6.1f}   {v:6.0f} deg/s   {llo:+6.1f} .. {lhi:+6.1f}  "
              + ("; ".join(notes) or "ok"))
    if not ok:
        print("  -> the robot will NOT follow this motion exactly (see notes). A clipped joint\n"
              "     whose allowed range is one-sided (e.g. yaw -160..-4) needs its horn re-mounted\n"
              "     near tick 750 and a new `walking_code.py calibrate`; a speed-capped joint needs\n"
              "     slower keyframes, --speed < 1, or a higher MAX_SPEED_DEG_S.")
    return ok
 
 
# =============================================================================
# 6. HARDWARE RUNNER
# =============================================================================
class NeckRig:
    def __init__(self, args, calib):
        self.group = wc.open_groups(args, calib, names=("neck",))["neck"]
        self.fails = {j: 0 for j in NECK}
        self.measured = {j: None for j in NECK}
        self._rr = 0
 
    def to_rad(self, pose_deg: dict) -> dict:
        return {j: math.radians(v) for j, v in pose_deg.items()}
 
    def send(self, cmd_deg: dict, ms: int):
        self.group.write_q(self.to_rad(cmd_deg), ms)
 
    def read_one(self) -> tuple[str, float | None]:
        """One position read per step, round-robin (keeps the step well inside 20 ms)."""
        j = NECK[self._rr % len(NECK)]
        self._rr += 1
        t = self.group.bus.read_pos(self.group.servos[j])
        if t is None:
            self.fails[j] += 1
            return j, None
        self.fails[j] = 0
        self.measured[j] = math.degrees(self.group.to_rad(j, t))
        return j, self.measured[j]
 
 
def preflight(rig: NeckRig) -> dict:
    problems, pose = [], {}
    for j, sid in rig.group.servos.items():
        t = rig.group.bus.read_pos(sid, deadline_s=0.05)
        if t is None:
            hint = " (check its baud: --servo-baud %s=115200 or =1000000)" % j
            problems.append(f"{j} (ID {sid}) did not answer{hint}")
            continue
        q = math.degrees(rig.group.to_rad(j, t))
        vin, temp = rig.group.bus.read_vin_mv(sid), rig.group.bus.read_temp_c(sid)
        print(f"  {j:17s} ID {sid}  tick {t:5d}  {q:+7.1f} deg  {(vin or 0) / 1000:5.2f} V  {temp} C")
        lo, hi = wc.USD_LIMITS_DEG[j]
        if j in rig.group.wrapped:
            problems.append(f"{j}: reads across the servo's 0/1500 point; with torque off, turn it by "
                            "hand toward neutral first (else the servo may go the long way round)")
        if not (lo - 15 <= q <= hi + 15):
            problems.append(f"{j}: reads {q:+.0f} deg, far outside [{lo}, {hi}] -> calibration or horn")
        if vin is not None and vin < wc.MIN_VIN_MV:
            problems.append(f"{j}: supply {vin} mV < {wc.MIN_VIN_MV} mV")
        if temp is not None and temp > wc.MAX_TEMP_C:
            problems.append(f"{j}: {temp} C > {wc.MAX_TEMP_C} C")
        pose[j] = q
    if problems:
        sys.exit("PREFLIGHT FAILED:\n  " + "\n  ".join(problems))
    return pose
 
 
class Stop(Exception):
    pass
 
 
def run_program(args, motion: Motion, name: str):
    calib = wc.load_calibration(args.calib, required=not args.fake_servos)
    limits = command_limits(calib)
    for j in NECK:                                   # so wc's own clamp in write_q agrees
        wc.JOINT_LIMITS_DEG[j] = limits[j]
    loops = args.loops if math.isfinite(motion.duration) else 1
    *_, rows = check_program(motion, limits, loops=max(1, min(loops, 3)) if loops else 1)
    ok = print_report(name, motion, rows)
    if not ok and not args.yes:
        input("Press Enter to run it anyway (Ctrl-C to cancel) ")
 
    rig = NeckRig(args, calib)
    print("preflight:")
    start_meas = preflight(rig)
    dt = 1.0 / CONTROL_HZ
    ms = int(round(1000 * dt))
    shaper = Shaper(limits, start_meas)
    log = None
    if args.log:
        log_f = open(args.log, "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["t_s", "phase", "loop"] + [f"target_{j}" for j in NECK]
                     + [f"cmd_{j}" for j in NECK] + [f"meas_{j}" for j in NECK] + ["vin_mv", "temp_c"])
 
    def step_loop(phase, target_fn, until_fn, speed_cap=None):
        """Run fixed-rate steps until until_fn(t_phase) is true. Returns elapsed phase time."""
        t_start = time.perf_counter()
        next_tick, step, track_bad = t_start, 0, {j: 0.0 for j in NECK}
        while True:
            t_phase = time.perf_counter() - t_start
            if until_fn(t_phase):
                return t_phase
            target, loop_i = target_fn(t_phase)
            cmd = shaper(target, dt, speed_cap)
            rig.send(cmd, ms)
            j, meas = rig.read_one()
            if rig.fails[j] >= MAX_READ_FAILS:
                raise Stop(f"{j}: {MAX_READ_FAILS} position reads in a row failed (cable / power?)")
            if meas is not None:
                track_bad[j] = track_bad[j] + dt * len(NECK) if abs(meas - cmd[j]) > TRACK_FAULT_DEG else 0.0
                if track_bad[j] > TRACK_FAULT_S:
                    raise Stop(f"{j}: {abs(meas - cmd[j]):.0f} deg from its command for {TRACK_FAULT_S} s "
                               "(blocked, overloaded or horn slipped)")
            vin = temp = None
            if step % HEALTH_EVERY_N_STEPS == HEALTH_EVERY_N_STEPS - 1:
                hj, vin, temp = rig.group.health_sample()
                if vin is not None and vin < wc.MIN_VIN_MV:
                    raise Stop(f"{hj}: supply {vin} mV < {wc.MIN_VIN_MV} mV")
                if temp is not None and temp > wc.MAX_TEMP_C:
                    raise Stop(f"{hj}: {temp} C > {wc.MAX_TEMP_C} C")
            if log:
                log.writerow([f"{time.perf_counter() - T0:.4f}", phase, loop_i]
                             + [f"{target[k]:.2f}" for k in NECK] + [f"{cmd[k]:.2f}" for k in NECK]
                             + [f"{meas:.2f}" if (k == j and meas is not None) else "" for k in NECK]
                             + [vin if vin is not None else "", temp if temp is not None else ""])
            step += 1
            next_tick += dt
            slack = next_tick - time.perf_counter()
            if slack > 0:
                time.sleep(slack)
            else:
                next_tick = time.perf_counter()      # overran: don't try to catch up
 
    def settle(phase, pose):
        """Move to `pose` (clipped to the allowed range) at APPROACH_SPEED_DEG_S, then hold 0.5 s."""
        state = {"done_at": None}
        goal = {j: min(max(pose[j], limits[j][0]), limits[j][1]) for j in NECK}
 
        def until(t):
            if all(abs(shaper.cmd[j] - goal[j]) < 1e-6 for j in NECK):
                state["done_at"] = state["done_at"] or t
                return t - state["done_at"] > 0.5
            return False
        step_loop(phase, lambda t: (pose, -1), until, speed_cap=APPROACH_SPEED_DEG_S)
 
    T0 = time.perf_counter()
    stop_reason = None
    try:
        if not args.yes:
            input(f"Head will move slowly to neutral {NEUTRAL}. Press Enter ")
        settle("to_neutral", NEUTRAL)
        shaper.clipped = {j: 0 for j in NECK}           # count only the program's own clipping
        shaper.rate_limited = {j: 0 for j in NECK}
        print(f"running '{name}' "
              + (f"for {args.loops} loop(s)" if args.loops and math.isfinite(motion.duration) else "until Ctrl-C")
              + (f", max {args.duration:.0f} s" if args.duration else "")
              + (f", speed x{args.speed}" if args.speed != 1 else "") + " ...")
        prog = Speed(motion, args.speed) if args.speed != 1 else motion
        st = {"k": 0, "start": dict(NEUTRAL)}
 
        def target(t):
            if math.isfinite(prog.duration) and prog.duration > 0:
                while t - st["k"] * prog.duration >= prog.duration:
                    st["start"] = prog.end_pose(st["start"])
                    st["k"] += 1
                    print(f"  loop {st['k']} done")
                return prog.sample(t - st["k"] * prog.duration, st["start"]), st["k"]
            return prog.sample(t, st["start"]), 0
 
        def until(t):
            if args.duration and t >= args.duration:
                return True
            return bool(args.loops) and math.isfinite(prog.duration) and t >= args.loops * prog.duration
 
        step_loop("program", target, until)
    except KeyboardInterrupt:
        stop_reason = "Ctrl-C"
    except Stop as e:
        stop_reason = f"FAULT: {e}"
    finally:
        counts = {j: (shaper.clipped[j], shaper.rate_limited[j]) for j in NECK}   # program only
        if stop_reason:
            print(f"\nstopping ({stop_reason})")
        at_neutral = False
        try:
            if "reads in a row" not in (stop_reason or ""):   # can't confirm a silent servo moved
                settle("to_neutral_end", NEUTRAL)
                at_neutral = True
        except (KeyboardInterrupt, Stop) as e:
            print(f"return to neutral interrupted ({e or 'Ctrl-C'})")
        if args.limp_on_exit:
            print("torque OFF: the head will drop under gravity")
            rig.group.torque(False)
        else:
            print(("holding neutral" if at_neutral else "holding the LAST commanded pose")
                  + " (servos stay powered); --limp-on-exit releases them")
        if log:
            log_f.close()
            print(f"log: {args.log}")
        print("steps clipped / speed-capped during the program:", counts)
        rig.group.bus.close()
 
 
# =============================================================================
# 7. COMMAND LINE
# =============================================================================
def parse_pose(items: list[str]) -> dict:
    pose = {}
    for it in items:
        try:
            k, v = it.split("=")
            pose[joint_name(k.strip())] = float(v)
        except ValueError as e:
            sys.exit(f"pose: expected JOINT=DEG (e.g. yaw=-20), got {it!r} ({e})")
    return pose
 
 
def main():
    ap = argparse.ArgumentParser(description="THIMBLE head motion player")
    sub = ap.add_subparsers(dest="cmd", required=True)
 
    def common(p):
        p.add_argument("--file", help="JSON file with extra motions (section 4)")
        p.add_argument("--calib", default=wc.CALIBRATION_FILE)
 
    def hw(p):
        common(p)
        p.add_argument("--baud", type=int, default=wc.BUS_BAUD)
        p.add_argument("--servo-baud", action="append", metavar="JOINT=BAUD",
                       help="servo at a different baud (default: %s)" %
                       ", ".join(f"{k}={v}" for k, v in HEAD_SERVO_BAUD.items()))
        p.add_argument("--fake-servos", action="store_true", help="no BusLinker (dry run)")
        p.add_argument("--yes", action="store_true", help="don't stop for Enter")
        p.add_argument("--limp-on-exit", action="store_true", help="torque off at the end (head drops)")
        p.add_argument("--log", help="CSV of targets / commands / readings")
 
    p = sub.add_parser("list"); common(p)
    p = sub.add_parser("preview"); common(p)
    p.add_argument("motion")
    p.add_argument("--loops", type=int, default=2)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--plot", help="save a PNG of the program (needs matplotlib)")
    p = sub.add_parser("run"); hw(p)
    p.add_argument("motion", nargs="?", default="look_around")
    p.add_argument("--loops", type=int, default=0, help="number of loops (0 = until Ctrl-C)")
    p.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    p.add_argument("--speed", type=float, default=1.0, help="time scale (0.5 = half speed)")
    p = sub.add_parser("pose", help="move to JOINT=DEG ... and hold until Ctrl-C"); hw(p)
    p.add_argument("joints", nargs="+")
    args = ap.parse_args()
 
    if hasattr(args, "servo_baud") and args.servo_baud is None:
        args.servo_baud = [f"{k}={v}" for k, v in HEAD_SERVO_BAUD.items()]
    motions = load_motions(args.file)
 
    if args.cmd == "list":
        for n, m in motions.items():
            d = "endless" if not math.isfinite(m.duration) else f"{m.duration:5.2f} s"
            print(f"  {n:15s} {d}")
        return
 
    if args.cmd == "pose":
        args.loops, args.duration, args.speed = 0, None, 1.0
        target = parse_pose(args.joints)
        run_program(args, Keyframes(Frame(1.5, target, hold_s=math.inf)), "pose " + " ".join(args.joints))
        return
 
    if args.motion not in motions:
        sys.exit(f"no motion {args.motion!r}; known: {', '.join(motions)}")
    motion = motions[args.motion]
    if args.speed <= 0:
        sys.exit("--speed must be > 0")
    if args.speed != 1 and args.cmd == "preview":
        motion = Speed(motion, args.speed)
 
    if args.cmd == "preview":
        calib = wc.load_calibration(args.calib, required=False)
        limits = command_limits(calib)
        times, raw, shaped, rows = check_program(motion, limits, loops=args.loops)
        print_report(args.motion, motion, rows,
                     f", previewing {args.loops} loop(s)" if math.isfinite(motion.duration) else
                     f", previewing {PREVIEW_ENDLESS_S:.0f} s")
        if args.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(len(NECK), 1, figsize=(9, 7), sharex=True)
            for ax, j in zip(axes, NECK):
                ax.axhspan(*limits[j], color="0.92", lw=0, label="allowed range")
                ax.plot(times, [p[j] for p in raw], "--", color="0.45", lw=1.2, label="program")
                ax.plot(times, [p[j] for p in shaped], color="#2a6fb0", lw=1.8, label="sent to servo")
                ax.set_ylabel(f"{j}\n(deg)", fontsize=8)
                ax.grid(alpha=0.3)
            axes[0].legend(loc="upper right", fontsize=8, ncol=3)
            axes[-1].set_xlabel("time (s)")
            fig.suptitle(f"head motion '{args.motion}'")
            fig.tight_layout()
            fig.savefig(args.plot, dpi=120)
            print(f"plot: {args.plot}")
        return
 
    run_program(args, motion, args.motion)
 
 
if __name__ == "__main__":
    main()
 