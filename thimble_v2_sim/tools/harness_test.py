#!/usr/bin/env python3
"""
THIMBLE harness test: walk forward for a fixed time with no controller and no IMU,
and log every command and every servo reading to a CSV file for actuator identification
(stiffness, damping, armature, delay).
 
Based on walking_code.py and imports from it, so the joint order, default pose, joint
limits, bus serials / IDs, calibration file and policy loader are the same ones the real
walking test will use. Keep this file next to walking_code.py.
 
What changes compared to walking_code.py:
  * no PS3 controller: the command ramps from 0 to --vx (default 0.3 m/s, the top of the
    trained range) and is held for --duration seconds (default 10), wz = 0;
  * no BNO055: the 6 IMU inputs are fixed at "upright and not rotating"
    (base_ang_vel = 0, projected_gravity = (0, 0, -1)). That is only TRUE if the trunk is
    held rigidly level in the harness. If the harness lets the trunk swing or tilt, the
    policy is fed wrong data;
  * between policy steps, the spare time is used for extra position reads, so the servo
    response is sampled faster than 50 Hz;
  * every position reading, with its own timestamp, goes to the CSV.
 
Sequence:  move to default pose -> Enter -> stand (--stand-before s) -> walk (--duration s)
           -> stand (--stand-after s) -> hold default pose (or limp with --limp-on-exit)
 
Usage:
  python3 harness_test.py --policy policy.npz --action-clip 1          # first run
  python3 harness_test.py --policy policy.npz                          # full actions
  python3 harness_test.py --policy policy.npz --fake-servos --yes      # dry run, no hardware
 
Servos at a different baud:  --servo-baud knee_left=1000000  (the port switches baud for that
servo only). Skipping a servo:  --skip-joints knee_left  (see the warning it prints for leg joints).
 
Output:
  harness_<date>_<time>.csv   one row per read pass over both leg buses (see CSV_COLUMNS)
  harness_<date>_<time>.json  settings: calibration, tick scale, move time, joint order ...
"""
from __future__ import annotations
 
import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
 
import numpy as np
 
import walking_code as wc
 
J = wc.POLICY_JOINT_ORDER
LEG_GROUPS = wc.LEG_BUSES
TRACK_FAULT_DEG = 40.0         # |measured - target| above this ...
TRACK_FAULT_STEPS = 25         # ... for this many policy steps (0.5 s) -> fault (jammed / slipped horn)
LIMIT_FAULT_MARGIN_DEG = 10.0  # measured angle this far past a USD joint limit -> fault
 
 
def csv_columns() -> list[str]:
    cols = ["row", "kind", "phase", "step", "t_s", "cmd_vx", "cmd_wz"]
    for j in J:
        cols += [f"{j}_target_rad", f"{j}_target_tick", f"{j}_t_sent_s",
                 f"{j}_meas_tick", f"{j}_meas_rad", f"{j}_t_meas_s",
                 f"{j}_vel_est_rad_s", f"{j}_action"]
    cols += [f"obs_{i}" for i in range(wc.OBS_DIM)]
    cols += ["loop_ms", "health_joint", "vin_mv", "temp_c"]
    return cols
 
 
CSV_COLUMNS = csv_columns()
 
 
def read_pass(group: wc.ServoGroup, t0: float) -> dict[str, tuple[int | None, float]]:
    """Read every servo on one bus once. Time stamp = midpoint of request and reply."""
    out = {}
    for j, sid in group.servos.items():
        ta = time.perf_counter()
        tick = group.bus.read_pos(sid)
        tb = time.perf_counter()
        if tick is None:
            group.fails[j] += 1
        else:
            group.fails[j] = 0
            group.last_q[j] = group.to_rad(j, tick)
        out[j] = (tick, 0.5 * (ta + tb) - t0)
    return out
 
 
def write_targets(group: wc.ServoGroup, q: dict[str, float], ms: int, t0: float) -> dict[str, tuple[int, float]]:
    """Send one MOVE_TIME_WRITE per servo; return the tick sent and the send time."""
    out = {}
    for j, sid in group.servos.items():
        if j in q:
            lo, hi = (math.radians(x) for x in wc.JOINT_LIMITS_DEG[j])   # reachable range
            tick = int(min(max(group.to_ticks(j, min(max(q[j], lo), hi)), wc.TICK_MIN), wc.TICK_MAX))
            group.bus.move(sid, tick, ms)
            out[j] = (tick, time.perf_counter() - t0)
    return out
 
 
def estimate_lag_ms(t_cmd, y_cmd, t_meas, y_meas, max_lag_s=0.12):
    """Lag that best lines up the held (zero-order-hold) target with the measured angle."""
    if len(t_cmd) < 10 or len(t_meas) < 20:
        return None
    if np.ptp(np.percentile(y_cmd, [5, 95])) < math.radians(2.0):
        return None                              # target barely moves (e.g. parked at a limit)
    best = None
    for lag in np.arange(0.0, max_lag_s + 1e-9, 0.002):
        idx = np.searchsorted(t_cmd, t_meas - lag, side="right") - 1
        ok = idx >= 0
        if ok.sum() < 20:
            continue
        err = np.mean((y_meas[ok] - y_cmd[idx[ok]]) ** 2)
        if best is None or err < best[1]:
            best = (lag, err)
    if best is None or best[0] >= max_lag_s - 1e-9:
        return None                              # no clear minimum inside the search window
    return best[0] * 1000
 
 
def main():
    ap = argparse.ArgumentParser(description="THIMBLE harness walk test with CSV logging")
    ap.add_argument("--policy", required=True, help="policy.npz (walking_code.py export-npz) or .onnx")
    ap.add_argument("--calib", default=wc.CALIBRATION_FILE)
    ap.add_argument("--baud", type=int, default=wc.BUS_BAUD)
    ap.add_argument("--servo-baud", action="append", metavar="JOINT=BAUD",
                    help="one servo at a different baud, e.g. knee_left=1000000 (repeatable)")
    ap.add_argument("--skip-joints", nargs="*", default=[], metavar="JOINT",
                    help="leave these servos out (no reads, no commands, torque off); see notes")
    ap.add_argument("--vx", type=float, default=wc.VX_MAX, help="forward command, m/s (trained 0-0.3)")
    ap.add_argument("--duration", type=float, default=10.0, help="walking time, s")
    ap.add_argument("--stand-before", type=float, default=2.0)
    ap.add_argument("--stand-after", type=float, default=2.0)
    ap.add_argument("--action-clip", type=float, default=wc.ACTION_CLIP)
    ap.add_argument("--move-ms", type=int, default=wc.WALK_MOVE_MS,
                    help="servo move time per command (keep = the value used for walking)")
    ap.add_argument("--no-extra-reads", action="store_true", help="only read at the 50 Hz policy steps")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--fake-servos", action="store_true")
    ap.add_argument("--limp-on-exit", action="store_true")
    ap.add_argument("--yes", action="store_true", help="don't wait for Enter")
    args = ap.parse_args()
 
    if not 0.0 <= args.vx <= wc.VX_MAX:
        sys.exit(f"--vx {args.vx} is outside the trained range [0, {wc.VX_MAX}]")
 
    stamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = args.csv or f"harness_{stamp}.csv"
    meta_path = os.path.splitext(csv_path)[0] + ".json"
 
    all_joints = [j for b in wc.BUSES.values() for j in b["servos"]]
    skip = list(dict.fromkeys(args.skip_joints))
    bad = [j for j in skip if j not in all_joints]
    if bad:
        sys.exit(f"--skip-joints: unknown joint(s) {bad}; names are {all_joints}")
    calib = wc.load_calibration(args.calib, required=False)
    if not args.fake_servos:
        if not os.path.exists(args.calib):
            sys.exit(f"{args.calib} not found; run walking_code.py calibrate first")
        with open(args.calib) as f:
            have = json.load(f)
        need = [j for j in all_joints if j not in skip and j not in have]
        if need:
            sys.exit(f"{args.calib} has no entry for {need}; calibrate them or add them to --skip-joints")
    leg_skips = [j for j in skip if j in J]
    if leg_skips:
        print(f"WARNING: skipping LEG joint(s) {leg_skips}. They stay limp, and the policy is told they "
              "track its commands perfectly (their real angle is unknown). That leg's motion is not what "
              "the policy expects, so its data are biased; the other leg's data are the cleaner ones.")
    policy = wc.load_policy(args.policy)
    groups = wc.open_groups(args, calib)
    for g in groups.values():
        for j in skip:
            if j in g.servos:
                g.bus.torque(g.servos[j], False)
                del g.servos[j]
    legs = [groups[n] for n in LEG_GROUPS]
    pool = ThreadPoolExecutor(max_workers=2)
    ang_vel = np.zeros(3)                       # no IMU: trunk assumed held level and still
    proj_g = np.array([0.0, 0.0, -1.0])
 
    print("[preflight]  (IMU not used: the line below shows the fixed values)")
    wc.preflight(groups, wc.FakeIMU())
 
    for g in groups.values():
        g.torque(True)
        g.write_q(wc.DEFAULT_JOINT_POS, wc.STARTUP_MOVE_MS)
    print(f"[startup] moving to default pose over {wc.STARTUP_MOVE_MS} ms ...")
    time.sleep(wc.STARTUP_MOVE_MS / 1000 + 0.3)
    if not args.yes:
        input("Trunk fixed level in the harness, legs free to move, servo power on? Enter to start, Ctrl-C to abort ")
 
    meta = {
        "created": stamp, "policy": os.path.abspath(args.policy), "calibration_file": os.path.abspath(args.calib),
        "calibration": {j: calib[j] for j in J}, "ticks_per_rad": wc.TICKS_PER_RAD,
        "policy_dt_s": wc.POLICY_DT, "move_ms": args.move_ms, "action_scale": wc.ACTION_SCALE,
        "action_clip": args.action_clip, "joint_order": J,
        "default_joint_pos_rad": {j: wc.DEFAULT_JOINT_POS[j] for j in J},
        "joint_limits_deg": {j: wc.JOINT_LIMITS_DEG[j] for j in J},
        "buses": {n: wc.BUSES[n] for n in LEG_GROUPS}, "baud": args.baud,
        "vx": args.vx, "duration_s": args.duration, "stand_before_s": args.stand_before,
        "stand_after_s": args.stand_after, "imu": "none (fixed upright, zero rate)",
        "fake_servos": args.fake_servos,
        "skipped_joints": skip, "servo_baud_overrides": wc.servo_bauds(args),
        "notes": "t_* columns are seconds since the start of the stand_before phase. "
                 "target_* columns hold the most recent command sent to that joint; t_sent_s is when it was sent. "
                 "meas_* columns are empty when a read was missed. kind=policy rows feed the policy; "
                 "kind=extra rows are additional reads between policy steps.",
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
 
    fcsv = open(csv_path, "w", newline="")
    writer = csv.writer(fcsv)
    writer.writerow(CSV_COLUMNS)
 
    # state
    target_q = {j: wc.DEFAULT_JOINT_POS[j] for j in J}
    target_tick = {j: None for j in J}
    t_sent = {j: None for j in J}
    last_action = np.zeros(wc.ACT_DIM, dtype=np.float32)
    qd = {j: 0.0 for j in J}
    q_prev = t_prev = None
    limiter = wc.RateLimiter()
    track_bad = {j: 0 for j in J}
    pass_ms = []                                # duration of one read pass over both buses
    overruns = 0
    row = 0
    step = 0
    fault = None
    # in-memory copy for the end-of-run summary
    hist_cmd = {j: ([], []) for j in J}         # (t_sent, target_rad)
    hist_meas = {j: ([], []) for j in J}        # (t_meas, meas_rad), walk phase only
 
    t_walk0 = args.stand_before
    t_walk1 = t_walk0 + args.duration
    t_end = t_walk1 + args.stand_after
    t0 = time.perf_counter()
    t_next = t0
    last_phase = None
 
    def phase_at(t):
        return "stand_before" if t < t_walk0 else "walk" if t < t_walk1 else "stand_after"
 
    def emit(kind, phase, t_pass, cmd, reads, act=None, obs=None, loop_ms=None, health=(None, None, None)):
        nonlocal row
        r = [row, kind, phase, step, f"{t_pass:.5f}", f"{cmd[0]:.4f}", f"{cmd[2]:.4f}"]
        for i, j in enumerate(J):
            tick, tm = reads[j]
            r += [f"{target_q[j]:.5f}", "" if target_tick[j] is None else target_tick[j],
                  "" if t_sent[j] is None else f"{t_sent[j]:.5f}",
                  "" if tick is None else tick,
                  "" if tick is None else f"{legs_by_joint[j].to_rad(j, tick):.5f}",
                  f"{tm:.5f}",
                  f"{qd[j]:.4f}" if kind == "policy" else "",
                  f"{act[i]:.4f}" if act is not None else ""]
            if tick is not None and phase == "walk":
                hist_meas[j][0].append(tm)
                hist_meas[j][1].append(legs_by_joint[j].to_rad(j, tick))
        r += [f"{v:.5f}" for v in obs] if obs is not None else [""] * wc.OBS_DIM
        r += ["" if loop_ms is None else f"{loop_ms:.2f}",
              health[0] or "", "" if health[1] is None else health[1], "" if health[2] is None else health[2]]
        writer.writerow(r)
        row += 1
 
    legs_by_joint = {j: g for g in legs for j in g.servos}
 
    try:
        while True:
            t_tick = time.perf_counter()
            t_rel = t_tick - t0
            if t_rel >= t_end:
                break
            phase = phase_at(t_rel)
 
            # ---- sense (policy read pass)
            ta = time.perf_counter()
            reads = {}
            for part in pool.map(lambda g: read_pass(g, t0), legs):
                reads.update(part)
            for j in leg_skips:
                reads[j] = (None, ta - t0)
            pass_ms.append((time.perf_counter() - ta) * 1000)
            q = {j: (target_q[j] if j in leg_skips else legs_by_joint[j].last_q[j]) for j in J}
            if q_prev is not None:
                dt = max(1e-3, t_tick - t_prev)
                for j in J:
                    qd[j] = (1 - wc.JOINT_VEL_ALPHA) * qd[j] + wc.JOINT_VEL_ALPHA * (q[j] - q_prev[j]) / dt
            q_prev, t_prev = q, t_tick
 
            health = (None, None, None)
            if step % wc.HEALTH_EVERY_N_STEPS == 0:
                for hj, vin, temp in pool.map(lambda g: g.health_sample(), legs):
                    health = (hj, vin, temp)
                    if vin is not None and vin < wc.MIN_VIN_MV:
                        fault = f"supply low: {vin} mV at {hj}"
                    if temp is not None and temp > wc.MAX_TEMP_C:
                        fault = f"{hj} at {temp} C"
 
            # ---- safety (no IMU, so no fall detection: the harness has to catch the robot)
            for g in legs:
                j, n = g.worst_fail()
                if n >= wc.MAX_CONSECUTIVE_READ_FAILS:
                    fault = f"{g.name}: {j} missed {n} reads in a row"
            for g in legs:
                if g.wrapped:
                    fault = f"{sorted(g.wrapped)} moved past the servo's 0/1500 point"
            for j in J:
                lo, hi = wc.USD_LIMITS_DEG[j]
                deg = math.degrees(q[j])
                if deg < lo - LIMIT_FAULT_MARGIN_DEG or deg > hi + LIMIT_FAULT_MARGIN_DEG:
                    fault = f"{j} reads {deg:+.0f} deg, outside [{lo}, {hi}] (calibration or horn?)"
                if abs(math.degrees(q[j] - target_q[j])) > TRACK_FAULT_DEG:
                    track_bad[j] += 1
                    if track_bad[j] >= TRACK_FAULT_STEPS:
                        fault = f"{j} more than {TRACK_FAULT_DEG:.0f} deg from its target for 0.5 s (jammed?)"
                else:
                    track_bad[j] = 0
            if fault:
                emit("policy", phase, ta - t0, limiter.value, reads, health=health)
                break
 
            # ---- act
            act = None
            obs = None
            if phase == "walk":
                if step == 0 or last_phase != "walk":
                    last_action[:] = 0.0            # start like a sim reset
                    limiter.reset()
                cmd = limiter.step(np.array([args.vx, 0.0, 0.0]), wc.POLICY_DT)
                obs = wc.build_observation(ang_vel, proj_g, cmd, q, qd, last_action)
                act = np.asarray(policy(obs), dtype=np.float32)
                if args.action_clip is not None:
                    act = np.clip(act, -args.action_clip, args.action_clip)
                last_action = act
                new_q = wc.action_to_targets(act)
                ms = args.move_ms
            else:
                cmd = np.zeros(3)
                limiter.reset()
                new_q = {j: wc.DEFAULT_JOINT_POS[j] for j in J}
                ms = wc.STAND_MOVE_MS if (step > 0 and last_phase == "walk") else args.move_ms
            for part in pool.map(lambda g: write_targets(g, new_q, ms, t0), legs):
                for j, (tick, ts) in part.items():
                    target_q[j], target_tick[j], t_sent[j] = new_q[j], tick, ts
                    hist_cmd[j][0].append(ts)
                    hist_cmd[j][1].append(new_q[j])
            for j in leg_skips:                     # not sent; kept so the policy sees "perfect tracking"
                target_q[j] = new_q[j]
            loop_ms = (time.perf_counter() - t_tick) * 1000
            emit("policy", phase, ta - t0, cmd, reads, act, obs, loop_ms, health)
            last_phase = phase
 
            # ---- extra reads until the next policy step
            t_next += wc.POLICY_DT
            if not args.no_extra_reads:
                est = 1.3 * np.median(pass_ms[-20:]) / 1000
                while time.perf_counter() + est < t_next:
                    tb = time.perf_counter()
                    extra = {}
                    for part in pool.map(lambda g: read_pass(g, t0), legs):
                        extra.update(part)
                    for j in leg_skips:
                        extra[j] = (None, tb - t0)
                    pass_ms.append((time.perf_counter() - tb) * 1000)
                    emit("extra", phase_at(tb - t0), tb - t0, cmd, extra)
            if row % 200 < 3:
                fcsv.flush()
            if step % 50 == 0:
                print(f"  t {t_rel:5.1f} s  {phase:12s} vx {cmd[0]:.2f}  loop {loop_ms:5.1f} ms  "
                      f"read pass {np.median(pass_ms[-20:]):4.1f} ms  rows {row}", flush=True)
            step += 1
            sleep = t_next - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                overruns += 1
                t_next = time.perf_counter()
    except KeyboardInterrupt:
        print("\n[stopped by user]")
    finally:
        fcsv.close()
        if fault:
            print(f"[FAULT] {fault} -> legs limp")
            for g in groups.values():
                g.torque(False)
        elif args.limp_on_exit:
            for g in groups.values():
                g.torque(False)
        else:
            for g in legs:
                g.write_q(wc.DEFAULT_JOINT_POS, wc.STAND_MOVE_MS)
            print("[exit] holding default pose, torque ON (--limp-on-exit to release)")
        time.sleep(0.05)
        for g in groups.values():
            g.bus.close()
        pool.shutdown(wait=False)
 
    # ---- summary
    walk_s = max(1e-6, min(args.duration, (time.perf_counter() - t0) - t_walk0))
    print(f"\n[saved] {row} rows -> {csv_path}   settings -> {meta_path}")
    print(f"[timing] read pass median {np.median(pass_ms):.1f} ms, policy-step overruns {overruns}")
    print(f"{'joint':20s} {'samples/s':>9s} {'RMS err deg':>11s} {'lag ms':>7s}   (walk phase)")
    for j in J:
        tm, ym = map(np.asarray, hist_meas[j])
        tc, yc = map(np.asarray, hist_cmd[j])
        if len(tm) < 5:
            print(f"{j:20s} {'-':>9s}")
            continue
        inwalk = (tc >= t_walk0) & (tc < t_walk1)
        idx = np.searchsorted(tc, tm, side="right") - 1
        ok = idx >= 0
        rms = math.degrees(float(np.sqrt(np.mean((ym[ok] - yc[idx[ok]]) ** 2)))) if ok.any() else float("nan")
        lag = estimate_lag_ms(tc[inwalk], yc[inwalk], tm, ym)
        print(f"{j:20s} {len(tm) / walk_s:9.0f} {rms:11.2f} {('%.0f' % lag) if lag is not None else '-':>7s}")
    print("RMS err = measured vs most recent target. lag = shift that best lines the target up with the "
          "measurement; it lumps transport delay and the servo's response time together.")
    if fault:
        sys.exit(1)
 
 
if __name__ == "__main__":
    main()
 