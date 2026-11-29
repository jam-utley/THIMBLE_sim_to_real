#!/usr/bin/env python3
"""
Hiwonder bus-servo driver (HX-35HM etc.) for one or more BusLinker V3.0 boards,
addressing each board (= one servo bus) by its USB serial number instead of
/dev/ttyACM*, which can change order between boots or replugs.
 
The BusLinker's CH343 USB-serial chip reports a unique serial number, so each
board can be found no matter which USB socket or ttyACM number it gets.
 
Protocol (Hiwonder / LewanSoul bus servo protocol):
    0x55 0x55 | ID | LEN | CMD | PARAMS... | CHECKSUM
    LEN      = len(PARAMS) + 3
    CHECKSUM = (~(ID + LEN + CMD + sum(PARAMS))) & 0xFF
    ID 254 = broadcast: every servo on the bus obeys, none replies.
 
Usage:
    pip install pyserial
 
    # 1. List the boards plugged in and their serial numbers
    python3 HiWonder_bus_serial.py buses
 
    # 2. Copy each serial into BUSES below (or pass it directly to --bus)
 
    # 3. Command a bus by name, by serial number, or by a unique part of it
    python3 HiWonder_bus_serial.py --bus left scan
    python3 HiWonder_bus_serial.py --bus left move 11            # servo 11 -> 0
    python3 HiWonder_bus_serial.py --bus left move 11 750 1500   # servo 11 -> tick 750 over 1.5 s
    python3 HiWonder_bus_serial.py --bus left move all           # every servo on the bus -> 0
    python3 HiWonder_bus_serial.py --bus left move all 180deg    # every servo -> 180 degrees
    python3 HiWonder_bus_serial.py --bus 5A7B move all 750       # unique part of a serial number
    python3 HiWonder_bus_serial.py --bus left info all
    python3 HiWonder_bus_serial.py --bus left off all            # torque off
 
Positions are ticks (HX-35HM: 0..1500 = 0..360 deg) unless they end in "deg".
Options (--bus, --baud, ...) go BEFORE the command.
"""
from __future__ import annotations
 
import argparse
import sys
import time
 
import serial
from serial.tools import list_ports
 
# ---------------------------------------------------------------------------
# Bus table: fill in the serial numbers printed by `buses`.
# baud is per bus because every servo on one bus must share a baud rate.
# 115200 is what the servos answer at now; change to 1_000_000 once re-flashed.
# ids is optional; with it, "all" commands read only those IDs instead of
# scanning 0..253.
# ---------------------------------------------------------------------------
BUSES = {
    "left":  {"serial": "5C4C126738",  "baud": 115_200, "ids": [11, 12, 13, 14, 15]},
    "right": {"serial": "5C4C125142", "baud": 115_200, "ids": [21, 22, 23, 24, 25]},
    "neck":  {"serial": "5C4C127708",  "baud": 115_200, "ids": [1, 2, 3, 4]},
}
 
# Command numbers from the protocol document
MOVE_TIME_WRITE = 1
ID_WRITE = 13
ID_READ = 14
TEMP_READ = 26
VIN_READ = 27
POS_READ = 28
LOAD_OR_UNLOAD_WRITE = 31
 
BROADCAST_ID = 254
POS_MIN, POS_MAX = 0, 1500          # HX-35HM range (HX-35H: 0..1000)
TICKS_PER_DEG = POS_MAX / 360.0
MS_MAX = 30000
 
 
def checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF
 
 
# ---- finding boards by serial number ---------------------------------------
def list_buslinkers():
    """Every USB serial port, with its serial number (None if it has none)."""
    return [p for p in list_ports.comports() if p.vid is not None]
 
 
def resolve_bus(spec: str, baud_override: int | None):
    """Turn --bus into (device path, baud, known ids, label).
 
    spec can be: a name in BUSES, a full serial number, a unique part of a
    serial number, or a /dev path (escape hatch, bypasses the serial lookup).
    """
    ids = None
    baud = None
    label = spec
    serial_spec = spec
 
    if spec in BUSES:
        entry = BUSES[spec]
        serial_spec = entry["serial"]
        baud = entry.get("baud")
        ids = entry.get("ids")
        label = f"{spec} ({serial_spec})"
        if serial_spec.startswith("FILL_ME"):
            sys.exit(f"bus '{spec}' has no serial number yet: run `buses` and "
                     f"put it in BUSES at the top of this file")
 
    if serial_spec.startswith("/dev/"):
        return serial_spec, baud_override or baud or 115200, ids, label
 
    ports = list_buslinkers()
    exact = [p for p in ports if p.serial_number == serial_spec]
    partial = [p for p in ports
               if p.serial_number and serial_spec.lower() in p.serial_number.lower()]
    matches = exact or partial
    if not matches:
        have = ", ".join(f"{p.device}={p.serial_number}" for p in ports) or "none"
        sys.exit(f"no board with serial '{serial_spec}' is plugged in "
                 f"(boards found: {have})")
    if len(matches) > 1:
        have = ", ".join(f"{p.device}={p.serial_number}" for p in matches)
        sys.exit(f"'{serial_spec}' matches more than one board ({have}); "
                 f"give more of the serial number")
    port = matches[0]
    # A serial number given directly still picks up that board's BUSES settings
    for name, entry in BUSES.items():
        if entry["serial"] == port.serial_number and spec not in BUSES:
            baud = entry.get("baud")
            ids = entry.get("ids")
            label = f"{name} ({port.serial_number})"
    return port.device, baud_override or baud or 115200, ids, label
 
 
# ---- one bus ----------------------------------------------------------------
class ServoBus:
    def __init__(self, port: str, baud: int = 115200):
        # Reply of a short read at 115200 takes ~1 ms on the wire; 1 Mbps ~0.1 ms.
        # These deadlines leave margin for the servo's own response delay.
        self.reply_deadline = 0.05 if baud < 500_000 else 0.02
        self.ser = serial.Serial(port, baud, timeout=0)
 
    def close(self):
        self.ser.close()
 
    def _send(self, sid: int, cmd: int, params: bytes = b""):
        body = bytes([sid, len(params) + 3, cmd]) + params
        self.ser.reset_input_buffer()
        self.ser.write(b"\x55\x55" + body + bytes([checksum(body)]))
        self.ser.flush()
 
    def _recv(self, sid: int, cmd: int, deadline_s: float) -> bytes | None:
        """Params of the first valid reply to `cmd` from servo `sid`."""
        end = time.monotonic() + deadline_s
        buf = bytearray()
        while time.monotonic() < end:
            chunk = self.ser.read(self.ser.in_waiting or 1)
            if not chunk:
                time.sleep(0.0005)
                continue
            buf += chunk
            while len(buf) >= 6:
                if buf[0] != 0x55 or buf[1] != 0x55:
                    del buf[0]
                    continue
                frame_len = buf[3] + 3
                if len(buf) < frame_len:
                    break
                frame = bytes(buf[:frame_len])
                del buf[:frame_len]
                body, cs = frame[2:-1], frame[-1]
                if checksum(body) != cs:
                    continue
                # LEN > 3 skips an echo of our own request, if the adapter gives one
                if body[2] == cmd and body[1] > 3 and (sid == BROADCAST_ID or body[0] == sid):
                    return body[3:]
        return None
 
    def _query(self, sid: int, cmd: int, deadline_s: float | None = None) -> bytes | None:
        self._send(sid, cmd)
        return self._recv(sid, cmd, deadline_s or self.reply_deadline)
 
    # writes (no reply; sid may be BROADCAST_ID)
    def move(self, sid: int, pos: int, ms: int):
        self._send(sid, MOVE_TIME_WRITE, pos.to_bytes(2, "little") + ms.to_bytes(2, "little"))
 
    def torque(self, sid: int, on: bool):
        self._send(sid, LOAD_OR_UNLOAD_WRITE, bytes([1 if on else 0]))
 
    def set_id(self, old: int, new: int):
        self._send(old, ID_WRITE, bytes([new]))
 
    # reads
    def read_pos(self, sid: int) -> int | None:
        r = self._query(sid, POS_READ)
        return None if r is None else int.from_bytes(r[:2], "little", signed=True)
 
    def read_vin_mv(self, sid: int) -> int | None:
        r = self._query(sid, VIN_READ)
        return None if r is None else int.from_bytes(r[:2], "little")
 
    def read_temp_c(self, sid: int) -> int | None:
        r = self._query(sid, TEMP_READ)
        return None if r is None else r[0]
 
    def ping(self, sid: int) -> bool:
        return self._query(sid, ID_READ) is not None
 
    def scan(self, ids=range(0, 254), progress: bool = True) -> list[int]:
        found = []
        for i in ids:
            if progress:
                print(f"\rscanning id {i:3d}  found {found}", end="", flush=True)
            if self.ping(i):
                found.append(i)
        if progress:
            print()
        return found
 
 
# ---- argument helpers -------------------------------------------------------
def parse_target(text: str) -> int:
    """'750' -> 750 ticks; '180deg' -> 750 ticks. Refuses values out of range."""
    t = text.strip().lower()
    if t.endswith("deg"):
        pos = round(float(t[:-3]) * TICKS_PER_DEG)
    else:
        pos = int(t)
    if not POS_MIN <= pos <= POS_MAX:
        raise argparse.ArgumentTypeError(
            f"{text} -> tick {pos} is outside {POS_MIN}..{POS_MAX}")
    return pos
 
 
def parse_ms(text: str) -> int:
    ms = int(text)
    if not 0 <= ms <= MS_MAX:
        raise argparse.ArgumentTypeError(f"move time must be 0..{MS_MAX} ms")
    return ms
 
 
def parse_who(text: str):
    """'all' or a servo ID 0..253."""
    if text.lower() == "all":
        return "all"
    sid = int(text)
    if not 0 <= sid <= 253:
        raise argparse.ArgumentTypeError("servo ID must be 0..253 or 'all'")
    return sid
 
 
def ids_on_bus(bus: ServoBus, known_ids) -> list[int]:
    """IDs that answer: the configured list if there is one, else a full scan."""
    if known_ids:
        found = [i for i in known_ids if bus.ping(i)]
        missing = sorted(set(known_ids) - set(found))
        if missing:
            print(f"warning: configured IDs not answering: {missing}")
        return found
    return bus.scan()
 
 
# ---- main -------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Hiwonder bus servos, one BusLinker board picked by USB serial number")
    ap.add_argument("--bus", help="name in BUSES, serial number (or a unique part), or /dev path")
    ap.add_argument("--baud", type=int, help="override the bus's baud rate")
    sub = ap.add_subparsers(dest="cmd", required=True)
 
    sub.add_parser("buses", help="list plugged-in boards and their serial numbers")
    sub.add_parser("scan", help="find servo IDs on the bus (0..253)")
 
    s = sub.add_parser("info", help="position, voltage, temperature")
    s.add_argument("who", type=parse_who, help="servo ID or 'all'")
 
    s = sub.add_parser("move", help="move one servo or all servos on the bus")
    s.add_argument("who", type=parse_who, help="servo ID or 'all'")
    s.add_argument("pos", type=parse_target, nargs="?", default=0,
                   help="target: ticks (0..1500) or degrees with 'deg' suffix; default 0")
    s.add_argument("ms", type=parse_ms, nargs="?", default=1000,
                   help="move time in ms; default 1000")
    s.add_argument("--each", action="store_true",
                   help="with 'all': send one packet per answering servo instead of one "
                        "broadcast packet, and report which servos were commanded")
    s.add_argument("--wait", action="store_true",
                   help="wait for the move, then read back each servo's position")
 
    s = sub.add_parser("off", help="torque off (servo goes limp)")
    s.add_argument("who", type=parse_who, help="servo ID or 'all'")
 
    s = sub.add_parser("setid", help="change a servo's ID (one servo on the bus at a time)")
    s.add_argument("old", type=int)
    s.add_argument("new", type=int)
 
    a = ap.parse_args()
 
    if a.cmd == "buses":
        ports = list_buslinkers()
        if not ports:
            print("no USB serial boards found")
        named = {v["serial"]: k for k, v in BUSES.items()}
        for p in ports:
            name = named.get(p.serial_number, "-")
            print(f"{p.device:14s} serial={p.serial_number}  name={name}  "
                  f"vid:pid={p.vid:04x}:{p.pid:04x}  {p.description}")
        return
 
    if not a.bus:
        ap.error("--bus is required for this command (run `buses` to see the boards)")
 
    port, baud, known_ids, label = resolve_bus(a.bus, a.baud)
    print(f"bus {label} -> {port} @ {baud} baud")
    bus = ServoBus(port, baud)
    try:
        if a.cmd == "scan":
            found = bus.scan()
            print("servos found:", found or "none")
 
        elif a.cmd == "info":
            targets = ids_on_bus(bus, known_ids) if a.who == "all" else [a.who]
            for sid in targets:
                print(f"id={sid:3d} pos={bus.read_pos(sid)} "
                      f"vin={bus.read_vin_mv(sid)} mV temp={bus.read_temp_c(sid)} C")
 
        elif a.cmd == "move":
            deg = a.pos / TICKS_PER_DEG
            if a.who == "all" and not a.each:
                bus.move(BROADCAST_ID, a.pos, a.ms)
                print(f"broadcast: all servos -> tick {a.pos} ({deg:.1f} deg) over {a.ms} ms")
                targets = known_ids or []
            else:
                targets = ids_on_bus(bus, known_ids) if a.who == "all" else [a.who]
                for sid in targets:
                    bus.move(sid, a.pos, a.ms)
                print(f"servos {targets} -> tick {a.pos} ({deg:.1f} deg) over {a.ms} ms")
            if a.wait:
                time.sleep(a.ms / 1000 + 0.1)
                if a.who == "all" and not targets:
                    targets = bus.scan(progress=False)
                for sid in targets:
                    print(f"id={sid:3d} now at {bus.read_pos(sid)}")
 
        elif a.cmd == "off":
            if a.who == "all":
                bus.torque(BROADCAST_ID, False)
                print("broadcast: torque off for all servos")
            else:
                bus.torque(a.who, False)
 
        elif a.cmd == "setid":
            bus.set_id(a.old, a.new)
            time.sleep(0.05)
            print("now answers as ID", a.new, ":", bus.ping(a.new))
    finally:
        bus.close()
 
 
if __name__ == "__main__":
    main()
 