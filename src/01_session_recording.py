"""
01_session_recording.py
=======================
New helpers for notebook 01 (joint axis estimation, knee + hip).

Everything that already exists in ``00_sensor_connection.py`` (notebook 00) is REUSED, not
copied: scanning, UUID detection, packet decoding (including the split type-2 /
type-3 packets), the CSV header and the supported sampling rates.

What is new here
----------------
1. check_sensor_map()   -> validate the role -> sensor id assignment
2. resolve_sensors()    -> match every role to exactly one scanned sensor
3. record_session()     -> ONE continuous recording of all sensors with a
                           protocol of timed phases (sync jumps, calibration,
                           exercise ...), phase log and meta data;
                           manual=True: every phase starts and ends on a
                           trigger (repeat, skip, insert, notes: _Manual)
4. add_roles()          -> add a `role` column (pelvis, femur_R, ...) to a CSV
5. sanity_check()       -> samples, duration, rate and batch gaps per sensor
6. quick_report()       -> sanity_check + mean acceleration magnitude
7. plot_overview()      -> gyro magnitude with shaded phases + sync windows
8. load_session()       -> load a saved session (data, events, meta)

Usage in the notebook (src/ must be on sys.path; the name starts with a digit):

    import importlib
    hb = importlib.import_module("01_session_recording")
"""

import asyncio
import csv
import io
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from bleak import BleakClient

import importlib
ble = importlib.import_module("00_sensor_connection")   # the module from notebook 00 (src/ must be on sys.path)
ana = importlib.import_module("02_knee_symmetry_analysis")   # notebook 02: the same checks before the exercise
pb = importlib.import_module("pilot_blocks")                 # block prefix, discarded phases, last calibration


# ---------------------------------------------------------------------------
# 1. Sensor assignment
# ---------------------------------------------------------------------------

def check_sensor_map(sensor_map):
    """Raise a clear error if the role -> sensor id assignment is not filled in."""
    problems = [role for role, key in sensor_map.items() if not key or str(key).upper() == "XXXX"]
    if problems:
        raise ValueError(f"No sensor id set in SENSOR_MAP for: {problems}")
    keys = list(sensor_map.values())
    if len(keys) != len(set(keys)):
        raise ValueError("The same sensor id is used for several roles.")
    return True


def resolve_sensors(found, sensor_map):
    """Match every role to exactly one scanned device (substring match on the name).

    Returns a dict role -> BLEDevice. Raises RuntimeError listing all problems.
    """
    check_sensor_map(sensor_map)
    resolved, problems = {}, []
    for role, key in sensor_map.items():
        hits = [d for d in found if key in d.name]
        if len(hits) == 0:
            problems.append(f"{role}: no sensor with '{key}' in its name found")
        elif len(hits) > 1:
            problems.append(f"{role}: '{key}' is ambiguous: {[d.name for d in hits]}")
        else:
            resolved[role] = hits[0]
    addresses = [d.address for d in resolved.values()]
    if len(addresses) != len(set(addresses)):
        problems.append("the same sensor is assigned to several roles")
    if problems:
        raise RuntimeError("Sensor assignment failed:\n  " + "\n  ".join(problems))
    return resolved


def add_roles(df, sensor_map):
    """Add a `role` column (first column) based on the sensor name."""
    def role_of(name):
        for role, key in sensor_map.items():
            if key in name:
                return role
        return "unknown"
    out = df.copy()
    out["role"] = out["sensor_name"].map(role_of)
    return out[["role"] + [c for c in out.columns if c != "role"]]


# ---------------------------------------------------------------------------
# 2. Announcements (macOS sound / speech)
# ---------------------------------------------------------------------------

def announce(msg, speak_text=None, sound=True, speak=False):
    """Print a time-stamped message, optionally with a sound / spoken text (macOS)."""
    print(f"[{datetime.now():%H:%M:%S}] {msg}")
    if sys.platform != "darwin":
        return
    try:
        if sound:
            subprocess.Popen(["afplay", "/System/Library/Sounds/Ping.aiff"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if speak and speak_text:
            subprocess.Popen(["say", speak_text])
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 3. Recording session
# ---------------------------------------------------------------------------

class _Stream:
    """One connected sensor of a session. Decoding is done by sensor_connection's handler."""

    def __init__(self, role, device, ref_id, rate_hz, writer, counter):
        self.role, self.device, self.ref_id, self.rate_hz = role, device, ref_id, rate_hz
        self.writer, self.counter = writer, counter
        self.counter[device.name] = 0
        self.client = None
        self.write_uuid = self.notify_uuid = None
        self.flush = None
        self.lost_at = None
        self.packets, self.last_rx = 0, None     # BLE packets received, time.monotonic() of the last one

    @property
    def alive(self):
        return self.lost_at is None and self.client is not None and self.client.is_connected

    def _on_disconnect(self, _client):
        self.lost_at = datetime.now()

    async def connect(self, attempts=3):
        last = None
        for _ in range(attempts):
            try:
                self.client = BleakClient(self.device.address,
                                          disconnected_callback=self._on_disconnect)
                await self.client.connect()
                self.write_uuid, self.notify_uuid = ble._find_gsp_characteristics(self.client)
                return
            except Exception as e:
                last = e
                try:
                    if self.client is not None:
                        await self.client.disconnect()
                except Exception:
                    pass
                await asyncio.sleep(1.0)
        raise RuntimeError(f"{self.role} ({self.device.name}): connection failed: {last}")

    async def start(self):
        handler, self.flush = ble._make_notification_handler(
            self.device.name, self.ref_id, self.rate_hz, self.writer, self.counter)

        def counted(char, data):
            self.packets += 1
            self.last_rx = time.monotonic()
            handler(char, data)

        await self.client.start_notify(self.notify_uuid, counted)
        path = f"/Meas/IMU6/{self.rate_hz}"
        cmd = bytes([ble.CMD_SUBSCRIBE, self.ref_id]) + path.encode("ascii")
        await self.client.write_gatt_char(self.write_uuid, cmd, response=True)

    async def reconnect(self):
        """Connect and subscribe again after a lost connection (the samples so far stay in the file)."""
        if self.flush is not None:
            self.flush()
        self.flush, self.lost_at = None, None
        await self.connect()
        await self.start()

    async def stop(self):
        try:
            if self.client is not None and self.client.is_connected and self.flush is not None:
                await self.client.write_gatt_char(
                    self.write_uuid, bytes([ble.CMD_UNSUBSCRIBE, self.ref_id]), response=True)
                await self.client.stop_notify(self.notify_uuid)
        except Exception as e:
            print(f"  warning ({self.role}): {e}")
        finally:
            if self.flush is not None:
                self.flush()          # decode the last message still in the buffer
            try:
                if self.client is not None:
                    await self.client.disconnect()
            except Exception:
                pass


def check_so_far(csv_path, n_chars, events, sensor_map, rate_hz):
    """Pre-exercise checks of notebook 02 on the first ``n_chars`` of the data file (no BLE involved). With a repeated
    calibration the last attempt is checked (``pilot_blocks.last_calibration``, as in the analysis)."""
    with open(csv_path) as f:
        raw = add_roles(pd.read_csv(io.StringIO(f.read(n_chars))), sensor_map)
    return ana.pre_exercise_check(raw, pb.last_calibration(pd.DataFrame(events)), rate_hz)


FAILED_TAG = "pre-check FAILED"
RMS_ROW = "knee hinge fit rel_rms"
REL_RMS_ACT = 0.8               # pre-check display: act (re-strap, recalibrate) above this knee hinge-fit rel_rms
DISCARDED = pb.DISCARDED        # prefix of a phase that was repeated later: no analysis uses it
BLOCK_PREFIX = pb.BLOCK_PREFIX
POSE = "static_pose"


class _Clock:
    """Time of a session: the PC clock. A test replaces it to replay a recording faster than real time."""
    now = staticmethod(datetime.now)
    sleep = staticmethod(asyncio.sleep)


def precheck_display(table, rel_rms_act=REL_RMS_ACT):
    """The pre-check table as shown at the recorder. Returns (shown table, action needed?, {leg: rel_rms} or None).

    The knee hinge-fit rel_rms is shown as a value with a working range instead of the analysis gate (it has never
    passed ``GATE['max_rel_rms']`` in any recording): "in range" up to ``rel_rms_act``, "ACT" above it. Action is
    needed with rel_rms above ``rel_rms_act`` or with any other FAIL. ``rel_rms_act=None``: the table as the analysis
    gate gives it (any FAIL needs action). The analysis gate itself is not changed; ``table`` is not modified."""
    fails = table["status"].str.startswith("FAIL")
    if rel_rms_act is None or RMS_ROW not in table.index:
        return table, bool(fails.any()), None
    values = {leg: float(table.at[RMS_ROW, leg]) for leg in ("R", "L") if leg in table.columns}
    high = [leg for leg, v in values.items() if v > rel_rms_act]
    shown = table.copy()
    shown.at[RMS_ROW, "criterion"] = f"working range: act above {rel_rms_act} (analysis gate {table.at[RMS_ROW, 'criterion']})"
    shown.at[RMS_ROW, "status"] = f"ACT ({', '.join(high)})" if high else "in range"
    return shown, bool(high) or bool(fails.drop(RMS_ROW).any()), values


async def _pause_and_check(csv_file, csv_path, events, sensor_map, rate_hz, sound, speak, clock=_Clock,
                           rel_rms_act=REL_RMS_ACT, origin=None):
    """Phase ``check``: stand still while the data so far are checked (in a thread: the streams keep running).
    Returns (check table of the analysis gate, action needed?, {leg: rel_rms}); the caller decides how to go on and
    closes the phase (``events[-1]['end']``)."""
    for e in events:                                       # a repeated check: the earlier one is kept, marked
        if e["phase"] == "check":
            e["phase"] = DISCARDED + "check"
    events.append(dict(phase="check", start=clock.now().isoformat(), end=None, planned_s=0,
                       instruction="Stand still: quality check of the calibration.", **(origin or {})))
    announce("CHECK: stand still, checking the calibration ...", "check", sound, speak)
    await clock.sleep(1.5)                                     # let the last batches arrive
    csv_file.flush()
    t0 = time.monotonic()
    table, verdict = await asyncio.to_thread(check_so_far, csv_path, csv_path.stat().st_size,
                                             [dict(e) for e in events], sensor_map, rate_hz)
    if time.monotonic() - t0 > 30:
        print(f"  warning: the check took {time.monotonic() - t0:.0f} s")
    shown, act, rel_rms = precheck_display(table, rel_rms_act)
    if rel_rms is None:
        print(shown.to_string(), verdict, sep="\n\n")
    else:
        other = [c for c in table.index[table["status"].str.startswith("FAIL")] if c != RMS_ROW]
        high = [leg for leg, v in rel_rms.items() if v > rel_rms_act]
        print(shown.to_string())
        print("\nknee hinge fit rel_rms " + ", ".join(f"{leg} {v:.2f}" for leg, v in rel_rms.items()) + ": "
              + (f"ACT, above {rel_rms_act} for {', '.join(high)} (re-strap the sensors of that leg, recalibrate "
                 "with more varied movement)" if high else f"in the working range (act above {rel_rms_act})") + ".")
        print("other checks: " + (f"FAILED: {', '.join(other)}" if other else "no FAIL") + ".")
    return table, act, rel_rms


def stream_status(streams, now=None):
    """One status line: connected count and, per sensor, BLE packets received and age of the last packet."""
    now = time.monotonic() if now is None else now
    parts = []
    for s in streams:
        if not s.alive:
            lost = f" at {s.lost_at:%H:%M:%S}" if s.lost_at else ""
            parts.append(f"{s.role}: LOST{lost}")
        else:
            age = "no data" if s.last_rx is None else f"{now - s.last_rx:.1f} s"
            parts.append(f"{s.role}: {s.packets} pkts, last {age}")
    return f"{sum(s.alive for s in streams)}/{len(streams)} connected | " + " | ".join(parts)


class _StatusLine:
    """A line that updates in place: a display handle in Jupyter, a carriage return in a terminal."""

    def __init__(self):
        self.handle = None
        try:
            from IPython import get_ipython
            from IPython.display import Pretty, display
            if get_ipython() is not None and "IPKernelApp" in get_ipython().config:
                self.handle, self._pretty = display(Pretty(""), display_id=True), Pretty
        except ImportError:
            pass

    def update(self, text):
        if self.handle is not None:
            self.handle.update(self._pretty(text))
        else:
            print("\r" + text, end="", flush=True)

    def close(self):
        if self.handle is None:
            print()


class InputUnavailable(RuntimeError):
    """input() cannot be read from a worker thread in this front end."""


async def _ask(prompt):
    """input() in a worker thread, so the event loop (and with it the BLE streams and the status line) keeps
    running. If the front end does not allow input from a thread it raises ``InputUnavailable``: it never falls back
    to an input() in the event loop, which would stop the streams while it waits."""
    try:
        return await asyncio.to_thread(input, prompt)
    except Exception as e:
        raise InputUnavailable(
            f"input() does not work from a worker thread here ({type(e).__name__}: {e}). The recorder will not read "
            "input in the event loop, because that stops the BLE streams while it waits. Run the notebook in VS Code "
            "or Jupyter with a kernel that allows input, or use the timed mode with pre_check=False.") from e


STALL_S = 0.5                   # warn when a connected sensor delivers nothing, or the event loop stands, for longer


async def _watch_streams(streams, report, stall_s=STALL_S, tick_s=0.1):
    """Live warning when a connected sensor delivers nothing for more than ``stall_s`` or the event loop itself stood
    still that long (something blocked it). ``report(kind, role, seconds)`` is called when the stall is over (and
    once when it starts, with seconds None)."""
    open_, last = {}, time.monotonic()
    while True:
        await asyncio.sleep(tick_s)
        now = time.monotonic()
        if now - last - tick_s > stall_s:
            report("event_loop_stalled", None, now - last - tick_s)
        last = now
        for s in streams:
            late = s.alive and s.last_rx is not None and now - s.last_rx > stall_s
            if late and s.role not in open_:
                open_[s.role] = s.last_rx
                report("stream_stalled", s.role, None)
            elif not late and s.role in open_:
                t0 = open_.pop(s.role)
                if s.alive:
                    report("stream_stalled", s.role, (s.last_rx or now) - t0)


async def wait_for_approval(streams, sound=True, speak=False, refresh_s=1.0, ask=_ask, label=None):
    """Pre-roll: the sensors stream (and stay awake) while they are mounted; the protocol starts only after an
    explicit approval, without timeout. A sensor that drops is shown in the status line; with fewer than all
    sensors the protocol cannot start: wait (reconnect) or abort. ``label``: shown in the prompt (manual mode: the
    subject and its first Vicon file). Returns True = start, False = abort."""
    announce(f"PRE-ROLL: {len(streams)} sensors streaming. Mount them, then approve to start the protocol.",
             "sensors connected", sound, speak)
    line = _StatusLine()

    async def refresh():
        while True:
            line.update(stream_status(streams))
            await asyncio.sleep(refresh_s)

    task = asyncio.create_task(refresh())
    try:
        while True:
            answer = (await ask(f"Enter = start the protocol{f' ({label})' if label else ''}, a = abort: ")).strip().lower()
            if answer.startswith("a"):
                return False
            lost = [s for s in streams if not s.alive]
            if not lost:
                return True
            print(f"Cannot start with {len(streams) - len(lost)}/{len(streams)} sensors: "
                  f"{', '.join(s.role for s in lost)} lost.")
            if (await ask("w = wait (reconnect), a = abort [w/a]: ")).strip().lower().startswith("a"):
                return False
            for s in lost:
                try:
                    await s.reconnect()
                    print(f"  {s.role} reconnected")
                except Exception as e:
                    print(f"  {s.role}: {e}")
    finally:
        task.cancel()
        line.update(stream_status(streams))
        line.close()


# ---------------------------------------------------------------------------
# 3b. Manual mode: every phase starts and ends on a trigger
# ---------------------------------------------------------------------------

MANUAL_HELP = ("Enter = start the next phase | s = skip it | r [name] = repeat a phase (the earlier attempt becomes "
               f"{DISCARDED}<name>) | l <label> = insert an unplanned phase | c = repeat the calibration | "
               "n <text> = note | v <nr> = Vicon attempt number of the next (or running) phase | "
               "w = reconnect lost sensors now | q = go to the end jumps | abort = stop and save now")

_VICON_ATTEMPT = re.compile(r"^(.*)_(\d+)$")


def vicon_split(name):
    """'Sub1_PelvicDrop_01' -> ('Sub1_PelvicDrop', 1, 2): base, attempt number, digits of the suffix. A name without
    a numeric suffix is attempt 1 (suffix of 2 digits from attempt 2 on)."""
    m = _VICON_ATTEMPT.match(name)
    return (m[1], int(m[2]), len(m[2])) if m else (name, 1, 0)


def vicon_attempt(name, attempt):
    """The Vicon file name of ``attempt``, numbered as the lab does: 'Sub1_PelvicDrop_01', 2 -> 'Sub1_PelvicDrop_02'."""
    base, _, width = vicon_split(name)
    if width == 0 and attempt == 1:
        return name
    return f"{base}_{attempt:0{max(width, 2)}d}"


def vicon_attempts(events):
    """Per phase with a Vicon file: every attempt in recording order (file, start, end, discarded) and the one that
    counts (the attempt that is not discarded, i.e. the last; None if all were discarded). The numbers follow the
    recorder's repeats (and ``v``): the later loader must not rely on them alone (order of the blocks, curves)."""
    out = {}
    for e in events:
        if not e.get("vicon_file"):
            continue
        phase, discarded = e["phase"].removeprefix(DISCARDED), e["phase"].startswith(DISCARDED)
        a = out.setdefault(phase, dict(files=[], counts=None))
        a["files"].append(dict(file=e["vicon_file"], start=e["start"], end=e["end"], discarded=discarded))
        if not discarded:
            a["counts"] = e["vicon_file"]
    return out


def subject_banner(subject, phases):
    """Subject, its first Vicon file name and that of the first block, printed before a session so that a wrong
    SUBJECT is hard to miss (the first block as well: the lab's static file of subject 2 is named Sub1_...)."""
    files = [(p[0], p[3]) for p in phases if len(p) > 3 and p[3]]
    first = files[0][1] if files else None
    block = next((f for n, f in files if n.startswith(BLOCK_PREFIX)), None)
    bar = "=" * 78
    return (f"{bar}\n  SUBJECT: {subject}   |   first Vicon file: {first}"
            + (f"   |   first block: {block}" if block and block != first else "") + f"\n{bar}")


def plan_item(phase, origin="planned"):
    """(name, duration_s, instruction[, vicon_file]) of ``PHASES`` as a dict."""
    name, dur, instr, *rest = phase
    return dict(name=name, hint_s=dur, instruction=instr, vicon_file=rest[0] if rest else None, origin=origin)


class _Manual:
    """Manual advance of ``record_session``: runs the planned phases on triggers read with ``ask`` (never blocking
    the event loop), keeps ``events`` as it happened and an action log (``actions``: skips, repeats, inserted phases,
    recalibrations, notes, each with its time).

    Every planned phase (also a planned ``static_pose``) starts and ends on Enter; the planned duration is only a
    hint. The only timed phases are the recorder's own standing poses of ``pose_s`` (``static_pose_<n>``, origin
    ``auto_pose``): before every ``sit_to_stand*`` phase and before ``sync_end`` (not if a pose ended less than
    ``POSE_FRESH_S`` ago), and right after ``swing_left`` (the pose the pre-check and the analysis need after the
    calibration; not if the next planned phase is a standing pose).

    Vicon files: every attempt of a phase gets the next number (``_01``, ``_02``, ... as the lab does), also when
    ``c`` plans the calibration and blocks again; ``v <nr>`` sets the number of the next (or running) phase."""
    POSE_FRESH_S = 10.0

    def __init__(self, phases, events, clock, ask, wait, check, sound=True, speak=False, pose_s=5.0, countdown_s=0.0,
                 reconnect=None):
        self.reconnect = reconnect          # coroutine function: try to reconnect the lost sensors now (command w)
        self.plan = [plan_item(p) for p in phases]
        self.events, self.clock, self.ask, self.wait, self.check = events, clock, ask, wait, check
        self.sound, self.speak, self.pose_s, self.countdown_s = sound, speak, pose_s, countdown_s
        self.i, self.queue, self.actions = 0, [], []
        self.current, self.aborted, self.tag, self.idle_since = None, False, "", clock.now()
        self.vicon_next, self.vicon_set = {}, None     # base -> next attempt number; (phase, number) set with v

    # ------------------------------------------------------------ small helpers
    def log(self, action, time=None, **detail):
        """``time``: ISO time stamp of the action (default: now)."""
        self.actions.append(dict(time=time or self.clock.now().isoformat(), action=action, **detail))

    def next_item(self):
        return self.queue[0] if self.queue else self.plan[self.i] if self.i < len(self.plan) else None

    def live(self):
        """The events that count (not discarded), in recording order."""
        return [e for e in self.events if not e["phase"].startswith(DISCARDED)]

    def pose_name(self):
        """static_pose_<n>, n above every pose number planned or recorded so far."""
        names = [p["name"] for p in self.plan] + [e["phase"].removeprefix(DISCARDED) for e in self.events]
        used = [1 if n == POSE else int(n[len(POSE) + 1:]) for n in names
                if n == POSE or (n.startswith(POSE + "_") and n[len(POSE) + 1:].isdigit())]
        return f"{POSE}_{max(used, default=1) + 1}" if used else POSE

    def unique(self, name):
        taken = {e["phase"] for e in self.events} | {p["name"] for p in self.plan[self.i:]} | {q["name"] for q in self.queue}
        if name not in taken:
            return name
        return next(f"{name}_{k}" for k in range(2, 1000) if f"{name}_{k}" not in taken)

    def status(self):
        """Current phase, elapsed time and instruction (or what comes next) for the status line."""
        now = self.clock.now()
        if self.current is not None:
            e = self.current
            el = (now - datetime.fromisoformat(e["start"])).total_seconds()
            hint = f" of about {e['hint_s']:g} s" if e.get("hint_s") else ""
            vicon = f" | Vicon {e['vicon_file']}" if e.get("vicon_file") else ""
            return f"{self.tag}PHASE {e['phase']} | {el:4.0f} s{hint}{vicon} | {e['instruction']}"
        nxt = self.next_item()
        idle = (now - self.idle_since).total_seconds()
        vicon = f" (Vicon {self.vicon_name(nxt)})" if nxt and nxt.get("vicon_file") else ""
        return (f"{self.tag}between phases, {idle:4.0f} s | next: {nxt['name']}{vicon} | {nxt['instruction']}" if nxt
                else f"{self.tag}between phases, {idle:4.0f} s | plan complete")

    def vicon_name(self, item):
        """The Vicon file the next attempt of ``item`` gets (None without one)."""
        if not item.get("vicon_file"):
            return None
        base, first, _ = vicon_split(item["vicon_file"])
        if self.vicon_set and self.vicon_set[0] == item["name"]:
            return vicon_attempt(item["vicon_file"], self.vicon_set[1])
        return vicon_attempt(item["vicon_file"], self.vicon_next.get(base, first))

    # ------------------------------------------------------------ one phase
    def _open(self, item, name=None, planned_s=0):
        vicon = self.vicon_name(item)
        if vicon:
            self.vicon_next[vicon_split(vicon)[0]] = vicon_split(vicon)[1] + 1
            self.vicon_set = None
        e = dict(phase=name or item["name"], start=self.clock.now().isoformat(), end=None, planned_s=planned_s,
                 instruction=item["instruction"], origin=item["origin"], vicon_file=vicon)
        self.events.append(e)
        self.current = {**e, "hint_s": item.get("hint_s")}
        return e

    def _close(self, e):
        e["end"] = self.clock.now().isoformat()
        self.current, self.idle_since = None, self.clock.now()

    async def _timed(self, item, name=None, seconds=None):
        seconds = self.pose_s if seconds is None else seconds
        e = self._open(item, name, planned_s=seconds)
        announce(f"{self.tag}PHASE {e['phase']} ({seconds:g} s): {item['instruction']}",
                 e["phase"].replace("_", " "), self.sound, self.speak)
        await self.wait(seconds)
        self._close(e)

    def note(self, text):
        """A note never changes the phase: it only goes into the action log."""
        text = text.strip()
        if not text:
            print("  empty note, nothing stored (n <text>)")
            return
        self.log("note", text=text, phase=self.current["phase"] if self.current else None)
        print(f"  note stored: {text}")

    def set_vicon(self, arg):
        """v <nr>: the Vicon attempt number of the running phase (renamed now) or else of the next phase (used when it
        starts). Logged; the numbering goes on from there."""
        if not arg.isdigit() or int(arg) < 1:
            print("  v <nr>: the Vicon attempt number, e.g. v 3")
            return
        n = int(arg)
        if self.current is not None:
            e = next(x for x in reversed(self.events) if x["end"] is None)
            if not e.get("vicon_file"):
                print(f"  {e['phase']} has no Vicon file")
                return
            old, e["vicon_file"] = e["vicon_file"], vicon_attempt(e["vicon_file"], n)
            self.current["vicon_file"] = e["vicon_file"]
            self.vicon_next[vicon_split(old)[0]] = n + 1
            self.log("vicon_attempt", phase=e["phase"], old=old, new=e["vicon_file"], running=True)
            print(f"  {e['phase']}: Vicon file {old} -> {e['vicon_file']}")
            return
        nxt = self.next_item()
        if not nxt or not nxt.get("vicon_file"):
            print(f"  the next phase{' ' + nxt['name'] if nxt else ''} has no Vicon file")
            return
        old = self.vicon_name(nxt)
        self.vicon_set = (nxt["name"], n)
        self.log("vicon_attempt", phase=nxt["name"], old=old, new=self.vicon_name(nxt), running=False)
        print(f"  next phase {nxt['name']}: Vicon file {self.vicon_name(nxt)} (was {old})")

    @staticmethod
    def _split(answer):
        word, _, arg = answer.strip().partition(" ")
        return word.lower().rstrip(":"), arg.strip()

    async def run(self, item):
        """Run one phase: optional countdown, the standing pose it needs, then the phase until Enter (the automatic
        poses are timed)."""
        self.queue.pop(0) if self.queue else setattr(self, "i", self.i + 1)
        name = item["name"]
        if self.countdown_s > 0:
            announce(f"{self.tag}{name}: starts in {self.countdown_s:g} s, get into position.", None, self.sound, False)
            await self.wait(self.countdown_s)
        if name.startswith(BLOCK_PREFIX) or name == "sync_end":
            last = self.events[-1] if self.events else None      # the pose must be the very last thing recorded
            fresh = last is not None and last["end"] and last["phase"].startswith(POSE) and \
                (self.clock.now() - datetime.fromisoformat(last["end"])).total_seconds() < self.POSE_FRESH_S
            if not fresh:
                await self._timed(dict(instruction="Stand upright and still.", origin="auto_pose", hint_s=self.pose_s),
                                  name=self.pose_name())
        e = self._open(item)
        vicon = f" [Vicon {e['vicon_file']}]" if e.get("vicon_file") else ""
        announce(f"{self.tag}PHASE {name}{vicon} (until Enter): {item['instruction']}", name.replace("_", " "),
                 self.sound, self.speak)
        while True:
            word, arg = self._split(await self.ask(f"Enter = END {name} | n <text> = note | v <nr> = Vicon attempt | "
                                                   "w = reconnect: "))
            if not word and not arg:
                break
            if word == "n":
                self.note(arg)
            elif word == "v":
                self.set_vicon(arg)
            elif word == "w" and not arg and self.reconnect:
                await self.reconnect()
            else:
                print(f"  '{word}' ignored: {name} is running. Enter = end it, n <text> = note, v <nr> = Vicon "
                      "attempt, w = reconnect.")
        self._close(e)
        announce(f"{self.tag}END of {name} ({(datetime.fromisoformat(e['end']) - datetime.fromisoformat(e['start'])).total_seconds():.0f} s).",
                 None, self.sound, False)
        nxt = self.next_item()
        if name == "swing_left" and not (nxt and nxt["name"].startswith(POSE)):
            await self._timed(dict(instruction="Stand upright and still.", origin="auto_pose", hint_s=self.pose_s),
                              name=self.pose_name())
        if await self.check(self) is False:
            self.aborted = True

    # ------------------------------------------------------------ commands between phases
    def skip(self):
        item = self.next_item()
        if item is None:
            print("  nothing to skip")
            return
        self.queue.pop(0) if self.queue else setattr(self, "i", self.i + 1)
        self.log("skip", phase=item["name"], origin=item["origin"])
        print(f"  skipped: {item['name']}")

    def repeat(self, name=""):
        """Queue a recorded phase again as the next one; its earlier attempt is renamed ``discarded_<name>``."""
        done = [e for e in self.live() if e["end"] and e["phase"] not in ("pre_roll", "check")
                and (e["phase"] == name if name else e.get("origin") != "auto_pose")]
        if not done:
            print(f"  nothing to repeat{f' with the name {name!r}' if name else ''}; recorded: "
                  f"{[e['phase'] for e in self.live()]}")
            return
        e = done[-1]
        item = dict(name=e["phase"], instruction=e["instruction"], vicon_file=e.get("vicon_file"), origin="repeat",
                    hint_s=next((p["hint_s"] for p in self.plan if p["name"] == e["phase"]), None))
        e["phase"] = DISCARDED + e["phase"]
        self.queue.insert(0, item)
        self.log("repeat", phase=item["name"], discarded=e["phase"], discarded_start=e["start"])
        print(f"  {item['name']} is next again; the earlier attempt is kept as {e['phase']}")

    def insert(self, label):
        """Queue an unplanned phase (label as typed) as the next one; a planned phase of that name is moved forward."""
        name = "_".join(label.split())
        if not name:
            print("  l <label>: type a label, e.g. l sit_to_stand_valgus_L_slow")
            return
        for k in range(self.i, len(self.plan)):
            if self.plan[k]["name"] == name:
                self.queue.insert(0, self.plan.pop(k))
                self.log("moved_forward", phase=name)
                print(f"  planned phase {name} moved forward: it is next")
                return
        item = dict(name=self.unique(name), hint_s=None, instruction="(unplanned phase)", vicon_file=None, origin="inserted")
        self.queue.insert(0, item)
        self.log("insert", phase=item["name"], typed=label)
        kind = "analysed as a sit-to-stand block" if item["name"].startswith(BLOCK_PREFIX) else \
            f"recorded, not analysed (no '{BLOCK_PREFIX}' prefix)"
        print(f"  unplanned phase {item['name']} is next ({kind})")

    async def recalibrate(self, confirm=True):
        """Go back to the planned ``static_pose``: the whole calibration group is recorded again. Everything recorded
        since the last ``static_pose`` (calibration, poses, check, and blocks if there are any) becomes ``discarded_*``
        and is planned again; the new ``static_pose`` is the zero reference."""
        start = next((k for k, p in enumerate(self.plan) if p["name"] == POSE), None)
        first = next((k for k in range(len(self.events) - 1, -1, -1) if self.events[k]["phase"] == POSE), None)
        if start is None or first is None:
            print(f"  no calibration to repeat (needs a planned and a recorded phase '{POSE}')")
            return False
        old = [e for e in self.events[first:] if not e["phase"].startswith((DISCARDED, "sync", "pre_roll"))]
        blocks = [e["phase"] for e in old if e["phase"].startswith(BLOCK_PREFIX)]
        if blocks and confirm:
            answer = await self.ask(f"{len(blocks)} block(s) recorded with this calibration will be discarded and "
                                    f"planned again: {blocks}. Type yes to recalibrate: ")
            if answer.strip().lower() != "yes":
                print("  calibration kept")
                return False
        for e in old:
            e["phase"] = DISCARDED + e["phase"]
        self.i, self.queue = start, []
        self.log("recalibrate", discarded=[e["phase"] for e in old])
        print(f"  calibration is repeated from '{POSE}'; {len(old)} phase(s) kept as {DISCARDED}*")
        return True

    def finish(self):
        """Skip the rest of the plan up to ``sync_end``. Returns False if there are no end jumps left to do."""
        end = next((k for k in range(self.i, len(self.plan)) if self.plan[k]["name"] == "sync_end"), None)
        skipped = [q["name"] for q in self.queue] + [p["name"] for p in self.plan[self.i:end]]
        self.log("finish", skipped=skipped)
        self.queue, self.i = [], len(self.plan) if end is None else end
        if skipped:
            print(f"  skipped: {skipped}")
        return end is not None

    async def loop(self):
        print(MANUAL_HELP)
        while not self.aborted:
            nxt = self.next_item()
            prompt = (f"Enter = START {nxt['name']} | s r l c n v w q (? = help): " if nxt
                      else "Plan complete. Enter = save | r [name] = repeat | l <label> = insert | n <text> = note: ")
            answer = await self.ask(prompt)
            word, arg = self._split(answer)
            if not word and not arg:
                if nxt is None:
                    break
                await self.run(nxt)
                if nxt["name"] == "sync_end":
                    break
            elif word == "n":
                self.note(arg)
            elif word == "s" and not arg:
                self.skip()
            elif word == "r":
                self.repeat(arg)
            elif word == "l":
                self.insert(arg)
            elif word == "c" and not arg:
                await self.recalibrate()
            elif word == "v":
                self.set_vicon(arg)
            elif word == "w" and not arg and self.reconnect:
                await self.reconnect()
            elif word == "q" and not arg:
                if not self.finish():
                    break
            elif word == "abort" and not arg:
                self.log("abort")
                self.aborted = True
            else:
                print(f"  '{answer.strip()}' not understood, nothing changed.\n  {MANUAL_HELP}")


async def record_session(sensor_map, phases, sampling_rate_hz=104, prep_s=10,
                         subject="subject01", output_dir="data/raw",
                         sound=True, speak=False, pre_check=True, wait_for_start=False, continue_on_fail=False,
                         manual=False, countdown_s=0.0, pose_s=5.0, rel_rms_act=REL_RMS_ACT,
                         ask=_ask, clock=_Clock, streams=None):
    """Record all sensors of `sensor_map` in ONE continuous session with timed phases.

    Parameters
    ----------
    sensor_map : dict   role -> (part of the) sensor name, e.g. {"pelvis": "1084", ...}
    phases : list of (name, duration_s, instruction) or (name, duration_s, instruction, vicon_file)
    sampling_rate_hz : int, one of ble.SUPPORTED_RATES_HZ
    prep_s : float, time between stream start and the first phase
    subject : str, used in the file names
    output_dir : folder (created if missing)

    Files written to output_dir (stem = session_<date>_<time>_<subject>):
        <stem>.csv         data: role, sensor_name, pc_timestamp, sensor_timestamp_ms, acc_*, gyro_*
        <stem>_events.csv  start / end time (PC clock) of every phase
        <stem>_meta.json   settings, sensor assignment, skipped messages, lost connections

    Interrupting the cell (Stop button) ends the session early; data recorded so far is saved.

    wait_for_start: after all sensors stream, wait for an explicit approval before ``prep_s`` and the phases
    (``wait_for_approval``): the sensors keep streaming meanwhile, so they do not go to sleep. These samples stay in
    the data file; the phase ``pre_roll`` in ``_events.csv`` and ``pre_roll`` in the meta file mark them, and
    notebook 02 drops them on loading (time zero = first sample after the approval).

    pre_check: after the standing pose that follows ``calib_left``, pause (phase ``check``) and run the pre-exercise
    checks of notebook 02 on the data so far. If action is needed (``precheck_display``: a FAIL, or the knee rel_rms
    above ``rel_rms_act``) it asks "stop or continue"; stop ends the session and marks it ``aborted`` in the meta
    file (start a NEW session then, nothing of it is reused). ``rel_rms_act=None``: rel_rms judged by the analysis
    gate, as before. The meta file always stores the status of the analysis gate (``pre_check``).

    continue_on_fail: after a FAILED pre-check, continue without asking (default False: ask, Enter = stop). A session
    that continues after a FAIL (with this flag or by answering "c") has ``pre_check_failed: true`` in the meta file,
    and every later announcement and the overview plot title carry "pre-check FAILED".

    manual: False (default) = timed phases as above. True = every phase starts and ends on a trigger (``_Manual``;
    ``prep_s`` is not used): Enter starts the next planned phase and ends the running one; between phases
    ``s`` skips, ``r [name]`` repeats (the earlier attempt becomes ``discarded_<name>``), ``l <label>`` inserts an
    unplanned phase, ``c`` repeats the whole calibration (also offered after a pre-check that needs action),
    ``n <text>`` stores a note (any time, never changes the phase), ``q`` goes to the end jumps. Planned standing
    poses end on Enter as well; the recorder's own poses are timed (``pose_s``): one before every ``sit_to_stand*``
    phase and before ``sync_end``, and one right after ``swing_left`` (then the pre-check). ``v <nr>`` sets the Vicon
    attempt number; every repeat (``r``, ``c``) gets the next number. The subject and its first Vicon file are
    printed before the scan and shown in the pre-roll prompt.
    ``countdown_s``: wait after a start trigger (operator = subject). The events file holds what happened (real
    start / end, ``origin``, ``vicon_file`` = the attempt's file name); the meta file holds the plan (``phases``),
    ``vicon_files`` (as planned), ``vicon_attempts`` (per phase: every attempt and the one that counts, the last),
    the recorded phases (``recorded``) and the action log (``actions``).

    Lost connection in manual mode: the sensor is reconnected in the background (a try every few seconds, ``w`` =
    try now) while the others keep recording; the status line shows it, and loss and return go with their times into
    the action log and ``connection_events`` of the meta file. The samples of the outage are missing: the analysis
    marks that gap invalid like any other gap. A stream that delivers nothing for more than ``STALL_S`` (or a blocked
    event loop) is warned about live and listed in ``stream_stalls`` (both modes).

    Input: every question is read in a worker thread (``_ask``). If the front end does not allow that, the session
    stops with a message before any phase starts (manual mode asks for one Enter as a test) instead of blocking.

    ask / clock / streams: for tests (answers, time source, stream objects instead of the BLE scan).

    Returns (df, events_df, stem).
    """
    if sampling_rate_hz not in ble.SUPPORTED_RATES_HZ:
        raise ValueError(f"Sampling rate {sampling_rate_hz} Hz not supported. "
                         f"Choose one of {ble.SUPPORTED_RATES_HZ}")
    check_sensor_map(sensor_map)

    if manual:
        print(subject_banner(subject, phases))
    devices = None
    if streams is None:
        found = await ble.scan_for_movesense()
        devices = resolve_sensors(found, sensor_map)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"session_{datetime.now():%Y%m%d_%H%M%S}_{subject}"
    csv_path = output_dir / f"{stem}.csv"

    events, warned, counter = [], set(), {}
    check_table, aborted, tag, rel_rms, n_checks, session, check_act = None, False, "", None, 0, None, False
    make_streams, streams = streams, []
    connection_events, stalls, busy, input_error = [], [], set(), None

    def log_action(action, **detail):
        if session is not None:
            session.log(action, **detail)

    def on_stall(kind, role, seconds):
        who = "event loop" if role is None else role
        if seconds is None:
            print(f"\n  !! STREAM STALLED: {who} has delivered nothing for more than {STALL_S} s")
            return
        stalls.append(dict(time=clock.now().isoformat(), kind=kind, role=role, seconds=round(seconds, 2)))
        log_action(kind, role=role, seconds=round(seconds, 2))
        print(f"\n  !! {who}: stalled {seconds:.1f} s" + (" (the event loop was blocked)" if role is None else " (data again)"))

    async def reconnect_one(s, by):
        """One try to bring a lost sensor back; the loss is logged at the first try, the return when it works."""
        if s.alive or s.role in busy:
            return s.alive
        busy.add(s.role)
        try:
            ev = next((e for e in connection_events if e["role"] == s.role and e["back"] is None), None)
            if ev is None:
                ev = dict(role=s.role, lost=clock.now().isoformat(), back=None, tries=0,
                          phase=session.current["phase"] if session and session.current else None)
                connection_events.append(ev)
                log_action("connection_lost", time=ev["lost"], role=s.role, phase=ev["phase"])
            ev["tries"] += 1
            try:
                await s.reconnect()
            except Exception as e:
                ev["last_error"] = str(e)
                return False
            ev["back"] = clock.now().isoformat()
            warned.discard(s.role)
            down = (datetime.fromisoformat(ev["back"]) - datetime.fromisoformat(ev["lost"])).total_seconds()
            log_action("connection_back", time=ev["back"], role=s.role, down_s=round(down, 1), tries=ev["tries"], by=by)
            print(f"\n  {s.role} RECONNECTED after {down:.1f} s ({ev['tries']} tries, {by}); its samples of that time are "
                  "missing (the analysis marks the gap invalid)")
            return True
        finally:
            busy.discard(s.role)

    async def reconnect_now():
        lost = [s for s in streams if not s.alive]
        if not lost:
            print("  all sensors are connected")
        for s in lost:
            if s.role in busy:
                print(f"  {s.role}: a reconnect is running")
            elif not await reconnect_one(s, "by hand"):
                print(f"  {s.role}: not reconnected ({connection_events[-1].get('last_error', 'no answer')}); the "
                      "background keeps trying")

    async def auto_reconnect(every_s=3.0):
        while True:
            for s in streams:
                if not s.alive:
                    await reconnect_one(s, "automatic")
            await asyncio.sleep(every_s if any(not s.alive for s in streams) else 0.5)

    def connection_line():
        lost = [s.role for s in streams if not s.alive]
        tries = {e["role"]: e["tries"] for e in connection_events if e["back"] is None}
        return "" if not lost else "!! LOST: " + ", ".join(
            f"{r} (reconnecting, {tries.get(r, 0)} tries)" for r in lost) + " !! "

    def warn_lost():
        for s in streams:
            if s.lost_at is not None and s.role not in warned:
                warned.add(s.role)
                print(f"  !! CONNECTION LOST: {s.role} at {s.lost_at:%H:%M:%S}")

    async def wait(seconds):
        end = clock.now() + timedelta(seconds=seconds)
        while clock.now() < end:
            warn_lost()
            await clock.sleep(min(0.5, max(0.0, (end - clock.now()).total_seconds())))

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(ble.CSV_HEADER)
        streams = make_streams(sampling_rate_hz, writer, counter) if make_streams else \
            [_Stream(role, dev, i + 1, sampling_rate_hz, writer, counter) for i, (role, dev) in enumerate(devices.items())]

        async def manual_check(m):
            """After the pose that follows the last ``calib_left``: the pre-check, once per calibration. Returns False
            to stop the session."""
            live = m.live()
            calib = max((k for k, e in enumerate(live) if e["phase"] == "calib_left"), default=None)
            if not pre_check or calib is None or not live[-1]["phase"].startswith(POSE) \
                    or any(e["phase"] == "check" for e in live[calib:]):
                return True
            m.current = dict(phase="check", start=clock.now().isoformat(), hint_s=None,
                             instruction="Stand still: quality check of the calibration.")   # status line, notes
            try:
                return await checked(m)
            finally:
                m.current, m.idle_since = None, clock.now()

        async def checked(m):
            nonlocal check_table, rel_rms, n_checks, check_act
            check_table, act, rel_rms = await _pause_and_check(f, csv_path, events, sensor_map, sampling_rate_hz, sound,
                                                               speak, clock, rel_rms_act, dict(origin="check", vicon_file=None))
            n_checks += 1
            check_act = act
            m.tag, go_on = "", True
            while act and not continue_on_fail:
                word, arg = m._split(await ask("Action needed. c = repeat the calibration | Enter = continue anyway "
                                               f"(marked '{FAILED_TAG}') | abort = stop and save | n <text> = note: "))
                if word == "n":
                    m.note(arg)
                    continue
                if word == "c" and not arg:
                    events[-1]["end"] = clock.now().isoformat()
                    if await m.recalibrate(confirm=False):
                        return True
                elif word == "abort" and not arg:
                    m.log("abort", after="pre-check")
                    go_on = False
                elif word or arg:
                    print(f"  '{word}' not understood")
                    continue
                break
            if act and go_on:
                m.tag = f"[{FAILED_TAG}] "
                if continue_on_fail:
                    print(f"Action needed: continuing anyway (continue_on_fail=True); the session is marked '{FAILED_TAG}'.")
            events[-1]["end"] = clock.now().isoformat()
            return go_on

        try:
            print("Connecting:", ", ".join(f"{s.role}={s.device.name}" for s in streams))
            results = await asyncio.gather(*[s.connect() for s in streams], return_exceptions=True)
            errors = [str(r) for r in results if isinstance(r, Exception)]
            if errors:
                raise RuntimeError("Could not connect all sensors:\n  " + "\n  ".join(errors))

            await asyncio.gather(*[s.start() for s in streams])
            watch = asyncio.create_task(_watch_streams(streams, on_stall))
            start = True
            if wait_for_start:
                events.append(dict(phase="pre_roll", start=clock.now().isoformat(), end=None, planned_s=0,
                                   instruction="Sensors stream while they are mounted; waiting for the approval."))
                label = subject_banner(subject, phases).split("\n")[1].strip().replace("   |   ", ", ") if manual else None
                start = await wait_for_approval(streams, sound, speak, ask=ask, label=label)
                events[-1]["end"] = clock.now().isoformat()
                if not start:
                    aborted = True
                    announce("Session ABORTED before the protocol.", "aborted", sound, speak)
            if start and manual:
                session = _Manual(phases, events, clock, ask, wait, manual_check, sound, speak, pose_s, countdown_s,
                                  reconnect=reconnect_now)
                if not wait_for_start:      # (the pre-roll approval was already read this way)
                    await ask("Input test, before any phase: press Enter here to confirm that this box works: ")
                announce("Recording started. Manual mode: every phase starts and ends on Enter.", "Recording started",
                         sound, speak)
                line = _StatusLine()

                async def refresh():
                    while True:
                        warn_lost()
                        line.update(f"{connection_line()}{session.status()} || {stream_status(streams)}")
                        await asyncio.sleep(1.0)

                tasks = [asyncio.create_task(refresh()), asyncio.create_task(auto_reconnect())]
                try:
                    await session.loop()
                finally:
                    for task in tasks:
                        task.cancel()
                    line.close()
                aborted, tag = session.aborted, session.tag
                if aborted:
                    announce("Session ABORTED: saving the data recorded so far.", "aborted", sound, speak)
            elif start:
                announce(f"Recording started. Get into position ({prep_s} s).", "Recording started",
                         sound, speak)
                await wait(prep_s)
            for name, dur, instr, *_ in (phases if start and not manual else []):
                events.append(dict(phase=name, start=clock.now().isoformat(), end=None,
                                   planned_s=dur, instruction=instr))
                announce(f"{tag}PHASE {name} ({dur} s): {instr}", name.replace("_", " "), sound, speak)
                await wait(dur)
                events[-1]["end"] = clock.now().isoformat()
                after_calib = any(e["phase"] == "calib_left" for e in events[:-1])
                if pre_check and check_table is None and name.startswith("static_pose") and after_calib:
                    check_table, act, rel_rms = await _pause_and_check(f, csv_path, events, sensor_map,
                                                                       sampling_rate_hz, sound, speak, clock, rel_rms_act)
                    n_checks += 1
                    check_act = act
                    if act and continue_on_fail:
                        print(f"Checks FAILED: continuing anyway (continue_on_fail=True); the session is marked '{FAILED_TAG}'.")
                    go_on = not act or continue_on_fail or \
                        (await ask("Checks FAILED. Stop or continue anyway? [S/c] ")).strip().lower().startswith("c")
                    events[-1]["end"] = clock.now().isoformat()
                    if go_on and act:
                        tag = f"[{FAILED_TAG}] "
                    if not go_on:
                        aborted = True
                        announce("Session ABORTED. Fix the sensors and start a NEW session.", "aborted", sound, speak)
                        break
            announce(f"{tag}Done. Saving.", "Done", sound, speak)
        except InputUnavailable as e:
            aborted, input_error = True, str(e)
            print(f"\nSTOPPED, no phase is running: {e}\nSaving what was recorded so far (marked aborted).")
        except (KeyboardInterrupt, asyncio.CancelledError):
            print("Interrupted: saving the data recorded so far.")
        finally:
            if "watch" in locals():
                watch.cancel()
            await asyncio.gather(*[s.stop() for s in streams], return_exceptions=True)
            if events and events[-1]["end"] is None:
                events[-1]["end"] = clock.now().isoformat()

    # ---- post-processing (file is closed now): add role column, sort, save
    df = pd.read_csv(csv_path)
    if df.empty:
        csv_path.unlink()
        print("No data recorded, nothing saved.")
        return df, pd.DataFrame(events), stem

    df = add_roles(df, sensor_map).sort_values(["role", "sensor_timestamp_ms"], kind="stable")
    df.to_csv(csv_path, index=False)
    ev = pd.DataFrame(events)
    ev.to_csv(output_dir / f"{stem}_events.csv", index=False)
    meta = dict(subject=subject, sampling_rate_hz=sampling_rate_hz, prep_s=prep_s,
                sensor_map={s.role: s.device.name for s in streams},
                sensor_addresses={s.role: s.device.address for s in streams},
                skipped_messages=counter.get("_skipped_messages", 0),
                connection_lost={s.role: (s.lost_at.isoformat() if s.lost_at else None)
                                 for s in streams},
                phases=phases, aborted=aborted,
                pre_roll=next(({k: e[k] for k in ("start", "end")} for e in events if e["phase"] == "pre_roll"), None),
                pre_check=None if check_table is None else check_table["status"].to_dict(),
                pre_check_failed=None if check_table is None else bool(check_act),
                pre_check_rel_rms=None if rel_rms is None else dict(rel_rms, act_above=rel_rms_act, checks=n_checks),
                connection_events=connection_events, stream_stalls=stalls)
    if input_error:
        meta["input_error"] = input_error
    if manual:
        meta.update(manual=True, countdown_s=countdown_s, pose_s=pose_s,
                    vicon_files={p[0]: p[3] for p in phases if len(p) > 3 and p[3]},
                    vicon_attempts=vicon_attempts(events),
                    recorded=[{k: e.get(k) for k in ("phase", "start", "end", "origin", "vicon_file")} for e in events],
                    actions=session.actions if session else [])
    (output_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {len(df)} samples to {csv_path}")
    return df, ev, stem


def load_meta(output_dir, stem):
    """The meta data of a saved session (dict)."""
    return json.loads((Path(output_dir) / f"{stem}_meta.json").read_text())


def load_session(output_dir, stem):
    """Load a saved session. Returns (df, events_df, meta_dict)."""
    output_dir = Path(output_dir)
    df = pd.read_csv(output_dir / f"{stem}.csv", parse_dates=["pc_timestamp"])
    ev = pd.read_csv(output_dir / f"{stem}_events.csv")
    meta = json.loads((output_dir / f"{stem}_meta.json").read_text())
    return df, ev, meta


# ---------------------------------------------------------------------------
# 4. Checks and plots
# ---------------------------------------------------------------------------

def _group_col(df):
    return "role" if "role" in df.columns else "sensor_name"


def sanity_check(df, rate_hz=104):
    """Per sensor: samples, duration, effective rate and gaps between samples.

    A lost batch shows up as a gap clearly larger than one sample period.
    """
    period_ms = 1000.0 / rate_hz
    rows = []
    for key, g in df.groupby(_group_col(df)):
        ts = np.sort(g["sensor_timestamp_ms"].values)
        gaps = np.diff(ts)
        dur = (ts[-1] - ts[0]) / 1000 if len(ts) > 1 else 0.0
        rows.append(dict(sensor=key, samples=len(g), duration_s=round(dur, 1),
                         eff_rate_hz=round((len(g) - 1) / dur, 1) if dur > 0 else np.nan,
                         gaps=int((gaps > 1.5 * period_ms).sum()),
                         max_gap_ms=round(float(gaps.max()), 1) if len(gaps) else np.nan))
    return pd.DataFrame(rows).set_index("sensor")


def quick_report(df, rate_hz=104):
    """sanity_check plus the mean acceleration magnitude (about 9.8 m/s^2 at rest)."""
    out = sanity_check(df, rate_hz)
    acc = np.linalg.norm(df[["acc_x", "acc_y", "acc_z"]].values, axis=1)
    out["mean_acc_norm"] = pd.Series(acc, index=df.index).groupby(df[_group_col(df)]).mean().round(2)
    return out


def plot_overview(df, events, meta=None):
    """Gyro magnitude of all sensors with shaded phases + zoom on the sync windows. With ``meta`` the titles carry
    "pre-check FAILED" if the session continued after a failed pre-check."""
    import matplotlib.pyplot as plt

    col = _group_col(df)
    df = df.copy()
    df["pc_timestamp"] = pd.to_datetime(df["pc_timestamp"])
    t0 = df["pc_timestamp"].min()
    df["t"] = (df["pc_timestamp"] - t0).dt.total_seconds()
    df["gyro_norm"] = np.linalg.norm(df[["gyro_x", "gyro_y", "gyro_z"]].values, axis=1)
    df["acc_norm"] = np.linalg.norm(df[["acc_x", "acc_y", "acc_z"]].values, axis=1)

    ev = events.dropna(subset=["end"]).copy()
    for c in ("start", "end"):
        ev[c] = (pd.to_datetime(ev[c]) - t0).dt.total_seconds()
    ev = ev.reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(14, 4))
    for key, g in df.groupby(col):
        ax.plot(g["t"], g["gyro_norm"], lw=0.6, label=key)
    top = ax.get_ylim()[1]
    many = len(ev) > 20        # manual sessions: a pose before every block; its label would sit on the block's label
    for i, e in ev.iterrows():
        ax.axvspan(e["start"], e["end"], color="grey", alpha=0.08 if i % 2 == 0 else 0.16)
        if not (many and e["phase"].startswith("static_pose")):
            ax.text(e["start"], top * 0.95, e["phase"], rotation=90, va="top", fontsize=8,
                    color="0.5" if e["phase"].startswith("discarded_") else "k")
    ax.set_xlabel("PC time since first sample (s)")
    ax.set_ylabel("gyro magnitude (deg/s)")
    tag = f"{ana.pre_check_label(meta)}: " if ana.pre_check_label(meta) else ""
    ax.set_title(f"{tag}Gyroscope magnitude, all sensors (phases shaded"
                 + ("; narrow unlabelled bands = standing poses)" if many else ")"))
    ax.legend(ncol=5, fontsize=8, **(dict(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False) if many else {}))
    plt.tight_layout()
    plt.show()

    sync = ev[ev["phase"].str.startswith("sync")]
    if len(sync):
        fig, axes = plt.subplots(1, len(sync), figsize=(7 * len(sync), 3.5), squeeze=False)
        for ax, (_, e) in zip(axes[0], sync.iterrows()):
            w = df[(df["t"] >= e["start"]) & (df["t"] <= e["end"])]
            for key, g in w.groupby(col):
                ax.plot(g["t"], g["acc_norm"], lw=0.7, label=key)
            ax.set_title(f"{tag}{e['phase']}: acceleration magnitude")
            ax.set_xlabel("PC time (s)")
            ax.set_ylabel("m/s²")
        axes[0][0].legend(ncol=2, fontsize=8)
        plt.tight_layout()
        plt.show()
