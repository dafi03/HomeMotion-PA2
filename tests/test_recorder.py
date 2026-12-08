"""Plain-assert tests of the recorder (notebook 01) without sensors: fake streams instead of BLE. Run from the
repository root:

    .venv/bin/python tests/test_recorder.py            # all
    .venv/bin/python tests/test_recorder.py fast       # without the replay of a real recording (about 10 s)

Everything is written to temp folders; data/ is only read (checked by ``raw_snapshot``).
"""
import asyncio
import contextlib
import gc
import importlib
import io
import json
import re
import os
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
hb = importlib.import_module("01_session_recording")
pb = importlib.import_module("pilot_blocks")
sr = importlib.import_module("sts_report")
ts = importlib.import_module("test_symmetry")
vn = importlib.import_module("vicon_names")

FS = 104
SENSOR_MAP = {"pelvis": "0564", "femur_R": "2626", "tibia_R": "1084", "femur_L": "1148", "tibia_L": "1071"}
STS_STEM, STS_RAW = ts.STS_STEM, ts.STS_RAW


# ------------------------------------------------------------------ fake clock and streams

class FastClock:
    """Session clock that runs ``speed`` times faster than real time from ``t0``; can be paused."""

    def __init__(self, t0=datetime(2026, 11, 26, 9, 0, 0), speed=1.0):
        self.t0, self.speed, self.m0, self.paused_at = t0, speed, time.monotonic(), None

    def now(self):
        m = self.paused_at if self.paused_at is not None else time.monotonic()
        return self.t0 + timedelta(seconds=(m - self.m0) * self.speed)

    async def sleep(self, seconds):
        await asyncio.sleep(seconds / self.speed)

    def pause(self):
        self.paused_at = time.monotonic()

    def resume(self):
        self.m0 += time.monotonic() - self.paused_at
        self.paused_at = None


class Device:
    def __init__(self, name):
        self.name, self.address = name, f"FAKE-{name[-4:]}"


class FakeStream:
    """Stands in for ``hb._Stream``: writes rows into the session's CSV writer from the event loop, as the BLE
    notification callback does. ``rows``: a list of (pc time, CSV fields) to replay when the clock reaches them, or
    None = one synthetic sample every 1 / FS s (real time)."""

    def __init__(self, role, name, clock, writer, counter, rows=None):
        self.role, self.device, self.clock, self.writer, self.counter = role, Device(name), clock, writer, counter
        self.rows, self.lost_at, self.packets, self.last_rx, self.task = rows, None, 0, None, None
        self.emitted, self.emit_times = 0, []
        self.outage = self.freeze = None        # (start, seconds) in real time since start(): lost / silent
        self.down_until, self.reconnect_calls = None, 0
        counter[name] = 0

    @property
    def alive(self):
        return self.lost_at is None

    async def connect(self):
        pass

    async def reconnect(self):
        self.reconnect_calls += 1
        if self.down_until is not None and time.monotonic() < self.down_until:
            raise RuntimeError("sensor not in range")
        self.lost_at = None

    async def start(self):
        self.task = asyncio.create_task(self._replay() if self.rows is not None else self._synthetic())

    def _write(self, fields):
        self.writer.writerow(fields)
        self.emitted += 1
        self.packets += 1
        self.last_rx = time.monotonic()
        self.counter[self.device.name] += 1

    async def _synthetic(self):
        t0, n = time.monotonic(), 0
        while True:
            el = time.monotonic() - t0
            due = int(el * FS)
            if self.outage and self.down_until is None and el >= self.outage[0]:
                self.lost_at, self.down_until = datetime.now(), time.monotonic() + self.outage[1]
            silent = not self.alive or (self.freeze and self.freeze[0] <= el < sum(self.freeze))
            for k in range(n, n if silent else due):         # the sensor clock goes on: these samples are missing
                self._write([self.device.name, self.clock.now().isoformat(), f"{1000 * k / FS:.3f}",
                             0.0, 9.81, 0.0, 0.0, 0.0, 0.0])
            if due > n:
                self.emit_times.append(time.monotonic())
            n = due
            await asyncio.sleep(0.004)

    async def _replay(self):
        k = 0
        while k < len(self.rows):
            now = self.clock.now()
            while k < len(self.rows) and self.rows[k][0] <= now:
                self._write(self.rows[k][1])
                k += 1
            await asyncio.sleep(0.003)

    async def stop(self):
        if self.task is not None:
            self.task.cancel()


def fake_streams(clock, made, rows=None, setup=None):
    """Factory for ``record_session(streams=...)``; the stream objects are also appended to ``made``. ``setup``:
    called with {role: stream} before the session starts."""
    def make(rate_hz, writer, counter):
        names = {role: f"Movesense 2145300{key}" if rows is None else next(n for n in rows if key in n)
                 for role, key in SENSOR_MAP.items()}
        made[:] = [FakeStream(role, name, clock, writer, counter, None if rows is None else rows[name])
                   for role, name in names.items()]
        if setup:
            setup({s.role: s for s in made})
        return made
    return make


class Script:
    """Scripted answers for ``ask``: (when, answer) in order; ``when`` None = at once, else when the clock reaches it."""

    def __init__(self, clock, steps):
        self.clock, self.steps, self.asked = clock, list(steps), []

    async def __call__(self, prompt):
        assert self.steps, f"no scripted answer left for: {prompt}"
        when, answer = self.steps.pop(0)
        while when is not None and self.clock.now() < when:
            await asyncio.sleep(0.002)
        self.asked.append((prompt, answer))
        return answer


def record(tmp, phases, quiet=True, **kw):
    """``record_session`` with fake streams into ``tmp``. Returns (df, events, meta, printed text, stream objects)."""
    made, buf = [], io.StringIO()
    clock = kw.pop("clock", None) or FastClock(speed=200)
    if "ask" in kw and not kw.pop("raw_ask", False):      # the input test before the first phase: answered here
        scripted = kw["ask"]

        async def ask(prompt):
            return "" if prompt.startswith("Input test") else await scripted(prompt)
        kw["ask"] = ask
    kw.setdefault("streams", fake_streams(clock, made, kw.pop("rows", None), kw.pop("setup", None)))
    with contextlib.redirect_stdout(buf if quiet else sys.stdout):
        df, ev, stem = asyncio.run(hb.record_session(SENSOR_MAP, phases, FS, output_dir=tmp, sound=False,
                                                     clock=clock, **kw))
    meta = json.loads((Path(tmp) / f"{stem}_meta.json").read_text())
    return df, ev, meta, buf.getvalue(), made


HOLD = (5, "Stand upright and still.")
CALIBRATION = [("sync_start", 12, "jumps"), ("static_pose", *HOLD), ("calib_right", 30, "right"),
               ("swing_right", 10, "swing right"), ("static_pose_2", *HOLD), ("calib_left", 30, "left"),
               ("swing_left", 10, "swing left"), ("static_pose_3", *HOLD)]
# manual protocol as on 26 Nov (no planned pose between the legs or after swing_left: the recorder adds the poses)
PLAN = [("sync_start", 12, "jumps"), ("static_pose", *HOLD, "Sub1_Static_01"), ("calib_right", 30, "right"),
        ("swing_right", 10, "swing right"), ("calib_left", 30, "left"), ("swing_left", 10, "swing left"),
        ("sit_to_stand_normal_pre", 60, "normal", "Sub1_Squat_Normal_Pre_01"),
        ("sit_to_stand_shift_L", 60, "shift left", "Sub1_WeightShift_Left_01"),
        ("sit_to_stand_shift_R", 60, "shift right", "Sub1_WeightShift_Right_01"),
        ("sit_to_stand_normal_post", 60, "normal", "Sub1_Squat_Normal_Post_01"),
        ("sync_end", 12, "jumps")]


def check_table(rel_rms_r, rel_rms_l, other_fail=False):
    """A pre-check table as ``session_checks`` returns it (only the columns the recorder reads)."""
    rows = {"data integrity": ("100 % kept", "100.0 %", "100.0 %", "PASS"),
            "synchronisation": ("jump correlation ≥ 0.7", "0.50" if other_fail else "0.90", "0.90",
                                "FAIL" if other_fail else "PASS"),
            hb.RMS_ROW: ("≤ 0.5", f"{rel_rms_r:.2f}", f"{rel_rms_l:.2f}",
                         "PASS" if max(rel_rms_r, rel_rms_l) <= 0.5 else "FAIL (R, L)")}
    return pd.DataFrame(rows, index=["criterion", "R", "L", "status"]).T.rename_axis("check")


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


# ------------------------------------------------------------------ fast tests

def test_precheck_display():
    """rel_rms: a value with a working range at the recorder; the analysis gate and its table stay as they are."""
    assert hb.ana.GATE["max_rel_rms"] == 0.5
    t = check_table(0.64, 0.72)
    before = t.copy()
    shown, act, values = hb.precheck_display(t)
    assert not act and values == {"R": 0.64, "L": 0.72} and shown.at[hb.RMS_ROW, "status"] == "in range"
    assert t.equals(before) and t.at[hb.RMS_ROW, "status"].startswith("FAIL"), "the gate table was modified"
    shown, act, _ = hb.precheck_display(check_table(0.64, 0.85))
    assert act and shown.at[hb.RMS_ROW, "status"] == "ACT (L)"
    assert not hb.precheck_display(check_table(0.64, 0.85), rel_rms_act=0.9)[1], "the range is adjustable"
    assert hb.precheck_display(check_table(0.4, 0.4, other_fail=True))[1], "another FAIL still needs action"
    shown, act, values = hb.precheck_display(t, rel_rms_act=None)
    assert act and values is None and shown is t, "rel_rms_act=None: the gate as before"
    print("pre-check display: 0.64 / 0.72 in range, 0.85 ACT, range adjustable, other FAIL kept, gate table untouched")


def test_no_samples_lost_while_waiting():
    """While the recorder waits for a trigger, the streams keep delivering: the trigger is read with the real
    ``hb._ask`` (``input`` in a worker thread; here an ``input`` that blocks for 1.5 s). Control: the same wait with a
    blocking call in the event loop stalls the streams, so the test can see a stall."""
    blocked_s, calls = 1.5, []

    def slow_input(prompt):
        calls.append((threading.current_thread() is threading.main_thread(), time.monotonic()))
        time.sleep(blocked_s)
        return ""

    def measure(ask):
        with tempfile.TemporaryDirectory() as tmp, patched(__import__("builtins"), "input", slow_input):
            calls.clear()
            df, ev, meta, text, streams = record(tmp, [("sync_start", 12, "jumps")], manual=True, pre_check=False,
                                                 clock=FastClock(speed=1), ask=ask)
            t_wait = (calls[0][1], calls[1][1] + blocked_s)          # start trigger and end trigger: 2 x blocked_s
            gaps, n_wait = [], []
            for s in streams:
                t = np.array(s.emit_times)
                inside = t[(t >= t_wait[0]) & (t <= t_wait[1])]
                gaps.append(np.diff(t).max())            # largest pause between two deliveries in the whole session
                n_wait.append(len(inside))
            written = df.groupby("role").size()
            return dict(emitted=sum(s.emitted for s in streams), written=len(df), per_sensor=written.to_dict(),
                        max_gap_s=max(gaps), batches_while_waiting=min(n_wait), in_main_thread=calls[0][0],
                        phase_s=(pd.to_datetime(ev["end"]) - pd.to_datetime(ev["start"])).dt.total_seconds().iloc[0])

    good = measure(hb._ask)
    assert not good["in_main_thread"], "input() ran in the event-loop thread"
    assert good["written"] == good["emitted"] > 0, good
    expected = 2 * blocked_s * FS
    assert all(n >= 0.9 * expected for n in good["per_sensor"].values()), (good, expected)
    assert good["max_gap_s"] < 0.1 and good["batches_while_waiting"] > 100, good
    assert abs(good["phase_s"] - blocked_s) < 0.3, good

    async def blocking_ask(prompt):          # what must NOT be done: input() in the event loop
        await asyncio.sleep(0.3)             # (let the streams deliver something first)
        return slow_input(prompt)
    bad = measure(blocking_ask)
    assert bad["max_gap_s"] > 0.8 * blocked_s, f"the control did not stall: {bad}"
    print(f"waiting for a trigger ({2 * blocked_s:.0f} s, input() blocked in a thread): {good['written']} samples "
          f"written = {good['emitted']} delivered, largest pause between deliveries {1000 * good['max_gap_s']:.0f} ms; "
          f"control with input() in the event loop: pause {bad['max_gap_s']:.2f} s (detected)")


def test_timed_mode_unchanged():
    """Default (manual=False): timed phases, the same events columns and meta keys as before, same phase order."""
    old = json.loads((STS_RAW / f"{STS_STEM}_meta.json").read_text()) if (STS_RAW / f"{STS_STEM}_meta.json").exists() else None
    phases = [("sync_start", 12, "jumps"), ("static_pose", *HOLD), ("sit_to_stand", 50, "normal"),
              ("static_pose_2", *HOLD), ("sync_end", 12, "jumps")]
    with tempfile.TemporaryDirectory() as tmp:
        df, ev, meta, text, _ = record(tmp, phases, prep_s=2, pre_check=True)
        on_disk = pd.read_csv(next(Path(tmp).glob("*_events.csv")))
    assert list(on_disk.columns) == ["phase", "start", "end", "planned_s", "instruction"], list(on_disk.columns)
    assert list(ev["phase"]) == [p[0] for p in phases]
    dur = (pd.to_datetime(ev["end"]) - pd.to_datetime(ev["start"])).dt.total_seconds()
    assert np.allclose(dur, ev["planned_s"], atol=1.5), dur.tolist()
    assert meta["phases"] == [list(p) for p in phases] and meta["aborted"] is False and "manual" not in meta
    if old is not None:
        assert set(old) <= set(meta), f"meta keys missing: {set(old) - set(meta)}"
        print(f"timed mode: meta keys of {STS_STEM} all present, new: {sorted(set(meta) - set(old))}")
    print(f"timed mode: phases {list(ev['phase'])}, durations as planned (max deviation "
          f"{(dur - ev['planned_s']).abs().max():.2f} s), events columns unchanged")


def test_timed_precheck_prompt():
    """Timed mode after a pre-check that needs action: same question as before ("[S/c]"), now read without blocking
    the event loop; rel_rms in the working range does not ask and does not mark the session."""
    with tempfile.TemporaryDirectory() as tmp, patched(hb, "check_so_far", lambda *a: (check_table(0.9, 0.6), "v")):
        clock = FastClock(speed=200)
        ask = Script(clock, [(None, "")])                                       # Enter = stop
        df, ev, meta, text, _ = record(tmp, CALIBRATION + [("sit_to_stand", 50, "normal")], prep_s=1, clock=clock, ask=ask)
    assert meta["aborted"] and meta["pre_check_failed"] and "sit_to_stand" not in set(ev["phase"])
    assert ask.asked[0][0].startswith("Checks FAILED. Stop or continue anyway? [S/c]")
    with tempfile.TemporaryDirectory() as tmp, patched(hb, "check_so_far", lambda *a: (check_table(0.64, 0.72), "v")):
        clock = FastClock(speed=200)
        ask = Script(clock, [])
        df, ev, meta, text, _ = record(tmp, CALIBRATION + [("sit_to_stand", 50, "normal")], prep_s=1, clock=clock, ask=ask)
    assert not meta["aborted"] and meta["pre_check_failed"] is False and "sit_to_stand" in set(ev["phase"])
    assert meta["pre_check"][hb.RMS_ROW].startswith("FAIL"), "meta keeps the status of the analysis gate"
    assert meta["pre_check_rel_rms"] == {"R": 0.64, "L": 0.72, "act_above": 0.8, "checks": 1}
    assert "in the working range" in text and FAILED not in text.replace("Checks FAILED", "")
    print("timed mode pre-check: rel_rms 0.90 asks stop/continue (stopped, aborted); 0.64 / 0.72 goes on, not marked "
          "failed, meta keeps the gate status")


FAILED = hb.FAILED_TAG


def test_manual_commands():
    """Manual mode with scripted triggers: next, repeat, skip, insert, note, Vicon attempt numbers (repeat, c, v),
    a failed pre-check with a repeated calibration, finish. Every planned phase (also static_pose) ends on Enter; the
    recorder adds a timed pose after swing_left and before every block. Events and meta hold what happened."""
    checks = iter([check_table(0.9, 0.6), check_table(0.64, 0.72)])
    group = [""] * 12               # start / end of sync_start, static_pose, calib R, swing R, calib L, swing L
    calib_only = group[2:]          # static_pose .. swing_left (then the automatic pose and the check)
    answers = (group
               + ["n strap of tibia_R adjusted", "x", "c"]          # check 1 needs action: note, a typo, recalibrate
               + calib_only                                         # the whole group again; check 2 in range: no question
               + ["", "n Vicon restarted", "what", ""]              # normal_pre: start, note while running, typo, end
               + ["r"]                                              # repeat it (Vicon: _02)
               + ["", ""]                                           # normal_pre again
               + ["s"]                                              # skip shift_L
               + ["l warm up walk", "", ""]                         # unplanned, not a block
               + ["l sit_to_stand_shift_R", "v 3", "", "v", "v 4", ""]  # moved forward; Vicon _03, while running _04
               + ["l sit_to_stand_valgus_L", "v 2", "", ""]         # unplanned block (no Vicon file: v refused)
               + ["n", "q"]                                         # empty note; go to the end jumps (skips normal_post)
               + ["", ""])                                          # sync_end
    with tempfile.TemporaryDirectory() as tmp, patched(hb, "check_so_far", lambda *a: (next(checks), "verdict")):
        clock = FastClock(speed=300)
        ask = Script(clock, [(None, a) for a in answers])
        df, ev, meta, text, _ = record(tmp, PLAN, manual=True, clock=clock, ask=ask)
        on_disk = pd.read_csv(next(Path(tmp).glob("*_events.csv")))
    assert not ask.steps, f"answers not used: {ask.steps}"
    D = hb.DISCARDED
    expected = (["sync_start"] + [D + p for p in ("static_pose", "calib_right", "swing_right", "calib_left",
                                                  "swing_left", "static_pose_2", "check")]
                + ["static_pose", "calib_right", "swing_right", "calib_left", "swing_left", "static_pose_3", "check",
                   "static_pose_4", D + "sit_to_stand_normal_pre", "static_pose_5", "sit_to_stand_normal_pre",
                   "warm_up_walk", "static_pose_6", "sit_to_stand_shift_R", "static_pose_7", "sit_to_stand_valgus_L",
                   "static_pose_8", "sync_end"])
    names = list(ev["phase"])
    assert names == expected == list(on_disk["phase"]), names
    assert list(on_disk.columns) == ["phase", "start", "end", "planned_s", "instruction", "origin", "vicon_file"]
    start, end = pd.to_datetime(ev["start"]), pd.to_datetime(ev["end"])
    assert (end >= start).all() and (start.iloc[1:].to_numpy() >= end.iloc[:-1].to_numpy()).all(), "events overlap"
    origin = dict(zip(ev["phase"], ev["origin"]))
    assert origin["static_pose_3"] == origin["static_pose_4"] == "auto_pose" and origin["static_pose"] == "planned"
    assert origin["sit_to_stand_normal_pre"] == "repeat" and origin[D + "sit_to_stand_normal_pre"] == "planned"
    assert origin["warm_up_walk"] == origin["sit_to_stand_valgus_L"] == "inserted" and origin["sit_to_stand_shift_R"] == "planned"
    pose = ev[ev["origin"] == "auto_pose"]
    assert len(pose) == 7 and np.allclose((pd.to_datetime(pose["end"]) - pd.to_datetime(pose["start"])).dt.total_seconds(), 5, atol=1.5)
    k = names.index("swing_left")
    assert names[k + 1:k + 3] == ["static_pose_3", "check"], "automatic pose right after swing_left, then the check"
    vicon = dict(zip(ev["phase"], ev["vicon_file"]))
    assert vicon[D + "static_pose"] == "Sub1_Static_01" and vicon["static_pose"] == "Sub1_Static_02", "c: renumbered"
    assert vicon[D + "sit_to_stand_normal_pre"] == "Sub1_Squat_Normal_Pre_01"
    assert vicon["sit_to_stand_normal_pre"] == "Sub1_Squat_Normal_Pre_02", "r: the next number"
    assert vicon["sit_to_stand_shift_R"] == "Sub1_WeightShift_Right_04" and pd.isna(vicon["sit_to_stand_valgus_L"])
    assert pd.isna(vicon["static_pose_3"]) and pd.isna(vicon["calib_right"])
    att = meta["vicon_attempts"]
    assert att["static_pose"]["counts"] == "Sub1_Static_02" and att["sit_to_stand_normal_pre"]["counts"] == "Sub1_Squat_Normal_Pre_02"
    assert [(f["file"], f["discarded"]) for f in att["sit_to_stand_normal_pre"]["files"]] == [
        ("Sub1_Squat_Normal_Pre_01", True), ("Sub1_Squat_Normal_Pre_02", False)]
    assert att["sit_to_stand_shift_R"]["counts"] == "Sub1_WeightShift_Right_04" and set(att) == {
        "static_pose", "sit_to_stand_normal_pre", "sit_to_stand_shift_R"}
    v = [a for a in meta["actions"] if a["action"] == "vicon_attempt"]
    assert [(a["phase"], a["old"], a["new"], a["running"]) for a in v] == [
        ("sit_to_stand_shift_R", "Sub1_WeightShift_Right_01", "Sub1_WeightShift_Right_03", False),
        ("sit_to_stand_shift_R", "Sub1_WeightShift_Right_03", "Sub1_WeightShift_Right_04", True)], v
    assert "v <nr>: the Vicon attempt number" in text and "sit_to_stand_valgus_L has no Vicon file" in text
    sp = ev[ev["phase"] == "static_pose"].iloc[0]
    assert sp["planned_s"] == 0 and (pose["planned_s"] == 5).all(), "static_pose ends on Enter, only the automatic poses are timed"
    assert "SUBJECT: subject01   |   first Vicon file: Sub1_Static_01   |   first block: Sub1_Squat_Normal_Pre_01" in text.split("Connecting")[0], "banner first"
    assert "PHASE sit_to_stand_normal_pre [Vicon Sub1_Squat_Normal_Pre_02]" in text
    # meta: plan, Vicon files, what was recorded, the action log
    assert meta["manual"] and meta["phases"] == [list(p) for p in PLAN]
    assert meta["vicon_files"] == {p[0]: p[3] for p in PLAN if len(p) > 3}
    assert [r["phase"] for r in meta["recorded"]] == expected
    acts = [(a["action"], a.get("phase") or a.get("text")) for a in meta["actions"]]
    assert [a for a, _ in acts] == ["note", "recalibrate", "note", "repeat", "skip", "insert", "moved_forward",
                                    "vicon_attempt", "vicon_attempt", "insert", "finish"], acts
    notes = [a for a in meta["actions"] if a["action"] == "note"]
    assert notes[0]["text"] == "strap of tibia_R adjusted" and notes[0]["phase"] == "check"
    assert notes[1]["text"] == "Vicon restarted" and notes[1]["phase"] == "sit_to_stand_normal_pre"
    d = ev[ev["phase"] == D + "sit_to_stand_normal_pre"].iloc[0]
    assert d["start"] < notes[1]["time"] < d["end"], "the note is inside the phase that was running, which went on"
    assert ("skip", "sit_to_stand_shift_L") in acts
    assert meta["actions"][-1]["skipped"] == ["sit_to_stand_normal_post"]
    assert all(pd.to_datetime(a["time"]) >= start.iloc[0] for a in meta["actions"])
    assert meta["pre_check_failed"] is False and meta["pre_check_rel_rms"]["checks"] == 2 and not meta["aborted"]
    assert "'x' not understood" in text and "'what' ignored" in text and "empty note" in text
    # the analysis sees one calibration (the last) and the blocks that count
    canon = pb.last_calibration(ev)
    assert list(canon["phase"]) == expected, "the recorder's events already name the last calibration"
    assert pb.calibration_attempts(ev) == {"R": 2, "L": 2}
    blocks = [p for p in ev["phase"] if p.startswith(pb.BLOCK_PREFIX)]
    assert [sr.block_label(p) for p in blocks] == ["normal", "shift_R", "valgus_L"]
    print(f"manual mode: {len(ev)} events as scripted (calibration repeated after rel_rms 0.90, a block repeated, one "
          f"skipped, three inserted, notes kept apart), {len(meta['actions'])} actions in the meta file")


# the lab's list for 26 Nov, exactly as given ((*) probably typos): phase -> (subject 1, subject 2)
LAB_VICON = {
    "static_pose":                 ("sub1_Static_01", "Sub1_Static_01"),                                # (*) subject 2
    "sit_to_stand_normal_pre":     ("Sub1_Squat_Normal_Pre_01", "Sub2_Squat_Normal_Pre_01"),
    "sit_to_stand_shift_L":        ("Sub1_WeightShift_Left_01", "Sub2_WeightShift_Left_01"),
    "sit_to_stand_shift_R":        ("Sub1_WeightShift_Right_01", "Sub2_WeightShift_Right_01"),
    "sit_to_stand_pelvic_drop":    ("Sub1_PelvicDrop_01", "Sub2_PelvicDrop_01"),
    "sit_to_stand_reduced_flex_L": ("Sub1_ReducedKneeFlex_Left_01", "Sub2_ReducedKneeFlex_Left_01"),
    "sit_to_stand_reduced_flex_R": ("Sub_ReducedKneeFlex_Right_01", "Sub2_ReducedKneeFlex_Right_01"),   # (*) subject 1
    "sit_to_stand_valgus_L":       ("Sub1_KneeValgus_Left_01", "Sub2_KneeValgus_Left_01"),
    "sit_to_stand_valgus_R":       ("Sub1_KneeValgus_Right_01", "Sub2_KneeValgus_Right_01"),
    "sit_to_stand_normal_post":    ("Sub1_Squat_Normal_Post_01", "sub2_Squat_Normal_Post_01"),
}


def test_vicon_names():
    """The Vicon name matcher: all 20 names of the lab's list (typos included) give their phase and attempt 1;
    case, separators, file extension and attempt number do not matter; other names give None. Notebook 01 stores
    exactly these names for SUBJECT 1 and 2, refuses another SUBJECT, and the matcher maps every Vicon file of its
    PHASES back to the phase that carries it."""
    names = [(phase, name) for phase, pair in LAB_VICON.items() for name in pair]
    assert len(names) == 20 and len({n for _, n in names}) == 20
    for phase, name in names:
        assert vn.vicon_block(name) == (phase, 1, vn.movement_key(name)[0]), (name, vn.vicon_block(name))
    assert vn.PROTOCOL_ORDER == list(LAB_VICON)
    variants = {"SUB2_REDUCEDKNEEFLEX_RIGHT_03": ("sit_to_stand_reduced_flex_R", 3),
                "sub_reducedkneeflex_right_02.c3d": ("sit_to_stand_reduced_flex_R", 2),
                "Sub1-Knee Valgus-Left-12": ("sit_to_stand_valgus_L", 12),
                "Sub2_KneeValgusLeft_1": ("sit_to_stand_valgus_L", 1),
                "Subject2_WeightShift_Right_02": ("sit_to_stand_shift_R", 2),
                "/data/vicon/Sub2_PelvicDrop_02.c3d": ("sit_to_stand_pelvic_drop", 2),
                "Sub1_Static": ("static_pose", None),
                "Sub1_Squat_Normal_Post_01": ("sit_to_stand_normal_post", 1)}
    for name, want in variants.items():
        assert vn.vicon_block(name)[:2] == want, (name, vn.vicon_block(name))
    for other in ("Sub1_Walk_01", "Sub1_Squat_Normal_01", "Sub1_KneeValgus_01", "Sub1_WeightShift_Up_01", "", "01"):
        assert vn.vicon_block(other) is None, other
    for subject in (1, 2):
        ns = notebook_config(subject)
        assert ns["SUBJECT_ID"] == f"subject0{subject}" and ns["N_REPS"] == 10
        assert ns["VICON"][subject] == {p: pair[subject - 1] for p, pair in LAB_VICON.items()}, "names as given"
        files = [(p[0], p[3]) for p in ns["PHASES"] if len(p) > 3]
        assert files == [(p, pair[subject - 1]) for p, pair in LAB_VICON.items()], files
        assert all(vn.vicon_block(f).phase == p for p, f in files)
        assert f"SUBJECT: subject0{subject}" in ns["_printed"] and LAB_VICON["static_pose"][subject - 1] in ns["_printed"]
        assert LAB_VICON["sit_to_stand_normal_pre"][subject - 1] in ns["_printed"].split("\n")[1], "banner: first block"
    for wrong in (0, 3, "1", None):
        try:
            notebook_config(wrong)
        except ValueError as e:
            assert "must be 1 or 2" in str(e)
        else:
            raise AssertionError(f"SUBJECT = {wrong!r} accepted")
    print("Vicon names: the 20 names of the lab (typos included) -> their phase, attempt 1; case / separators / "
          "extension / attempt tolerated, other movements -> None; notebook 01 stores them as given for SUBJECT 1 and "
          "2, refuses any other SUBJECT")


def test_manual_countdown_and_abort():
    """countdown_s delays the start after the trigger (operator = subject); 'abort' saves and marks the session;
    recalibrating with blocks recorded asks first."""
    with tempfile.TemporaryDirectory() as tmp:
        clock = FastClock(speed=300)
        ask = Script(clock, [(None, a) for a in ["", "", "abort"]])
        t0 = clock.now()
        df, ev, meta, text, _ = record(tmp, PLAN, manual=True, clock=clock, ask=ask, countdown_s=8, pre_check=False)
    assert list(ev["phase"]) == ["sync_start"] and meta["aborted"] and meta["countdown_s"] == 8
    assert 7.5 < (pd.to_datetime(ev["start"].iloc[0]) - t0).total_seconds() < 12
    with tempfile.TemporaryDirectory() as tmp:
        clock = FastClock(speed=300)
        answers = [""] * 12 + ["", "", "c", "no", "c", "yes"] + [""] * 10 + ["q", "", ""]
        ask = Script(clock, [(None, a) for a in answers])
        df, ev, meta, text, _ = record(tmp, PLAN, manual=True, clock=clock, ask=ask, pre_check=False)
    D = hb.DISCARDED
    assert "calibration kept" in text and list(ev["phase"]).count(D + "sit_to_stand_normal_pre") == 1
    live = [p for p in ev["phase"] if not p.startswith(D)]
    assert live == ["sync_start", "static_pose", "calib_right", "swing_right", "calib_left", "swing_left",
                    "static_pose_3", "sync_end"], live      # the pose after swing_left just ended: no extra pose
    assert meta["actions"][-1]["skipped"] == [p[0] for p in PLAN[6:10]], "the discarded block was planned again"
    att = meta["vicon_attempts"]
    assert att["static_pose"]["counts"] == "Sub1_Static_02" and att["sit_to_stand_normal_pre"] == dict(
        files=[dict(file="Sub1_Squat_Normal_Pre_01", start=att["sit_to_stand_normal_pre"]["files"][0]["start"],
                    end=att["sit_to_stand_normal_pre"]["files"][0]["end"], discarded=True)], counts=None), att
    print("manual mode: countdown 8 s before the phase, abort saves and marks; recalibration with a recorded block "
          "asks, then discards and re-plans it")


def test_last_calibration():
    """Two calibration phases per leg: the analysis uses the LAST (earlier ones renamed discarded_*)."""
    ev = pd.DataFrame(dict(phase=["pre_roll", "sync_start", "static_pose", "calib_right", "swing_right", "static_pose_2",
                                  "calib_left", "swing_left", "static_pose_3", "check", "sit_to_stand", "static_pose_4"]))
    assert pb.last_calibration(ev) is ev, "one calibration: the events come back unchanged"
    twice = pd.concat([ev.iloc[:10], ev.iloc[2:]], ignore_index=True)                 # the whole group again
    names = list(pb.last_calibration(twice)["phase"])
    D = pb.DISCARDED
    assert names[:2] == ["pre_roll", "sync_start"] and names[2:10] == [D + p for p in ev["phase"][2:10]]
    assert names[10:] == list(ev["phase"][2:]) and pb.calibration_attempts(twice) == {"R": 2, "L": 2}
    one_leg = pd.concat([ev.iloc[:9], ev.iloc[6:8], ev.iloc[8:]], ignore_index=True)  # calib_left + swing_left again
    names = list(pb.last_calibration(one_leg)["phase"])
    assert names.count("calib_left") == 1 and names.index(D + "calib_left") < names.index("calib_left")
    assert pb.calibration_attempts(one_leg) == {"R": 1, "L": 2}
    print("last calibration: whole group repeated -> first group discarded; one leg repeated -> its first attempt "
          "discarded; single calibration unchanged")


# ------------------------------------------------------------------ replay of a real recording (slow)

NINE = [("sit_to_stand_normal_pre", "sit_to_stand"), ("sit_to_stand_shift_L", "sit_to_stand_shift_R"),
        ("sit_to_stand_shift_R", "sit_to_stand_shift_R"), ("sit_to_stand_pelvic_drop", "sit_to_stand_valgus_R"),
        ("sit_to_stand_reduced_flex_L", "sit_to_stand"), ("sit_to_stand_reduced_flex_R", "sit_to_stand_normal_2"),
        ("sit_to_stand_valgus_L", "sit_to_stand_valgus_R"), ("sit_to_stand_valgus_R", "sit_to_stand_valgus_R"),
        ("sit_to_stand_normal_post", "sit_to_stand_normal_2")]      # planned block <- window of 144421 that plays it
NINE_LABELS = ["normal", "shift_L", "shift_R", "pelvic_drop", "reduced_flex_L", "reduced_flex_R", "valgus_L",
               "valgus_R", "normal"]
POSE_S = 5.0


def notebook_config(subject=1):
    """The configuration cell of notebook 01 run with ``SUBJECT = subject`` (namespace: PHASES, PHASES_TIMED, VICON,
    SUBJECT_ID, N_REPS, ...; what it prints is in ``_printed``)."""
    cells = json.loads((ROOT / "notebooks" / "01_Session_Recording.ipynb").read_text())["cells"]
    src = next("".join(c["source"]) for c in cells if c["cell_type"] == "code" and "PHASES = [" in "".join(c["source"]))
    src = src[src.index("SUBJECT = "):]
    value = re.match(r"SUBJECT = (\S+)", src)            # whatever the notebook is set to (1 or 2 on the day)
    assert value, f"notebook 01: no 'SUBJECT = <value>' line, found {src.split(chr(10))[0]!r}"
    ns, buf = {"hb": hb}, io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec("from pathlib import Path\n" + f"SUBJECT = {subject!r}" + src[value.end():], ns)
    ns["_printed"] = buf.getvalue()
    return ns


def notebook_phases(subject=1):
    """PHASES (manual protocol) and PHASES_TIMED of notebook 01 for ``SUBJECT = subject``."""
    ns = notebook_config(subject)
    return ns["PHASES"], ns["PHASES_TIMED"]


def nine_block_recording():
    """144421 re-cut to the nine-block protocol, in memory: the part up to 5 s before the first block, then for every
    planned block a copy of [5 s standing before a recorded block, that block], then the end (pose, end jumps).
    Every sensor is cut on its own clock and all sensors of a piece are moved by the same time, so the sensors stay
    aligned and no sensor clock runs backwards. Returns (samples per sensor name, times of the triggers)."""
    raw = pd.read_csv(STS_RAW / f"{STS_STEM}.csv")
    ev = pd.read_csv(STS_RAW / f"{STS_STEM}_events.csv").set_index("phase")
    t0 = pd.to_datetime(raw["pc_timestamp"]).min()
    sec = lambda x: (pd.to_datetime(x) - t0).total_seconds()
    S, E = {p: sec(ev.at[p, "start"]) for p in ev.index}, {p: sec(ev.at[p, "end"]) for p in ev.index}
    raw["pc_s"] = (pd.to_datetime(raw["pc_timestamp"]) - t0).dt.total_seconds()
    pieces = [(0.0, S["sit_to_stand"] - POSE_S)] + [(S[src] - POSE_S, E[src]) for _, src in NINE] + \
             [(E["sit_to_stand_normal_2"], raw["pc_s"].max() + 1)]
    new_start = np.cumsum([0.0] + [b - a for a, b in pieces[:-1]])
    rows = {}
    for name, g in raw.groupby("sensor_name"):
        g = g.sort_values("sensor_timestamp_ms")
        ts_s = g["sensor_timestamp_ms"].to_numpy() / 1000
        offset = np.median(g["pc_s"].to_numpy() - ts_s)                  # pc clock - sensor clock of this sensor
        out = []
        for (a, b), start in zip(pieces, new_start):
            m = (ts_s >= a - offset) & (ts_s < b - offset)
            part = g[m]
            pc = t0 + pd.to_timedelta(part["pc_s"].to_numpy() + (start - a), unit="s")
            fields = np.c_[np.full(m.sum(), name, object), [x.isoformat(timespec="milliseconds") for x in pc],
                           np.round(part["sensor_timestamp_ms"].to_numpy() + 1000 * (start - a), 3),
                           part[["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]].to_numpy()]
            out += list(zip([x.to_pydatetime() for x in pc.floor("us")], fields.tolist()))
        rows[name] = out
    at = lambda s: (t0 + pd.to_timedelta(s, unit="s")).to_pydatetime()
    # protocol of 26 Nov: every planned phase on a start and an end trigger (static_pose too, no pose between the
    # legs: 144421's static_pose_2 stays in the data without a phase); the pose after swing_left is the recorder's
    head = [("sync_start", S["sync_start"], E["sync_start"]), ("static_pose", S["static_pose"], E["static_pose"]),
            ("calib_right", S["calib_right"], E["calib_right"]), ("swing_right", S["swing_right"], E["swing_right"]),
            ("calib_left", S["calib_left"], E["calib_left"]), ("swing_left", S["swing_left"], E["swing_left"])]
    blocks = [(name, start, start + (b - a)) for (name, _), (a, b), start in zip(NINE, pieces[1:-1], new_start[1:-1])]
    shift = new_start[-1] - pieces[-1][0]
    tail = [("sync_end", new_start[-1], E["sync_end"] + shift)]
    triggers = [(at(E["pre_roll"]), "")]               # pre-roll approval, at the time of 144421
    for name, start, end in head + blocks + tail:      # start trigger (the recorder adds the 5 s pose), end trigger
        triggers += [(at(start), "")] + ([(at(end), "")] if end is not None else [])
    return rows, triggers, t0.to_pydatetime(), dict(blocks=blocks, n_rows=sum(len(r) for r in rows.values()))


def replay_nine_blocks(tmp, speed=10.0, subject=1):
    """The nine-block copy of 144421 as a fake stream through the manual mode of ``record_session`` with the PHASES of
    notebook 01 for ``SUBJECT = subject`` (pre-roll and pre-check included; the clock stands still while the check
    computes). Returns what ``record`` returns plus the plan, the stream description and the questions asked."""
    cfg = notebook_config(subject)
    phases = cfg["PHASES"]
    rows, triggers, t0, info = nine_block_recording()
    clock = FastClock(t0=t0, speed=speed)
    ask = Script(clock, triggers)
    real_ask = ask.__call__

    async def answer(prompt):                       # a pre-check that needs action: continue (not in the script)
        return "" if prompt.startswith("Action needed") else await real_ask(prompt)
    check = hb.check_so_far

    def paused_check(*a):
        clock.pause()
        try:
            return check(*a)
        finally:
            clock.resume()
    gc.collect()
    gc.freeze()             # millions of row objects in memory: keep the garbage collector from pausing the replay
    try:
        with patched(hb, "check_so_far", paused_check):
            df, ev, meta, text, streams = record(tmp, phases, manual=True, clock=clock, ask=answer, rows=rows,
                                                 raw_ask=True, wait_for_start=True, subject=cfg["SUBJECT_ID"])
    finally:
        gc.unfreeze()
    assert not ask.steps, f"triggers not used: {len(ask.steps)}"
    return df, ev, meta, text, streams, phases, dict(info, asked=[q for q, _ in ask.asked])


def test_replay_nine_blocks(subject=1):
    """Without sensors: 144421 re-cut to the nine blocks of 26 Nov, streamed through the manual mode with the exact
    protocol of notebook 01 for ``SUBJECT = subject``, then notebook 02c on the files the recorder wrote. Checks the
    recorder (nothing lost, events as triggered, static_pose on Enter, pose after swing_left and before every block,
    subject in the file name, the banner and the pre-roll prompt, the lab's Vicon names), the labels and noise floor
    (normal_pre / normal_post), the fault sites and that every block is analysed. STS_KEEP=<folder> keeps the 02c
    output (plots) there."""
    if not ts._sts_available():
        return
    mg = importlib.import_module("make_golden")
    before = ts.raw_snapshot()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "raw").mkdir()
        t_real = time.monotonic()
        df, ev, meta, text, streams, phases, info = replay_nine_blocks(tmp / "raw", subject=subject)
        t_real = time.monotonic() - t_real
        stem = next((tmp / "raw").glob("*_meta.json")).name[:-len("_meta.json")]
        sid = f"subject0{subject}"
        lab = {p: pair[subject - 1] for p, pair in LAB_VICON.items()}
        assert stem.endswith("_" + sid) and meta["subject"] == sid, (stem, meta["subject"])
        assert text.lstrip().startswith("=" * 78 + f"\n  SUBJECT: {sid}   |   first Vicon file: {lab['static_pose']}"), text[:300]
        assert info["asked"][0] == (f"Enter = start the protocol (SUBJECT: {sid}, first Vicon file: {lab['static_pose']}, first "
                                    f"block: {lab['sit_to_stand_normal_pre']}), a = abort: "), info["asked"][0]
        # --- recorder: every sample delivered is in the file, per sensor, in order
        emitted = sum(s.emitted for s in streams)
        assert len(df) == emitted and emitted > 0.995 * info["n_rows"], (len(df), emitted, info["n_rows"])
        for s in streams:
            want = np.array([float(r[1][2]) for r in s.rows[:s.emitted]])
            got = df.loc[df["sensor_name"] == s.device.name, "sensor_timestamp_ms"].to_numpy()
            assert len(want) == len(got) and np.allclose(want, got) and (np.diff(got) > 0).all(), s.role
        # --- events: the plan in order, a 5 s standing pose right before every block and before the end jumps
        names = list(ev["phase"])
        planned = [p[0] for p in phases]
        assert [n for n in names if n in planned] == planned and not any(n.startswith(hb.DISCARDED) for n in names)
        start, end = pd.to_datetime(ev["start"]), pd.to_datetime(ev["end"])
        for k, n in enumerate(names):
            if n.startswith(pb.BLOCK_PREFIX) or n == "sync_end":
                assert ev["origin"].iloc[k - 1] == "auto_pose" and names[k - 1].startswith("static_pose_"), (n, names[k - 1])
                # (tolerances: the replay runs 10 x faster, so a 0.1 s pause of the test process is 1 s here)
                pose_s, gap_s = (end.iloc[k - 1] - start.iloc[k - 1]).total_seconds(), (start.iloc[k] - end.iloc[k - 1]).total_seconds()
                assert abs(pose_s - POSE_S) < 2.5 and gap_s < 0.5, (n, pose_s, gap_s)
        dur = dict(zip(names, (end - start).dt.total_seconds()))
        for name, a, b in info["blocks"]:
            assert abs(dur[name] - (b - a - POSE_S)) < 2.5, (name, dur[name], b - a - POSE_S)
        assert meta["manual"] and meta["vicon_files"] == lab, meta["vicon_files"]
        vicon = ev.dropna(subset=["vicon_file"])
        assert dict(zip(vicon["phase"], vicon["vicon_file"])) == lab and len(vicon) == 10
        assert meta["vicon_attempts"] == {p: dict(files=[dict(file=f, start=r.start, end=r.end, discarded=False)],
                                                   counts=f) for (p, f), r in zip(lab.items(), vicon.itertuples())}
        assert all(vn.vicon_block(f).phase == p for p, f in lab.items())
        # phase 00: static_pose on its triggers (not timed), no pose between the legs, the recorder's pose after
        # swing_left, then the check
        k = names.index("swing_left")
        assert names[:k + 3] == ["pre_roll", "sync_start", "static_pose", "calib_right", "swing_right", "calib_left",
                                 "swing_left", "static_pose_2", "check"], names[:k + 3]
        assert ev["origin"].iloc[k + 1] == "auto_pose" and ev["origin"].iloc[2] == "planned" and ev["planned_s"].iloc[2] == 0
        assert abs(dur["static_pose_2"] - POSE_S) < 2.5 and (start.iloc[k + 1] - end.iloc[k]).total_seconds() < 0.5
        assert meta["pre_check"] is not None and set(meta["pre_check_rel_rms"]) >= {"R", "L", "act_above"}
        rel = meta["pre_check_rel_rms"]
        # --- analysis: notebook 02c, default hub, on the files of the recorder
        out = tmp / "out"
        ns, printed = mg.run_sts_notebook(tmp / "raw", [stem], out)
        res, o = ns["results"][stem], out / stem
        assert list(res["blocks"]["label"]) == NINE_LABELS, list(res["blocks"]["label"])
        assert list(res["blocks"]["phase"]) == [n for n, _ in NINE]
        for bad in ("no standing static_pose", "not in FAULT_SITES", "no noise floor", "WARNING"):
            assert bad not in printed, bad
        noise = pd.read_csv(o / "noise.csv")
        assert [c for c in noise.columns if c.startswith("normal") and c[6:].isdigit()] == ["normal1", "normal9"]
        cmp = pd.read_csv(o / "comparison.csv", index_col=[0, 1])
        faults = list(dict.fromkeys(cmp.index.get_level_values("fault")))
        assert faults == [f"{b} {lab}" for b, lab in enumerate(NINE_LABELS, 1) if lab != "normal"], faults
        assert cmp["noise_floor"].notna().all()
        sites = {f: sorted(cmp.loc[f][cmp.loc[f]["site"] == "yes"].index) for f in faults}
        assert sites == {f"{b} {lab}": sorted(ns["FAULT_SITES"][lab]) for b, lab in enumerate(NINE_LABELS, 1)
                         if lab != "normal"}, sites
        rot = [i for i in cmp.index if i[1].startswith("hip_rot")]
        assert rot == [("7 valgus_L", "hip_rot_L"), ("8 valgus_R", "hip_rot_R")], rot        # only where listed
        reps = res["rep_rows"].groupby(["block", "leg"]).size().unstack()
        assert (reps["R"] == reps["L"]).all() and (reps["R"] >= 7).all(), reps      # 144421: 7 in its first block
        # blocks that replay the same window give the same numbers as that window in the snapshot of 144421
        gold = pd.read_csv(ts.STS_GOLDEN / "table.csv", index_col=0)
        source = {p: b for b, p in gold["phase"].items()}
        worst = 0.0
        for b, (_, src) in enumerate(NINE, 1):
            g = gold.loc[source[src]]
            assert res["table"].at[b, "n_reps_R"] == g["n_reps_R"], (b, src)
            for c in ("knee_peak_deg R mean", "knee_peak_deg L mean", "knee_rom_deg R mean", "knee_rom_deg L mean"):
                worst = max(worst, abs(res["table"].at[b, c] - g[c]))
        assert worst < 3.0, f"knee peak / ROM of a replayed block differs by {worst:.1f} deg from its source block"
        pngs = sorted(p.name for p in o.glob("*.png"))
        for b, (name, _) in enumerate(NINE, 1):
            assert f"block{b}_{name}_standups.png" in pngs and f"block{b}_{name}_curves.png" in pngs, (b, name)
        assert "symmetry_per_block.png" in pngs and "hip_frontal_curves.png" in pngs
        cal = pd.read_csv(o / "calibration.csv", index_col=0)
        assert "calibration used" not in cal.index, "one calibration: no extra row"
        keep = os.environ.get("STS_KEEP")
        if keep:
            import shutil
            shutil.copytree(o, Path(keep) / "nine_blocks", dirs_exist_ok=True)
            for f in (tmp / "raw").glob("*_[em]*"):
                shutil.copy2(f, Path(keep))
    assert ts.raw_snapshot() == before, "the replay wrote into data/"
    print(f"replay of {STS_STEM} as nine blocks, SUBJECT = {subject} ({stem}), through the manual mode "
          f"({t_real:.0f} s): Vicon names of the lab, {len(df)} samples written = "
          f"delivered, {len(ev)} events, pre-check rel_rms R {rel['R']:.2f} / L {rel['L']:.2f} (act above "
          f"{rel['act_above']}); 02c: labels {NINE_LABELS}, noise floor blocks 1 and 9, {len(faults)} fault blocks, "
          f"reps per block {reps['R'].tolist()}, knee peak / ROM within {worst:.2f} deg of the source blocks, "
          f"{len(pngs)} plots")


def test_two_calibrations_analysis():
    """Two calibration phases per leg in the events (a first, useless attempt before the start jumps, same phase
    names): 02c uses the LAST and says so in the calibration table; every other table is identical to the snapshot."""
    if not ts._sts_available():
        return
    mg = importlib.import_module("make_golden")
    ks = ts.ks

    def add_first_attempt(ev):
        i = ev.index[ev["phase"] == "sync_start"][0]
        t = pd.to_datetime(ev.at[i - 1, "end"]) + pd.Timedelta(seconds=0.3)          # in the 10 s before the jumps
        group = []
        for phase, seconds in (("static_pose", 1.5), ("calib_right", 2.5), ("swing_right", 0.8), ("static_pose_2", 1.0),
                               ("calib_left", 2.5), ("swing_left", 0.8)):
            group.append(dict(phase=phase, start=t.isoformat(), end=(t + pd.Timedelta(seconds=seconds)).isoformat(),
                              planned_s=0, instruction="first attempt"))
            t += pd.Timedelta(seconds=seconds)
        return pd.concat([ev.loc[:i - 1], pd.DataFrame(group), ev.loc[i:]], ignore_index=True)

    before = ts.raw_snapshot()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ts.protocol_copy(tmp / "raw", add_first_attempt)
        raw_ev = ks.load_session(tmp / "raw", STS_STEM)[1]
        first, last = ks.phase_window(raw_ev, "calib_right"), ks.phase_window(pb.last_calibration(raw_ev), "calib_right")
        assert first[1] - first[0] < 3 < 25 < last[1] - last[0], "the core alone takes the first attempt"
        ns, printed = mg.run_sts_notebook(tmp / "raw", [STS_STEM], tmp / "out", FAULT_SITES=ts.STS_GOLDEN_SITES)
        new = {p.name: p.read_text() for p in (tmp / "out" / STS_STEM).glob("*.csv")}
        cal = pd.read_csv(tmp / "out" / STS_STEM / "calibration.csv", index_col=0)
    assert ts.raw_snapshot() == before
    old = {p.name: p.read_text() for p in ts.STS_GOLDEN.glob("*.csv")}
    differ = sorted(k for k in old if new[k] != old[k])
    assert differ == ["calibration.csv"], differ
    row = cal.loc["calibration used"]
    assert row["R"].startswith("attempt 2 of 2, calib_right at") and row["L"].startswith("attempt 2 of 2, calib_left at")
    gold_cal = pd.read_csv(ts.STS_GOLDEN / "calibration.csv", index_col=0)
    assert cal.drop("calibration used").astype(str).equals(gold_cal.astype(str)), "the other rows changed"
    print(f"two calibrations per leg: the last is used ({row['R']} / {row['L']}), stated in the calibration table; "
          f"the other {len(old) - 1} tables identical to the snapshot of the single calibration")


def test_replay_subject1():
    test_replay_nine_blocks(1)


def test_replay_subject2():
    test_replay_nine_blocks(2)


SLOW = (test_two_calibrations_analysis, test_replay_subject1, test_replay_subject2)
def test_input_unavailable():
    """A front end where input() cannot be read from a thread: the session stops with a clear message before any
    phase starts; it never reads input in the event loop."""
    threads = []

    def no_input(prompt):
        threads.append(threading.current_thread() is threading.main_thread())
        time.sleep(0.3)
        raise RuntimeError("raw_input was called, but this frontend does not support input requests.")
    with tempfile.TemporaryDirectory() as tmp, patched(__import__("builtins"), "input", no_input):
        df, ev, meta, text, streams = record(tmp, PLAN, manual=True, clock=FastClock(speed=1), ask=hb._ask, raw_ask=True)
    assert threads == [False], f"input() calls (True = in the event-loop thread): {threads}"
    assert meta["aborted"] and len(ev) == 0 and "does not work from a worker thread" in meta["input_error"]
    assert "STOPPED, no phase is running" in text and len(df) > 0
    print("input not available from a thread: stopped before the first phase with a message, one input() call, in a "
          "worker thread, none in the event loop")


def test_reconnect_and_stall():
    """Manual session, a sensor drops for 2.8 s (it is back before the second background try, 3 s after the first): the others keep recording, the recorder reconnects it (background
    tries, 'w' by hand), loss and return are in the meta file and the action log with their times, the status line
    shows it. A connected sensor that is silent for 1 s is warned about."""
    def setup(streams):
        streams["femur_R"].outage = (1.0, 2.8)
        streams["tibia_L"].freeze = (1.2, 1.0)
    with tempfile.TemporaryDirectory() as tmp:
        clock = FastClock(speed=1)
        at = lambda s: clock.t0 + timedelta(seconds=s)
        ask = Script(clock, [(None, ""), (at(2.5), "w"), (at(5.2), "n after the drop"), (at(6.5), "w"), (at(7.0), ""),
                             (None, "")])      # "Plan complete": Enter = save
        df, ev, meta, text, streams = record(tmp, [("sit_to_stand_normal_pre", 60, "normal")], manual=True, clock=clock,
                                             ask=ask, setup=setup, pre_check=False, pose_s=0.5)
    (c,) = meta["connection_events"]
    down = (pd.to_datetime(c["back"]) - pd.to_datetime(c["lost"])).total_seconds()
    assert c["role"] == "femur_R" and c["phase"] and 2.5 < down < 4.5 and c["tries"] >= 2, c
    acts = [a["action"] for a in meta["actions"]]
    assert acts.count("connection_lost") == acts.count("connection_back") == 1 and "stream_stalled" in acts, acts
    assert acts.index("connection_lost") < acts.index("connection_back") < acts.index("note")
    back = next(a for a in meta["actions"] if a["action"] == "connection_back")
    assert back["role"] == "femur_R" and back["by"] == "automatic" and back["time"] == c["back"]
    assert "sensor not in range" in text and "femur_R: not reconnected" in text, "'w' during the outage: a try, reported"
    assert "all sensors are connected" in text, "'w' after the return"
    assert "!! LOST: femur_R (reconnecting" in text and "femur_R RECONNECTED after" in text
    stall = [x for x in meta["stream_stalls"] if x["role"] == "tibia_L"]
    assert len(stall) == 1 and 0.8 < stall[0]["seconds"] < 1.6 and "STREAM STALLED: tibia_L" in text, meta["stream_stalls"]
    assert not [x for x in meta["stream_stalls"] if x["role"] in ("pelvis", "femur_L", "tibia_R")]
    assert list(ev["phase"])[-1] == "sit_to_stand_normal_pre" and not meta["aborted"], "the phase went on"
    n = df.groupby("role").size()
    gap = {r: np.diff(np.sort(g["sensor_timestamp_ms"].to_numpy())).max() / 1000 for r, g in df.groupby("role")}
    assert gap["pelvis"] < 0.05 and gap["femur_L"] < 0.05 and 2.5 < gap["femur_R"] < 4.5 and 0.9 < gap["tibia_L"] < 1.2, gap
    assert n["pelvis"] - n["femur_R"] > 2.5 * FS and n["femur_R"] > 2.0 * FS, n.to_dict()
    after = df[(df["role"] == "femur_R")]["sensor_timestamp_ms"].max() / 1000
    assert after > 6.0, "femur_R delivers again after the reconnect"
    print(f"sensor drop: femur_R lost for {down:.1f} s and reconnected in the background after {c['tries']} tries "
          f"('w' in between: tried, reported), the other sensors without a gap (pelvis {1000 * gap['pelvis']:.0f} ms); "
          f"silent tibia_L warned after {stall[0]['seconds']:.1f} s; loss, return, stall and note in the action log")


def test_gap_marked_invalid():
    """The analysis marks the gap of a dropped sensor invalid, as any other gap: 144421 with 3 s of femur_R removed
    inside block 2 (temp copy). The frames of the gap are invalid for all sensors and the repetitions that touch it
    are not counted."""
    if not ts._sts_available():
        return
    gold = pd.read_csv(ts.STS_GOLDEN / "table.csv", index_col=0)
    before = ts.raw_snapshot()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw = pd.read_csv(STS_RAW / f"{STS_STEM}.csv")
        ev = pd.read_csv(STS_RAW / f"{STS_STEM}_events.csv").set_index("phase")
        pc = pd.to_datetime(raw["pc_timestamp"])
        a = pd.to_datetime(ev.at["sit_to_stand_shift_R", "start"]) + pd.Timedelta(seconds=20)
        hole = (raw["role"] == "femur_R") & (pc >= a) & (pc < a + pd.Timedelta(seconds=3))
        raw[~hole].to_csv(tmp / f"{STS_STEM}.csv", index=False)
        for suffix in ("_events.csv", "_meta.json"):
            (tmp / f"{STS_STEM}{suffix}").write_text((STS_RAW / f"{STS_STEM}{suffix}").read_text())
        ctx = pb.load_pilot(tmp, STS_STEM)
        blocks = pb.block_table(ctx["events"])
        st = importlib.import_module("sts_report").SETTINGS_DEFAULT          # the repetition settings of the snapshot
        table = pb.block_metrics(ctx, blocks, sts={**pb.ks.STS, "rep_def": st["REP_DEF"],
                                                   "min_duration_s": st["MIN_REP_S"]})[1]
    assert ts.raw_snapshot() == before
    gaps = ctx["integrity"][[c for c in ctx["integrity"].columns if c.startswith("gaps_>")][0]]
    assert gaps["femur_R"] == 1 and gaps.drop("femur_R").sum() == 0, gaps.to_dict()
    invalid = ctx["t"][~ctx["valid"]]
    assert 2.8 < len(invalid) / ctx["fs"] < 3.3 and np.ptp(invalid) < 3.3, (len(invalid), np.ptp(invalid))
    assert blocks.at[2, "start_s"] < invalid.min() and invalid.max() < blocks.at[2, "end_s"]
    lost = gold.at[2, "n_reps_R"] - table.at[2, "n_reps_R"]
    assert lost >= 1 and all(table.at[b, "n_reps_R"] == gold.at[b, "n_reps_R"] for b in (1, 3, 4)), table["n_reps_R"].to_dict()
    print(f"gap of a dropped sensor (3 s of femur_R in block 2): {len(invalid) / ctx['fs']:.1f} s of frames invalid, "
          f"data-integrity gap count 1, block 2 has {table.at[2, 'n_reps_R']} repetitions instead of "
          f"{gold.at[2, 'n_reps_R']}, the other blocks as before")


SLOW = (test_gap_marked_invalid,) + SLOW
FAST = (test_vicon_names, test_input_unavailable, test_reconnect_and_stall, test_precheck_display, test_last_calibration, test_timed_mode_unchanged, test_timed_precheck_prompt,
        test_manual_commands, test_manual_countdown_and_abort, test_no_samples_lost_while_waiting)


if __name__ == "__main__":
    tests = FAST if "fast" in sys.argv else FAST + tuple(globals().get("SLOW", ()))
    before = ts.raw_snapshot()
    for test in tests:
        test()
        print(f"PASS {test.__name__}\n")
    assert ts.raw_snapshot() == before, "a recorder test wrote into data/"
