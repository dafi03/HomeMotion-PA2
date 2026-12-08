"""
sts_report.py
=============
Sit-to-stand report for notebooks 02b / 02c: one recording = blocks (normal, faults, normal) analysed with
``pilot_blocks.analyse_session`` (core ``02_knee_symmetry_analysis.py`` unchanged), then a calibration table, per-block
tables, fault-vs-normal comparison and symmetry per block. Only arranging, small tables and plots; no new method.

    res = analyse(data_dir, stem, out_dir, labels=None, affected="R")    # everything for one recording
    show_calibration(res); show_blocks(res); show_comparison(res, fault_sites); show_symmetry(res)
    show_across({stem: res, ...})
"""

import contextlib
import importlib
import io
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
pb = importlib.import_module("pilot_blocks")
ks = pb.ks

SETTINGS_DEFAULT = dict(KNEE_WRAP=False, SYNC_POINTS="start_end", POSE_WINDOW="last", REP_SEARCH="block",
                        REP_DEF="standing", MIN_REP_S=1.2, KNEE_AXES="calibration", HIP_PAIRING="auto",
                        HIP_REZERO=None, HIP_REZERO_MAX_DEG=90.0, HIP_ROM_MIN_FRAC=None, HIP_KNEE_MIN_R=None,
                        NOT_VALIDATED=())
# HIP_REZERO: per recording, overrides the hub's HIP_REZERO (None = the hub's value); "per_block" = re-zero a block only
# if the heading it removes is below HIP_REZERO_MAX_DEG (a larger heading cannot be removed as a rotation about the
# pelvis vertical: it turns the hip flexion over), report per hip and block. NOT_VALIDATED: quantities (name
# prefixes of QUANTITIES / SITE_QUANTITIES / SIGNED_VALUES, e.g. "hip_add") whose fault results are shown but marked
# and kept out of the verdict (column "verdict"); empty = no such column (output unchanged).
NOT_VALIDATED_REASON = "not validated (IMU-Vicon agreement poor)"
# Plausibility of the hip values per block and leg (no reference data), a block is "not valid" if
#   HIP_ROM_MIN_FRAC: its hip ROM is below this fraction of the same hip's median ROM over all its blocks, or
#   HIP_KNEE_MIN_R:   its hip flexion correlates with the knee flexion of the same leg below this over the block (in a
#                     sit-to-stand both flex together; catches a turned-over hip)  (None = rule off).
# Flagged blocks are kept out of the hip SI, the across-recordings plot / table and the pooled Bland-Altman, and marked
# in the tables (columns hip_valid, verdict).
# REP_DEF "standing" (default since 27 Nov): a repetition is standing -> sit down -> stand up -> standing, so a block that
# starts and ends standing (26 Nov protocol: 6 sit-to-stands per block) gives all its sit-to-stands; "seated" (before):
# seated -> standing -> seated, one fewer. MIN_REP_S 1.2 s (core default 1.5 s): on 26 Nov the subjects moved without
# the 2 s pauses, ~1.9 s per cycle, and the standing cycle trimmed to the still points lasts 1.45-1.9 s.
BACK_FRONT_NOTE = ("Note: `back_front` is the frontal tilt of the sacrum sensor (lower-back tilt), not pelvic obliquity: "
                   "it includes lumbar side-bending and soft-tissue movement of the sensor, so its range can be larger "
                   "than Vicon's pelvic obliquity (section 5, `vicon/pelvis_frontal_sign.csv`, imu / vicon range).")
SHANK_SYNC = "thigh"                 # as section 8 of 02a: the shank sensors take the delay of their thigh sensor
COLORS = {"R": "#2a78d6", "L": "#eb6834"}
FAULT_COLOR, NORMAL_COLOR = "#d62728", "0.25"
N_POINTS = 101                       # time-normalised curves: 0-100 % of the repetition (x_label)
X_LABEL = "% of repetition (seat-off → standing → seated)"           # REP_DEF "seated"
X_LABEL_STANDING = "% of repetition (0 % standing → sit down → stand up → 100 % standing)"


def x_label(res):
    """Axis label of the time-normalised curves for the repetition definition of ``res``."""
    return X_LABEL_STANDING if res.get("settings", SETTINGS_DEFAULT)["REP_DEF"] == "standing" else X_LABEL

# quantity -> (signal, leg whose rep windows are used, per-rep value for the dots, per-rep value in the table, label)
QUANTITIES = {
    "knee_flex_R": (lambda c: c["knee"]["R"], "R", "knee_peak_deg", "knee_rom_deg", "knee flexion R"),
    "knee_flex_L": (lambda c: c["knee"]["L"], "L", "knee_peak_deg", "knee_rom_deg", "knee flexion L"),
    "hip_flex_R": (lambda c: c["hip"]["R"][:, 0], "R", "hip_peak_deg", "hip_peak_deg", "hip flexion R"),
    "hip_flex_L": (lambda c: c["hip"]["L"][:, 0], "L", "hip_peak_deg", "hip_peak_deg", "hip flexion L"),
    "hip_add_R": (lambda c: c["hip"]["R"][:, 1], "R", "hip_add_peak_deg", "hip_add_peak_deg", "hip adduction R"),
    "hip_add_L": (lambda c: c["hip"]["L"][:, 1], "L", "hip_add_peak_deg", "hip_add_peak_deg", "hip adduction L"),
    "back_sag": (lambda c: c["back"][:, 0], "R", "back_sag_peak_deg", "back_sag_peak_deg", "lower back sagittal (forward +)"),
    "back_front": (lambda c: c["back"][:, 1], "R", "back_front_peak_deg", "back_front_peak_deg",
                   "lower back frontal (right +)"),
}
# compared only for a fault whose FAULT_SITES lists them (hip rotation: about the vertical, drifts with the heading)
SITE_QUANTITIES = {
    "hip_rot_R": (lambda c: c["hip"]["R"][:, 2], "R", "hip_rot_peak_deg", "hip_rot_peak_deg", "hip internal rotation R"),
    "hip_rot_L": (lambda c: c["hip"]["L"][:, 2], "L", "hip_rot_peak_deg", "hip_rot_peak_deg", "hip internal rotation L"),
    # hip adduction judged by its minimum (= most abducted), e.g. the unloaded leg in a weight shift
    "hip_abd_R": (lambda c: c["hip"]["R"][:, 1], "R", "hip_add_min_deg", "hip_add_min_deg",
                  "hip adduction R (minimum = abduction)"),
    "hip_abd_L": (lambda c: c["hip"]["L"][:, 1], "L", "hip_add_min_deg", "hip_add_min_deg",
                  "hip adduction L (minimum = abduction)"),
}
ALL_QUANTITIES = {**QUANTITIES, **SITE_QUANTITIES}
SI_KEYS = ("knee_peak_deg", "knee_rom_deg", "hip_peak_deg", "hip_rom_deg", "knee_vel_peak_dps")   # = pb.METRICS


def _display(x):
    try:
        from IPython.display import display
    except ImportError:
        display = print
    display(x)


def _line(text):
    """One short Markdown line (above a plot or table)."""
    try:
        from IPython.display import Markdown, display
        display(Markdown(text))
    except ImportError:
        print(text)


@contextmanager
def save_on_show(*paths, dpi=110):
    """Save the current figure when the plotting code calls ``plt.show()``: the first call to ``paths[0]``, the second
    to ``paths[1]``, ... (the inline backend closes the figure in ``show``, so ``plt.gcf()`` afterwards is empty).
    For ``plot_rep_curves`` and notebook 01's ``plot_overview``, which show but do not save."""
    import matplotlib.pyplot as plt
    original, calls = plt.show, iter(paths)

    def grab(*args, **kwargs):
        path = next(calls, None)
        if path is not None:
            plt.gcf().savefig(path, dpi=dpi)
        original(*args, **kwargs)

    plt.show = grab
    try:
        yield
    finally:
        plt.show = original


# =============================================================================
# Recordings: which ones are complete, block labels
# =============================================================================

def is_complete(data_dir, stem):
    """Data and events files exist, and the events contain sit-to-stand blocks and ``sync_end`` (not aborted)."""
    ev = Path(data_dir) / f"{stem}_events.csv"
    if not (Path(data_dir) / f"{stem}.csv").exists() or not ev.exists():
        return False
    phases = set(pd.read_csv(ev)["phase"])
    return "sync_end" in phases and any(str(p).startswith(pb.BLOCK_PREFIX) for p in phases)


def latest_complete(data_dir):
    """Stem of the most recent complete recording in ``data_dir`` (stems sort by date and time)."""
    stems = sorted(p.name[:-len("_events.csv")] for p in Path(data_dir).glob("session_*_events.csv"))
    done = [s for s in stems if is_complete(data_dir, s)]
    if not done:
        raise FileNotFoundError(f"no complete recording in {data_dir}")
    return done[-1]


def block_label(phase):
    """sit_to_stand -> normal, sit_to_stand_normal_2 / _normal_pre / _normal_post -> normal, sit_to_stand_shift_R ->
    shift_R, sit_to_stand_shift_R_2 -> shift_R."""
    rest = re.sub(r"_\d+$", "", phase[len(pb.BLOCK_PREFIX):].lstrip("_"))
    return "normal" if rest in ("", "normal", "normal_pre", "normal_post") else rest


def labels_from_meta(meta, phases):
    """Block labels from the planned phases in ``_meta.json``; checked against the recorded block phases. A manual
    session (phases repeated, skipped or inserted on the day): from the recorded phases themselves."""
    if meta.get("manual"):
        return [block_label(p) for p in phases]
    planned = [p[0] for p in meta.get("phases", []) if p[0].startswith(pb.BLOCK_PREFIX)]
    if planned != list(phases):
        raise ValueError(f"blocks in _meta.json {planned} differ from the recorded blocks {list(phases)}")
    return [block_label(p) for p in planned]


def recorded_labels(data_dir, stem, labels=None):
    """Block labels in recording order (``labels`` if given, else from ``_meta.json``) for the block phases of the
    events file (same order as ``pb.block_table``)."""
    events = pb.last_calibration(pd.read_csv(Path(data_dir) / f"{stem}_events.csv"))
    phases = [p for p in events["phase"] if str(p).startswith(pb.BLOCK_PREFIX)]
    if labels:
        if len(labels) != len(phases):
            raise ValueError(f"{len(labels)} labels for {len(phases)} blocks {phases}")
        return list(labels)
    return labels_from_meta(json.loads((Path(data_dir) / f"{stem}_meta.json").read_text()), phases)


# =============================================================================
# One recording
# =============================================================================

def analyse(data_dir, stem, out_dir, labels=None, affected="R", hip_rezero=True, settings=None):
    """``pb.analyse_session`` (saves its CSV / PNG in ``out_dir``) plus labels, time-normalised curves per repetition
    and hip adduction at mid-rise (``add_midrise``). ``labels``: block labels in order; None = from ``_meta.json``.
    ``hip_rezero``: all hip angles heading-re-zeroed at each block start (``rezeroed``); the as-is result stays in
    ``res["asis"]``, and the re-zeroed repetition rows and block table are saved as ``*_hip_rezeroed.csv``.
    ``settings``: deviations from the protocol, passed to ``pb.analyse_session``: {"KNEE_WRAP": bool, "SYNC_POINTS":
    "start_end" | "all_jumps", "POSE_WINDOW": "last" | "stillest", "REP_SEARCH": "block" | "pose", "REP_DEF":
    "standing" | "seated", "MIN_REP_S": s, "KNEE_AXES": "calibration" | "blocks", "HIP_PAIRING": "auto" |
    "tiebreak", "HIP_REZERO": None | bool | "per_block", "HIP_REZERO_MAX_DEG": deg, "HIP_ROM_MIN_FRAC": None |
    fraction, "HIP_KNEE_MIN_R": None | r, "NOT_VALIDATED": [quantity prefixes]}; None or a missing key =
    ``SETTINGS_DEFAULT``."""
    out_dir = Path(out_dir)
    labels = recorded_labels(data_dir, stem, labels)
    normals = [b for b, lab in enumerate(labels, start=1) if lab == "normal"]
    if len(normals) < 2:
        print(f"{stem}: {len(normals)} normal block(s) in {labels}: no noise floor (needs a first and a last normal "
              "block); noise_floor, beyond_noise and the *_interp columns stay empty.")
    st = {**SETTINGS_DEFAULT, **(settings or {})}
    unknown = set(st) - set(SETTINGS_DEFAULT)
    if unknown:
        raise ValueError(f"unknown setting(s) {sorted(unknown)}; known: {list(SETTINGS_DEFAULT)}")
    res = pb.analyse_session(data_dir, stem, out_dir, name=stem[8:23], affected=affected, shank_sync=SHANK_SYNC,
                             normals=normals, knee_wrap=st["KNEE_WRAP"], sync_points=st["SYNC_POINTS"],
                             pose_window=st["POSE_WINDOW"], rep_search=st["REP_SEARCH"], rep_def=st["REP_DEF"],
                             min_rep_s=st["MIN_REP_S"], knee_axes=st["KNEE_AXES"], hip_pairing=st["HIP_PAIRING"])
    res["settings"] = st
    changed = {k: v for k, v in st.items() if v != SETTINGS_DEFAULT[k]}
    if changed:                                          # only for recordings that differ from the defaults (read by 03_Results)
        pd.DataFrame([dict(setting=k, value=v, default=SETTINGS_DEFAULT[k]) for k, v in changed.items()]).to_csv(
            out_dir / "settings.csv", index=False)
    if st["HIP_REZERO"] is not None:
        hip_rezero = st["HIP_REZERO"] if st["HIP_REZERO"] == "per_block" else bool(st["HIP_REZERO"])
    blocks = res["blocks"]
    blocks["label"] = labels
    res.update(out=out_dir, data_dir=Path(data_dir), affected=affected, curves=rep_curves(res["ctx"], res["rep_rows"], blocks.index),
               hip_rezero=False)
    if hip_rezero:
        res = rezeroed(res, max_deg=st["HIP_REZERO_MAX_DEG"] if hip_rezero == "per_block" else None)
        if hip_rezero == "per_block":
            res["heading_removed"].to_csv(out_dir / "hip_rezero_per_block.csv")
        res["rep_rows"].to_csv(out_dir / "repetition_metrics_hip_rezeroed.csv", index=False)
        res["table"].to_csv(out_dir / "table_hip_rezeroed.csv")
    if st["HIP_ROM_MIN_FRAC"] is not None or st["HIP_KNEE_MIN_R"] is not None:
        res = hip_validity(res, st["HIP_ROM_MIN_FRAC"], st["HIP_KNEE_MIN_R"])
        res["hip_validity"].to_csv(out_dir / "hip_validity.csv")
        res["table"].to_csv(out_dir / ("table_hip_rezeroed.csv" if hip_rezero else "table_hip_flagged.csv"))
    return add_midrise(res)


def rep_curves(ctx, rep_rows, blocks=()):
    """{(block, quantity): (n_reps, N_POINTS)} time-normalised curves, same windows and interpolation as the curve
    index of ``exercise_metrics``. ``blocks``: block numbers that get an empty (0, N_POINTS) array when they have no
    repetition."""
    tw, out = ctx["tw"], {}
    x_new = np.linspace(0, 1, N_POINTS)
    for q, (sig, leg, *_) in ALL_QUANTITIES.items():
        y = sig(ctx)
        for b, g in rep_rows[rep_rows["leg"] == leg].groupby("block"):
            rows = []
            for _, r in g.iterrows():
                i0, i1 = np.searchsorted(tw, [r.t_start_s, r.t_end_s])
                seg = y[i0:i1 + 1]
                rows.append(np.interp(x_new, np.linspace(0, 1, len(seg)), seg))
            out[b, q] = np.array(rows)
        for b in blocks:
            out.setdefault((b, q), np.empty((0, N_POINTS)))
    return out


def normal_blocks(res):
    return [b for b, lab in res["blocks"]["label"].items() if lab == "normal"]


def fault_blocks(res):
    return [b for b, lab in res["blocks"]["label"].items() if lab != "normal"]


signed_extreme = lambda x: x[np.argmax(np.abs(x))]       # the value farthest from 0, with its sign

# per-repetition values that the core does not compute: column -> (signal(ctx, leg), value of the repetition window)
EXTRA_VALUES = {
    "hip_rot_peak_deg": (lambda c, leg: c["hip"][leg][:, 2], np.max),
    "hip_rot_min_deg": (lambda c, leg: c["hip"][leg][:, 2], np.min),
    "hip_rot_extreme_deg": (lambda c, leg: c["hip"][leg][:, 2], signed_extreme),
    "hip_add_min_deg": (lambda c, leg: c["hip"][leg][:, 1], np.min),
    "hip_add_extreme_deg": (lambda c, leg: c["hip"][leg][:, 1], signed_extreme),
    "back_front_max_deg": (lambda c, leg: c["back"][:, 1], np.max),
    "back_front_min_deg": (lambda c, leg: c["back"][:, 1], np.min),
}


def per_rep(res, block, column, leg):
    """Per-repetition values of one block and leg: a column of the repetition rows, or one of ``EXTRA_VALUES``
    computed on the same repetition windows (seat-off to seated)."""
    r = res["rep_rows"]
    r = r[(r["block"] == block) & (r["leg"] == leg)]
    if column in r:
        return r[column].to_numpy(float)
    signal, value = EXTRA_VALUES[column]
    tw, y = res["ctx"]["tw"], signal(res["ctx"], leg)
    idx = np.searchsorted(tw, r[["t_start_s", "t_end_s"]].to_numpy(float))
    return np.array([value(y[i0:i1 + 1]) for i0, i1 in idx], float)


# =============================================================================
# Part 1: calibration
# =============================================================================

def raw_overview(res):
    """Notebook 01's overview: per-sensor sanity check of the whole file and the gyro / jump plots."""
    hb = importlib.import_module("01_session_recording")
    df, events, meta = hb.load_session(res["data_dir"], res["stem"])
    table = hb.sanity_check(df, meta.get("sampling_rate_hz", 104))
    return df, events, meta, table


def rate_note(table, fs):
    """One sentence per sensor with clearly fewer samples (< 99 % of the median): lost packets or a lower rate?"""
    med = table["samples"].median()
    notes = []
    for role, r in table[table["samples"] < 0.99 * med].iterrows():
        cause = (f"{r.gaps} gaps (lost packets)" if r.gaps else
                 f"no gap > 1.5 samples (max {r.max_gap_ms:.1f} ms): a lower sampling rate, not lost packets")
        notes.append(f"{role}: {100 * (1 - r.samples / med):.1f} % fewer samples than the median sensor, "
                     f"{r.eff_rate_hz:.1f} Hz instead of {fs:.0f} Hz; {cause}.")
    return notes or ["All sensors have the same number of samples (within 1 %)."]


def calibration_table(res, raw_table, limits=ks.GATE, max_gap_s=0.1):
    """``session_checks`` (post) with the analysis sync, without the repetition counts, plus info rows; the column
    ``at recording (meta)`` holds the recorder's status where it differs."""
    ctx = res["ctx"]
    stillest = ctx.get("pose_window", "last") != "last"
    knee_q = ctx["knee_q"]
    if stillest:          # POSE_WINDOW "stillest": tilt and knee drift in the same pose windows as the tilt plot
        tilt, knee_w = pb.pose_tail(ctx)
        knee_q = {l: {**q, "drift_deg": float(knee_w.loc[f"knee {l}"].abs().max())} for l, q in knee_q.items()}
    else:
        tilt = ks.sensor_tilt_change(ctx["acc"], ctx["t"], ctx["events"])
    counts = pd.DataFrame(columns=["R", "L", "expected"],
                          index=pd.MultiIndex.from_tuples([], names=["part", "exercise"]))
    table, _ = ks.session_checks(limits, ctx["integrity"], ctx["sync"], knee_q, tilt, max_gap_s,
                                 ctx["hip_q"], counts, stage="post")
    table = table.drop([c for c in table.index if c.endswith("repetition count")])
    table["criterion"] = table["criterion"].astype(str)
    if stillest:
        for c in ("knee standing-pose drift", "sensor tilt change"):
            table.at[c, "criterion"] += "; stillest window of each pose"
    win = "stillest window" if stillest else "last 2 s"
    sync, pc, bias, drift = ctx["sync"], res["pose_checks"], res["bias"], res["hip_drift"]
    legs = {l: (f, t) for l, (f, t, _) in ks.LEGS.items()}
    fmt = lambda d, f="{:.1f}": {l: v if isinstance(v, str) else f.format(v) for l, v in d.items()}
    info = []

    def row(name, criterion, values, status="-"):
        info.append(dict(check=name, criterion=criterion, **fmt(values), status=status))

    row("sample rate femur / tibia", f"Hz, nominal {ctx['fs']:.0f}; gaps > 1.5 samples",
        {l: f"{raw_table.at[f, 'eff_rate_hz']:.1f} / {raw_table.at[t, 'eff_rate_hz']:.1f} Hz, "
            f"{raw_table.at[f, 'gaps'] + raw_table.at[t, 'gaps']} gaps" for l, (f, t) in legs.items()})
    row("sync: shank - thigh jump delay", "ms, start / end; not applied (shank_sync='thigh')",
        {l: " / ".join(f"{sync.at[t, c] - sync.at[f, c]:.1f}" for c in ("sync_start_delay_ms", "sync_end_delay_ms"))
         for l, (f, t) in legs.items()})
    row("sync: clock drift femur / tibia", "ppm against the pelvis",
        {l: f"{sync.at[f, 'drift_ppm']:.0f} / {sync.at[t, 'drift_ppm']:.0f}" for l, (f, t) in legs.items()})
    tl = {l: max(pc[f"tilt {f}"].max(), pc[f"tilt {t}"].max()) for l, (f, t) in legs.items()}
    row(f"pose tilt femur / tibia, {win}", f"max over the poses (deg), warning > {limits['max_tilt_deg']}",
        {l: f"{pc[f'tilt {f}'].max():.1f} / {pc[f'tilt {t}'].max():.1f}" for l, (f, t) in legs.items()},
        "PASS" if max(tl.values()) <= limits["max_tilt_deg"] else
        "WARN (" + ", ".join(l for l, v in tl.items() if v > limits["max_tilt_deg"]) + ")")
    p = pc["tilt pelvis"].max()
    row(f"pose tilt pelvis, {win}", f"max over the poses (deg), warning > {limits['max_tilt_deg']}",
        {l: p for l in legs}, "PASS" if p <= limits["max_tilt_deg"] else "WARN")
    kn = {l: pc[f"knee {l} vs ref"].abs().max() for l in legs}
    row(f"knee angle in the poses, {win}", f"max |angle| vs static_pose (deg), warning > {limits['max_static_deg']}",
        kn, "PASS" if max(kn.values()) <= limits["max_static_deg"] else
        "WARN (" + ", ".join(l for l, v in kn.items() if v > limits["max_static_deg"]) + ")")
    ch = bias["change_vs_static_pose"]
    row("gyro bias change pelvis / femur", "max change vs static_pose over the poses (deg/s)",
        {l: f"{ch.xs('pelvis').max():.2f} / {ch.xs(f).max():.2f}" for l, (f, _) in legs.items()})
    row("hip heading drift at the poses", "max |heading| vs static_pose (deg); hip rotation not usable beyond it",
        {l: drift.loc[l, "heading_deg"].abs().max() for l in legs})
    attempts = ctx.get("calibration_attempts", {})
    if any(n > 1 for n in attempts.values()):       # only then: a recording with one calibration keeps its table
        ev = ctx["events"].set_index("phase")
        row("calibration used", "the LAST calibration phase of the leg (earlier attempts: discarded_*, not used)",
            {l: f"attempt {attempts[l]} of {attempts[l]}, {c} at {ev.at[c, 'start_s']:.0f} s"
             for l, (_, _, c) in ks.LEGS.items()})
    out = pd.concat([table, pd.DataFrame(info).set_index("check")])
    meta = ctx["meta"].get("pre_check") or {}
    out["at recording (meta)"] = [meta[c] if c in meta and meta[c] != s else "" for c, s in out["status"].items()]
    return out


def show_calibration(res):
    """Part 1 for one recording: overview plots of the whole file, sample-rate note, calibration table, tilt and hip
    heading drift plots."""
    ctx, out, stem = res["ctx"], res["out"], res["stem"]
    df, events, meta, raw_table = raw_overview(res)
    _line(f"**{stem}**: gyroscope magnitude of the whole recording (phases shaded) and the jumps of the two sync phases "
          "(PC clock, before synchronisation).")
    with save_on_show(out / "overview_gyro.png", out / "overview_sync.png"):
        importlib.import_module("01_session_recording").plot_overview(df, events, meta)
    _line("Samples per sensor in the whole file (incl. pre-roll):")
    _display(raw_table)
    raw_table.to_csv(out / "samples_per_sensor.csv")
    for note in rate_note(raw_table, ctx["fs"]):
        print(note)
    _line(f"Calibration checks (sync as in the analysis: shank_sync='{SHANK_SYNC}'); "
          "`at recording (meta)` = the recorder's status where it differs.")
    table = calibration_table(res, raw_table)
    _display(table)
    table.to_csv(out / "calibration.csv")
    which = "the last 2 s" if ctx.get("pose_window", "last") == "last" else "the stillest window (pose_window)"
    _line(f"Sensor tilt change in {which} of each standing pose against static_pose (sensor moved on the body?).")
    pb.quality_snapshot(ctx, out, show=True)
    _line("Hip heading drift at the poses (rotation about the vertical, not corrected by gravity).")
    pb.plot_hip_drift(ctx, res["hip_drift"], out, show=True)



# =============================================================================
# Part 2: blocks
# =============================================================================

KNEE_SWING_WARN = 0.9      # knee swing check: warn below this fraction of the swing seen by gravity (display only)


def knee_swing(ctx, blocks, still_dps=30.0):
    """Per block and leg: slope of the analysis knee angle against the knee angle from gravity alone (the
    accelerometer part of ``ks.knee_angle``: shank minus thigh pitch about the knee axes, 3 Hz, zero at static_pose),
    fitted on the samples where both sensors of the leg turn slower than ``still_dps`` (gravity is valid there).
    1 = the analysis knee shows the full swing; clearly below 1 = the knee axes miss part of the flexion (bad
    calibration): knee peak / ROM too small and the seated / standing zones of the rep detection not reached.
    Display only: the analysis is not changed by it. With ``REP_SEARCH="pose"`` it still reads the block phase
    (``phase_start_s``), not the pose before it: after the jumps before a block the fused angle carries a leftover of
    the impacts for a few seconds (pose 5-15 deg against 0-6 deg from gravity), which would lower the slope."""
    w, fs, tw = ctx["w"], ctx["fs"], ctx["tw"]
    if "phase_start_s" in blocks.columns:
        blocks = blocks.assign(start_s=blocks["phase_start_s"])
    inb = np.zeros(len(tw), bool)
    for _, blk in blocks.iterrows():
        inb |= (tw >= blk.start_s) & (tw <= blk.end_s)
    out = pd.DataFrame(index=blocks.index, columns=["R", "L"], dtype=float)
    for leg, (femur, tibia, _) in ks.LEGS.items():
        j1, j2 = ctx["axes"][leg]
        a1, a2 = ctx["acc"][femur][w["win"]], ctx["acc"][tibia][w["win"]]
        grav = np.degrees(np.unwrap(ks.plane_angle(ks.lowpass(a2, fs, 3), j2) - ks.plane_angle(ks.lowpass(a1, fs, 3), j1)))
        grav -= grav[w["ref"]].mean()
        if ctx.get("knee_wrap"):                               # the same whole-turn slips removed as in the angle
            grav -= 360.0 * ks.acc_turn_slips(np.radians(grav), fs)[0]
        knee = ctx["knee"][leg]
        if np.corrcoef(grav[inb], knee[inb])[0, 1] < 0:
            grav = -grav
        rate = np.maximum(np.linalg.norm(ctx["gyro"][femur][w["win"]], axis=1),
                          np.linalg.norm(ctx["gyro"][tibia][w["win"]], axis=1))
        still = np.degrees(rate) < still_dps
        for b, blk in blocks.iterrows():
            m = (tw >= blk.start_s) & (tw <= blk.end_s) & still
            if m.sum() > fs and np.ptp(grav[m]) > 20:          # at least 1 s still and some knee bend
                out.at[b, leg] = np.polyfit(grav[m], knee[m], 1)[0]
    return out


def block_report(res):
    """Per block, for a recording analysed with non-default settings: repetitions found (flagged, started in the pose
    before the block), knee swing check per leg, and the hip re-zero window (pose, window relative to the pose start,
    length, stillness mean / max, still)."""
    blocks, reps = res["blocks"], res["reps"]
    swing = knee_swing(res["ctx"], blocks)
    rz = rezero_report(res)
    rows = []
    for b, blk in blocks.iterrows():
        r = reps[reps["block"] == b] if len(reps) else reps
        row = dict(block=b, label=blk.label, reps=len(r), flagged=int(r["flagged"].sum()) if len(r) else 0,
                   started_in_pose=int(r["starts_in_pose"].sum()) if "starts_in_pose" in r else np.nan,
                   knee_swing_R=swing.at[b, "R"], knee_swing_L=swing.at[b, "L"])
        row.update({f"rezero_{k}": v for k, v in rz.loc[b].items() if k != "label"})
        rows.append(row)
    return pd.DataFrame(rows).set_index("block")


def show_deviations(res):
    """Section "Deviations from the protocol" of 02c for one recording: the settings, and with non-default ones their
    reports (knee wrap events, jump sync, per-block repetitions / knee swing / re-zero window). Tables are saved in
    ``res["out"]`` only for non-default settings (nothing is written with the defaults)."""
    st, ctx, out = res.get("settings", SETTINGS_DEFAULT), res["ctx"], res["out"]
    changed = {k: v for k, v in st.items() if v != SETTINGS_DEFAULT[k]}
    _line(f"**{res['stem']}**: settings {st}" + ("" if changed else " (all defaults: nothing to report)"))
    if not changed:
        return
    if st["KNEE_WRAP"]:
        ev = ctx["knee_wrap_events"]
        ch = ev[ev["changed"]] if len(ev) else ev
        _line(f"Knee wrap: {len(ch)} slip(s) of whole turns removed ({len(ev) - len(ch)} excursions past 180 deg with "
              "net 0 turns left as they are). Expected only in the gaps between the phases (jumps).")
        if len(ch):
            _display(ch.round(2))
        for _, e in ch[ch["flag"]].iterrows():
            print(f"WARNING knee wrap inside a {e.inside}: {e.leg} {e.start_s:.1f}-{e.end_s:.1f} s ({e.where}), "
                  f"{e.net_turns:+d} turn(s)")
    if res.get("hip_rezero") == "per_block":
        h = res["heading_removed"].reset_index()
        _line(f"Hip heading re-zero per block (HIP_REZERO 'per_block'): a block is re-zeroed only if the heading it "
              f"removes is below {st['HIP_REZERO_MAX_DEG']:g} deg; per hip and block the heading and whether it was "
              "applied.")
        _display(h.pivot(index="block", columns="leg", values=["heading_removed_deg", "applied"]).round(1))
    if "hip_validity" in res:
        _line(f"Hip plausibility (no reference data): ROM below {st['HIP_ROM_MIN_FRAC']} of the hip's median ROM, or "
              f"hip-knee flexion r below {st['HIP_KNEE_MIN_R']}; 'not valid' blocks are kept out of the hip SI, the "
              "across-recordings plot and the pooled Bland-Altman.")
        _display(res["hip_validity"].reset_index().pivot(index="block", columns="leg",
                                                         values=["ratio", "hip_knee_r", "flagged_by"]).round(2))
    if st["HIP_PAIRING"] != "auto":
        _line("Hip axis pairing (relative sign of the hip axes): gravity tilt error, and below the pairing-ratio gate the "
              "tie-breaker (seated hip flexion peak > 40 deg, positive correlation with the knee); no reference data.")
        _display(ctx["hip_pairing_report"].round(2))
    if st["SYNC_POINTS"] != "start_end":
        _line(f"Sync with the block jumps: {ctx['sync_note']}")
        j = ctx["block_jumps"]
        cols = ["phase", "status", "other_jumps", "vicon_file"] + [c for c in j.columns if c.startswith("landing_")
                                                                    and c.endswith("_s")]
        _display(j[cols].round(2))
        _display(ctx["sync_sets"].round(2))
        _display(ctx["sync_fit"].round(2))
    rep_ = block_report(res)
    _line("Per block: repetitions (flagged, started in the pose before the block), knee swing check, and the window "
          "of the hip heading re-zero (relative to the pose start; stillness = max |gyro| over the sensors, deg/s).")
    _display(rep_.round(2))
    rep_.to_csv(out / "deviations_per_block.csv")


def knee_swing_lines(swing, labels, warn=KNEE_SWING_WARN):
    """Warning lines for the blocks where a leg's knee swing is below ``warn`` (empty list: none)."""
    lines = []
    for b, row in swing.iterrows():
        low = [f"{leg} {v:.2f}" for leg, v in row.items() if np.isfinite(v) and v < warn]
        if low:
            lines.append(f"WARNING knee swing block {b} ({labels[b]}): {', '.join(low)} (below {warn}): the knee angle "
                         "shows only that fraction of the flexion seen by gravity (knee axes of the calibration); knee "
                         "peak / ROM too small, repetitions can be missed. Recalibrate / re-strap at the next chance.")
    return lines


BLOCK_METRICS = ("knee_peak_deg", "knee_rom_deg", "knee_vel_peak_dps", "hip_peak_deg", "hip_rom_deg", "hip_add_peak_deg",
                 "back_sag_peak_deg", "back_front_peak_deg", "rise_s", "duration_s", "sparc")


def block_numbers(res, b):
    """Per-block numbers: mean and SD over the repetitions per leg (lower back: one segment, shown once)."""
    r = res["rep_rows"][res["rep_rows"]["block"] == b]
    g = r.groupby("leg")[list(BLOCK_METRICS)].agg(["mean", "std"]).reindex(["R", "L"])   # no reps: NaN rows
    out = pd.DataFrame({f"{leg} {name}": g.loc[leg].xs(stat, level=1) for leg in ("R", "L")
                        for name, stat in (("mean", "mean"), ("SD", "std"))})
    out.loc[[m for m in BLOCK_METRICS if m.startswith("back_")], ["L mean", "L SD"]] = np.nan
    n = r.groupby("leg").size()
    reps = pd.DataFrame([[n.get("R", 0), np.nan, n.get("L", 0), np.nan]], columns=out.columns, index=["repetitions"])
    return pd.concat([reps, out])


def show_blocks(res):
    """Part 2 for one recording: per block the stand-up plot, the angle curves and the per-block numbers; then the hip
    adduction / rotation mean curves of all blocks."""
    ctx, out, blocks = res["ctx"], res["out"], res["blocks"]
    swing = knee_swing(ctx, blocks)
    _line(f"Knee swing check (display only): analysis knee angle against the knee angle from gravity, per block; 1 = "
          f"full swing, warning below {KNEE_SWING_WARN}.")
    _display(swing.round(2).rename_axis("block").T)
    for line in knee_swing_lines(swing, blocks["label"]):
        print(line)
    for b, blk in blocks.iterrows():
        s = res["standup_summary"].loc[b]
        flagged = int(res["reps"].loc[res["reps"]["block"] == b, "flagged"].sum())
        if "other_not_a_rep" in s:              # standing cycle
            _line(f"**{res['stem']}, block {b} ({blk.label})**: {s.standups} stand-ups, {s.repetitions} repetitions "
                  f"(standing -> sit down -> stand up -> standing; {flagged} flagged), {s.other_not_a_rep} first / last "
                  f"/ too short and {s.partial_not_a_rep} partial stand-ups (not a repetition); starts {s.starts}, ends "
                  f"{s.ends}. Knee angles over the block, every stand-up marked:")
        else:
            _line(f"**{res['stem']}, block {b} ({blk.label})**: {s.standups} stand-ups, {s.repetitions} repetitions "
                  f"({flagged} flagged), {s.final_not_a_rep} final and {s.partial_not_a_rep} partial stand-ups (not a "
                  "repetition). Knee angles over the block, every stand-up marked:")
        pb.plot_standups(ctx, blocks.loc[[b]], res["reps"], res["standups"], res["ranges"], out, show=True)
        r = res["rep_rows"][res["rep_rows"]["block"] == b]
        point = "seated point (middle of the seated pause)" if "other_not_a_rep" in s else "standing point"
        _line(f"Block {b} ({blk.label}): knee, hip and lower-back angles over the block, and all repetitions overlaid "
              f"per joint (aligned at the {point}, mean ± SD).")
        if len(r):
            with save_on_show(out / f"block{b}_{blk.phase}_curves.png"):
                ks.plot_rep_curves(ctx["tw"], ctx["knee"], ctx["hip"], ctx["back"], r, blk.start_s, blk.end_s,
                                   ctx["fs"], COLORS, title=pb.titled(ctx, f"block {b} {blk.label}"))
        _line(f"Block {b} ({blk.label}): numbers per repetition, mean and SD.")
        table = block_numbers(res, b)
        _display(table.round(2))
        table.to_csv(out / f"block{b}_{blk.phase}_numbers.csv")
    _line("Hip adduction and internal rotation: mean curve of every block (rotation affected by heading drift).")
    pb.plot_frontal_hip(ctx, blocks, pb.frontal_hip(ctx, res["rep_rows"])[1], out, show=True, xlabel=x_label(res))


# =============================================================================
# Part 3: fault blocks against the normal blocks, symmetry
# =============================================================================

def welch_p(a, b):
    """Welch's t-test (two-sided, unequal variances) of the per-repetition values; NaN with fewer than 2 values."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return stats.ttest_ind(a, b, equal_var=False).pvalue if len(a) >= 2 and len(b) >= 2 else np.nan


def si_per_rep(res, b, metric):
    """SI (Eq. 1) of every R / L repetition pair of block ``b``, A = the affected leg."""
    A = res["affected"]
    B = "L" if A == "R" else "R"
    r = res["rep_rows"][res["rep_rows"]["block"] == b].pivot(index="rep", columns="leg", values=metric)
    r = r.reindex(columns=[A, B]).dropna()                      # no reps in the block: empty
    return ks.symmetry_index(r[A], r[B]).to_numpy(float)


def curve_index(res, blocks, joint):
    """Curve index (Eq. 3 style) and mean |c_A - c_B| (deg) of the mean flexion curves over the reps of ``blocks``."""
    A = res["affected"]
    B = "L" if A == "R" else "R"
    c = {leg: np.vstack([res["curves"][b, f"{joint}_flex_{leg}"] for b in blocks]).mean(axis=0) for leg in (A, B)}
    mad = np.mean(np.abs(c[A] - c[B]))
    return 100 * mad / (0.5 * (np.ptp(c[A]) + np.ptp(c[B]))), mad


def _row(fault, quantity, site, value, normal, fault_v, floor, p, n_normal="", n_fault="", **extra):
    diff = fault_v - normal
    beyond = "" if not np.isfinite(floor) else "yes" if abs(diff) > abs(floor) else "no"
    return dict(fault=fault, quantity=quantity, site=site, value=value, n_normal=n_normal, n_fault=n_fault,
                normal_mean=normal, fault_mean=fault_v, difference=diff, noise_floor=floor, p_value=p,
                beyond_noise=beyond, **extra)


# ------------------------------------------------------------------ options under test (off by default)

MIDRISE = {"hip_add_R_midrise": ("R", "hip_add_midrise_deg"), "hip_add_L_midrise": ("L", "hip_add_midrise_deg")}


def block_time(res, b):
    """Time of a block: mean event time of its repetitions (s; standing point, or seated point with REP_DEF
    "standing")."""
    return res["rep_rows"].loc[res["rep_rows"]["block"] == b, "t_event_s"].mean()


def interp_weight(res, fb, normals=None):
    """w of the straight line through the first (w = 0) and last (w = 1) normal block, at the time of block ``fb``.
    ``normals``: the normal blocks to use (None = all)."""
    n = normal_blocks(res) if normals is None else normals
    t0, t1 = block_time(res, n[0]), block_time(res, n[-1])
    return (block_time(res, fb) - t0) / (t1 - t0)


def _interp(res, fb, get, normals=None):
    """Time-interpolated normal baseline at block ``fb`` from the per-rep values ``get(block)``, and Welch's p of the
    fault reps against the normal reps moved onto that line (each normal block's reps shifted by line - block mean).
    ``normals``: the normal blocks to use (None = all)."""
    n = normal_blocks(res) if normals is None else normals
    means = {b: get(b).mean() for b in n}
    base = means[n[0]] + interp_weight(res, fb, n) * (means[n[-1]] - means[n[0]])
    moved = np.concatenate([get(b) - means[b] + base for b in n])
    fv = get(fb)
    return dict(normal_interp=base, difference_interp=fv.mean() - base if len(fv) else np.nan, p_interp=welch_p(fv, moved))


def add_midrise(res):
    """Copy of ``res`` whose repetition rows also hold hip adduction and knee flexion at mid-rise: the middle in time of
    the rising part, seat-off -> standing reached, same instant for both legs. Seated cycle: t_start_s + rise_s / 2
    (the repetition starts at seat-off); standing cycle: t_end_s - rise_s / 2 (it ends standing)."""
    ctx, r = res["ctx"], res["rep_rows"].copy()
    standing = res.get("settings", SETTINGS_DEFAULT)["REP_DEF"] == "standing"
    t = (r["t_end_s"] - 0.5 * r["rise_s"] if standing else r["t_start_s"] + 0.5 * r["rise_s"]).to_numpy()
    r["hip_add_midrise_deg"] = [np.interp(ti, ctx["tw"], ctx["hip"][leg][:, 1]) for ti, leg in zip(t, r["leg"])]
    r["knee_midrise_deg"] = [np.interp(ti, ctx["tw"], ctx["knee"][leg]) for ti, leg in zip(t, r["leg"])]
    return {**res, "rep_rows": r}


def rezero_windows(res, tail_s=2.0):
    """{block: ("standing", start, end)}: the last ``tail_s`` of the last standing ``static_pose`` between the previous
    block and this one (as ``pb.rezero_windows`` for a standing pose). A block without one is left out and printed:
    its heading is not re-zeroed, the correction of the block before carries on (none before the first window)."""
    ctx, blocks = res["ctx"], res["blocks"]
    names = list(ctx["events"]["phase"])
    posture = pb.pose_posture(ctx, tail_s)
    W = pb._pose_win(ctx, tail_s)
    out, prev = {}, -1
    for b, blk in blocks.iterrows():
        i = names.index(blk.phase)
        poses = [p for p in names[prev + 1:i] if p.startswith("static_pose") and posture.at[p, "posture"] == "standing"]
        if poses:
            out[b] = ("standing", *W[poses[-1]])
        else:
            print(f"{res['stem']}: block {b} ({blk.label}) has no standing static_pose before it: hip heading not "
                  "re-zeroed there (the correction of the block before carries on).")
        prev = i
    return out


def rezero_report(res, tail_s=2.0):
    """Per block: the pose and window the hip heading re-zero uses (``rezero_windows``; window relative to the pose
    start, length, stillness mean / max in deg/s, still), and the pose window mode."""
    ctx = res["ctx"]
    pw = pb.pose_windows(ctx, tail_s)
    windows = rezero_windows(res, tail_s)
    rows = []
    for b, blk in res["blocks"].iterrows():
        row = dict(block=b, label=blk.get("label", blk.phase))
        if b in windows:
            p = next(q for q, r in pw.iterrows() if np.isclose(r.start_s, windows[b][1]) and np.isclose(r.end_s, windows[b][2]))
            r = pw.loc[p]
            row.update(pose=p, window_from_pose_start_s=r.from_pose_start_s, window_to_pose_start_s=r.to_pose_start_s,
                       pose_length_s=r.pose_end_s - r.pose_start_s, window_length_s=r.length_s,
                       still_mean_dps=r.still_mean_dps, still_max_dps=r.still_max_dps, still=r.still, mode=r["mode"])
        else:
            row.update(pose="none (not re-zeroed)")
        rows.append(row)
    return pd.DataFrame(rows).set_index("block")


def hip_validity(res, frac=None, min_r=None):
    """Copy of ``res`` with the hip plausibility flag, without reference data. Per block and leg:
    ROM rule (``frac``): the hip ROM (mean over the reps) against the same hip's median ROM over all blocks; below
    ``frac`` of it = not valid. Knee rule (``min_r``): Pearson r of hip flexion and knee flexion of the same leg over
    the block (valid frames); below ``min_r`` = not valid. None = rule off. The block table gets "hip_valid R" /
    "hip_valid L"; its hip SI, hip curve index and hip mean |difference| are NaN for a block with a hip not valid.
    Adds ``hip_validity`` (table: values, rule results, flagged_by) and ``hip_invalid`` ({(block, leg)})."""
    t = res["table"].copy()
    ctx, blocks = res["ctx"], res["blocks"]
    tw, ok_w = ctx["tw"], ctx["w"]["valid_w"]
    rows, invalid = [], set()
    for leg in ("R", "L"):
        roms = t[f"hip_rom_deg {leg} mean"]
        ref = float(np.nanmedian(roms))
        for b in t.index:
            rom = roms.at[b]
            m = (tw >= blocks.at[b, "start_s"]) & (tw <= blocks.at[b, "end_s"]) & ok_w
            r = float(np.corrcoef(ctx["hip"][leg][m, 0], ctx["knee"][leg][m])[0, 1]) if m.sum() > 10 else np.nan
            rom_ok = frac is None or bool(np.isfinite(rom) and ref > 0 and rom >= frac * ref)
            knee_ok = min_r is None or bool(np.isfinite(r) and r >= min_r)
            by = [n for n, ok in (("ROM", rom_ok), ("knee r", knee_ok)) if not ok]
            rows.append(dict(block=b, label=blocks.at[b, "label"], leg=leg, hip_rom_deg=rom, median_rom_deg=ref,
                             ratio=rom / ref if ref else np.nan, rom_limit=frac, hip_knee_r=r, r_limit=min_r,
                             valid=not by, flagged_by=" + ".join(by)))
            if by:
                invalid.add((b, leg))
    for leg in ("R", "L"):
        t[f"hip_valid {leg}"] = [(b, leg) not in invalid for b in t.index]
    hip_cols = [c for c in t.columns if c.startswith(("hip_peak_deg SI", "hip_rom_deg SI", "hip curve index",
                                                      "hip mean abs diff"))]
    bad = sorted({b for b, _ in invalid})
    t.loc[bad, hip_cols] = np.nan
    return {**res, "table": t, "hip_invalid": invalid,
            "hip_validity": pd.DataFrame(rows).set_index(["block", "leg"]).sort_index()}


HIP_NOT_VALID_REASON = "not valid (hip plausibility: ROM vs median, hip-knee r)"


def _hip_legs(quantity):
    """Legs whose hip a comparison row depends on: hip_* quantities their own leg, hip SI / curve rows both, else none."""
    q = str(quantity)
    if q.startswith("hip_"):
        return [p for p in q.split("_") if p in ("R", "L")][:1]
    if q.startswith(("SI hip", "hip curve", "hip mean abs")):
        return ["R", "L"]
    return []


def hip_left_out(res, b, quantity):
    """True if block ``b`` has a hip flagged as not valid (``hip_invalid``) that ``quantity`` depends on."""
    invalid = res.get("hip_invalid") or set()
    return any((b, leg) in invalid for leg in _hip_legs(quantity))


def compared_normals(res, quantity):
    """The normal blocks a comparison row of ``quantity`` uses: all normal blocks without a flagged hip that the
    quantity depends on (as the hip SI of 02c); all normal blocks when nothing is flagged."""
    return [b for b in normal_blocks(res) if not hip_left_out(res, b, quantity)]


def rezeroed(res, max_deg=None):
    """Copy of ``res`` with all hip angles (flexion, adduction, rotation) heading-re-zeroed at each block start:
    ``pb.hip_rezero_heading`` with the last 2 s of the standing pose before each block (``pb.rezero_windows``).
    Repetition rows, block table and curves recomputed (same repetition windows); the as-is result in ``asis``.
    ``max_deg``: only blocks whose heading is below it are re-zeroed (HIP_REZERO "per_block")."""
    ctx = res["ctx"]
    hip_rz, applied = pb.hip_rezero_heading(ctx, rezero_windows(res), max_deg=max_deg)
    ctx_rz = {**ctx, "hip": hip_rz}
    rep_rows, table = pb.block_metrics(ctx_rz, res["blocks"], res["affected"], sts=res.get("sts"))
    return {**res, "ctx": ctx_rz, "rep_rows": rep_rows, "table": table, "curves": rep_curves(ctx_rz, rep_rows, res["blocks"].index),
            "heading_removed": applied, "hip_rezero": "per_block" if max_deg is not None else True, "asis": res}


def hip_add_rezero_table(res, res_rz):
    """Per block: hip adduction peak per leg (mean over the reps) as is and heading-re-zeroed, and the heading removed."""
    rows = []
    for b, blk in res["blocks"].iterrows():
        row = {"block": b, "label": blk.label}
        for leg in ("R", "L"):
            row[f"hip_add_peak {leg} as is"] = per_rep(res, b, "hip_add_peak_deg", leg).mean()
            row[f"hip_add_peak {leg} re-zeroed"] = per_rep(res_rz, b, "hip_add_peak_deg", leg).mean()
            h = res_rz["heading_removed"]
            row[f"heading removed {leg} (deg)"] = h.at[(b, leg), "heading_removed_deg"] if (b, leg) in h.index else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index(["block", "label"])


def _scalar_row(res, fb, quantity, site, col, leg, interp=True):
    """One comparison row: the per-rep values ``col`` of leg ``leg`` in fault block ``fb`` against the normal blocks.
    Blocks with a flagged hip that the quantity depends on are left out (``compared_normals``; a flagged fault block:
    no fault values)."""
    normals = compared_normals(res, quantity)
    first, last = (normals[0], normals[-1]) if len(normals) >= 2 else (None, None)
    get = lambda b: per_rep(res, b, col, leg) if not hip_left_out(res, b, quantity) else np.array([])
    nv, fv = np.concatenate([get(b) for b in normals]) if normals else np.array([]), get(fb)
    floor = get(last).mean() - get(first).mean() if first else np.nan
    extra = _interp(res, fb, get, normals) if interp and first else {}
    return _row(f"{fb} {res['blocks'].at[fb, 'label']}", quantity, site, col, nv.mean() if len(nv) else np.nan,
                fv.mean() if len(fv) else np.nan, floor, welch_p(fv, nv), len(nv), len(fv), **extra)


COMPARISON_COLUMNS = ["fault", "quantity", "site", "value", "n_normal", "n_fault", "normal_mean", "fault_mean",
                      "difference", "noise_floor", "p_value", "beyond_noise"]

# frontal-plane and rotation angles go both ways (adduction / abduction, tilt right / left, internal / external), and
# which way depends on the side of the fault. The existing values hip_add_peak_deg (maximum = most adducted) and
# hip_rot_peak_deg cover one direction only; these cover the other one and the larger of the two.
SIGNED_VALUES = (("hip_add_R", "R", ("hip_add_peak_deg", "hip_add_min_deg", "hip_add_extreme_deg")),
                 ("hip_add_L", "L", ("hip_add_peak_deg", "hip_add_min_deg", "hip_add_extreme_deg")),
                 ("hip_rot_R", "R", ("hip_rot_peak_deg", "hip_rot_min_deg", "hip_rot_extreme_deg")),
                 ("hip_rot_L", "L", ("hip_rot_peak_deg", "hip_rot_min_deg", "hip_rot_extreme_deg")),
                 ("back_front", "R", ("back_front_max_deg", "back_front_min_deg", "back_front_peak_deg")))


def signed_tables(res, fault_sites, interp=True):
    """Both directions of the frontal-plane and rotation angles. Returns (per block: mean over the reps of the
    maximum, the minimum and the signed extreme = the value farthest from 0; fault blocks against the normal blocks
    for the same values, columns as ``comparison_table``). Existing values are repeated here unchanged
    (``hip_add_peak_deg`` = maximum, ``back_front_peak_deg`` = signed extreme)."""
    per_block = pd.DataFrame({f"{b} {blk.label}": {f"{q} {col}": per_rep(res, b, col, leg).mean()
                                                   for q, leg, cols in SIGNED_VALUES for col in cols}
                              for b, blk in res["blocks"].iterrows()})
    rows = []
    for fb in fault_blocks(res) if normal_blocks(res) else []:
        sites = fault_sites.get(res["blocks"].at[fb, "label"], [])
        rows += [_scalar_row(res, fb, q, "yes" if q in sites else "", col, leg, interp)
                 for q, leg, cols in SIGNED_VALUES for col in cols]
    columns = COMPARISON_COLUMNS + (["normal_interp", "difference_interp", "p_interp"] if interp else [])
    return per_block, with_verdict(res, pd.DataFrame(rows).reindex(columns=columns)).set_index(["fault", "quantity", "value"])


def not_validated(res, quantity):
    """True if ``quantity`` (e.g. "hip_add_R", "hip_abd_L", "hip_rot_R") is in the recording's NOT_VALIDATED."""
    prefixes = res.get("settings", SETTINGS_DEFAULT).get("NOT_VALIDATED") or ()
    return any(str(quantity).startswith(p) for p in prefixes)


def with_verdict(res, df):
    """``df`` (rows of a comparison table, columns "fault", "quantity") with the column "verdict" when the recording has
    NOT_VALIDATED quantities or hip blocks flagged by HIP_ROM_MIN_FRAC: "not validated (...)" for the former, "not valid
    (...)" for rows whose hip is not valid in the fault block or in a normal block (both reasons, joined by "; ", where
    both apply), the others their beyond_noise; unchanged otherwise."""
    invalid = res.get("hip_invalid") or set()
    if not (res.get("settings", SETTINGS_DEFAULT).get("NOT_VALIDATED") or ()) and not invalid:
        return df
    nv = df["quantity"].map(lambda q: not_validated(res, q))
    hv = hip_not_valid_rows(res, df)
    verdict = np.where(nv & hv, f"{NOT_VALIDATED_REASON}; {HIP_NOT_VALID_REASON}",
                       np.where(nv, NOT_VALIDATED_REASON, np.where(hv, HIP_NOT_VALID_REASON, df["beyond_noise"])))
    return df.assign(verdict=verdict)


def hip_not_valid_rows(res, df):
    """Bool per row of ``df`` (columns "fault", "quantity"): the row depends on a hip flagged as not valid in its fault
    block or in a normal block (``hip_invalid``)."""
    if not (res.get("hip_invalid") or set()) or not len(df):
        return pd.Series(False, index=df.index)
    blocks = lambda row: [int(str(row["fault"]).split()[0]), *normal_blocks(res)]
    return df.apply(lambda row: any(hip_left_out(res, b, row["quantity"]) for b in blocks(row)), axis=1)


def comparison_table(res, fault_sites, interp=True):
    """Every fault block against the pooled repetitions of the normal blocks: all quantities (``site`` = expected to
    change), the SI of the leg means, the curve index and the mean |difference|. noise floor = last normal block -
    first normal block; beyond noise = |difference| > |noise floor|; p = Welch's t-test of the per-rep values.
    ``interp``: extra columns with the normal value interpolated in time between the first and last normal block
    (``_interp``); the pooled normal stays the main comparison. Rows for ``MIDRISE`` when the repetition rows hold
    them (``add_midrise``). Blocks with a flagged hip (``hip_invalid``) are left out of the rows that depend on that
    hip, in the normal reference and as a fault block (``compared_normals``, ``hip_left_out``), as in the hip SI."""
    t, rows = res["table"], []

    def ref(quantity):                  # normal blocks of a row, first / last for the noise floor, pooling
        n = compared_normals(res, quantity)
        f, l = (n[0], n[-1]) if len(n) >= 2 else (None, None)
        return n, f, l, (lambda fn: np.concatenate([fn(b) for b in n]) if n else np.array([]))
    for fb in fault_blocks(res):
        lab = res["blocks"].at[fb, "label"]
        name, sites = f"{fb} {lab}", fault_sites.get(lab, [])
        scalars = [(q, leg, col) for q, (_, leg, _, col, _) in QUANTITIES.items()]
        scalars += [(q, leg, col) for q, (_, leg, _, col, _) in SITE_QUANTITIES.items() if q in sites]
        scalars += [(q, leg, col) for q, (leg, col) in MIDRISE.items() if col in res["rep_rows"]]
        rows += [_scalar_row(res, fb, q, "yes" if q in sites else "", col, leg, interp) for q, leg, col in scalars]
        A = res["affected"]
        B = "L" if A == "R" else "R"
        for m in SI_KEYS:
            normals, first, last, pooled = ref(f"SI {m}")
            out_fb = hip_left_out(res, fb, f"SI {m}")
            normal = ks.symmetry_index(pooled(lambda b: per_rep(res, b, m, A)).mean(),
                                       pooled(lambda b: per_rep(res, b, m, B)).mean()) if normals else np.nan
            floor = t.at[last, f"{m} SI %"] - t.at[first, f"{m} SI %"] if first else np.nan
            ns, fs = pooled(lambda b: si_per_rep(res, b, m)), si_per_rep(res, fb, m) if not out_fb else np.array([])
            extra = {}
            if interp and first:
                base = t.at[first, f"{m} SI %"] + interp_weight(res, fb, normals) * floor
                extra = dict(normal_interp=base, difference_interp=t.at[fb, f"{m} SI %"] - base,
                             p_interp=_interp(res, fb, lambda b: si_per_rep(res, b, m) if b != fb or not out_fb
                                              else np.array([]), normals)["p_interp"])
            rows.append(_row(name, f"SI {m}", "", "SI % (leg means); p on SI per rep", normal, t.at[fb, f"{m} SI %"],
                             floor, welch_p(fs, ns), len(ns), len(fs), **extra))
        for joint in ("knee", "hip"):
            for k, (q, key) in enumerate(((f"{joint} curve index %", "curve index %"),
                                          (f"{joint} mean abs diff (deg)", "mean abs diff deg"))):
                normals, first, last, _ = ref(q)
                floor = (t.at[last, f"{joint} {key}"] - t.at[first, f"{joint} {key}"]) if first else np.nan
                extra = {}
                if interp and first:
                    base = t.at[first, f"{joint} {key}"] + interp_weight(res, fb, normals) * floor
                    extra = dict(normal_interp=base, difference_interp=t.at[fb, f"{joint} {key}"] - base, p_interp=np.nan)
                rows.append(_row(name, q, "", "mean curves", curve_index(res, normals, joint)[k] if normals else np.nan,
                                 t.at[fb, f"{joint} {key}"], floor, np.nan, **extra))
    columns = ["fault", "quantity", "site", "value", "n_normal", "n_fault", "normal_mean", "fault_mean", "difference",
               "noise_floor", "p_value", "beyond_noise"] + (["normal_interp", "difference_interp", "p_interp"] if interp else [])
    return with_verdict(res, pd.DataFrame(rows).reindex(columns=columns)).set_index(["fault", "quantity"])


def _pair(ax_c, ax_d, res, fb, q, small=False):
    """Curves (normal mean ± SD band, fault mean) and per-rep values (dots) of one quantity."""
    _, leg, dot, _, label = ALL_QUANTITIES[q]
    normals, curves, lab = compared_normals(res, q), res["curves"], res["blocks"].at[fb, "label"]
    left = [b for b in normal_blocks(res) if b not in normals] + ([fb] if hip_left_out(res, fb, q) else [])
    x = np.linspace(0, 100, N_POINTS)
    if normals:
        N = np.vstack([curves[b, q] for b in normals])
        mu, sd = N.mean(axis=0), N.std(axis=0, ddof=1)
        ax_c.fill_between(x, mu - sd, mu + sd, color="0.6", alpha=0.3, lw=0)
        ax_c.plot(x, mu, color=NORMAL_COLOR, lw=1.6 if small else 2.2,
                  label=f"normal, blocks {', '.join(map(str, normals))} (n={len(N)}): mean ± SD")
    F = curves[fb, q]
    if fb not in left:
        ax_c.plot(x, F.mean(axis=0), color=FAULT_COLOR, lw=1.6 if small else 2.2,
                  label=f"{lab}, block {fb} (n={len(F)}): mean")
    ax_c.set(title=label + (f" (block {', '.join(map(str, left))} left out: hip not valid)" if left else ""),
             xlim=(0, 100), ylabel="deg")
    groups = [(f"normal\nblock {b}", b, NORMAL_COLOR) for b in normals] + \
        ([(f"{lab}\nblock {fb}", fb, FAULT_COLOR)] if fb not in left else [])
    rng = np.random.default_rng(0)
    for i, (_, b, col) in enumerate(groups):
        v = per_rep(res, b, dot, leg)
        ax_d.plot(i + rng.uniform(-0.12, 0.12, len(v)), v, "o", color=col, ms=3.5 if small else 5, alpha=0.8)
        ax_d.hlines(v.mean(), i - 0.25, i + 0.25, color=col, lw=2)
    ax_d.set_xticks(range(len(groups)), [str(g[1]) if small else g[0] for g in groups], fontsize=7 if small else 8)
    ax_d.set_xlim(-0.6, len(groups) - 0.4)
    ax_d.set_title("per rep" if small else dot.replace("_deg", "") + " per rep", fontsize=8 if small else 10)
    if small:
        ax_d.set_xlabel("block", fontsize=7)
    for ax in (ax_c, ax_d):
        ax.grid(alpha=0.3)
        if small:
            ax.tick_params(labelsize=7)
            ax.title.set_fontsize(9)


def plot_fault(res, fb, sites, show=True):
    """Expected sites (large, one row each) and the other quantities (small, three per row) for one fault block."""
    import matplotlib.pyplot as plt
    ctx, lab, out = res["ctx"], res["blocks"].at[fb, "label"], res["out"]
    unknown = [q for q in sites if q not in ALL_QUANTITIES]
    if unknown:
        raise ValueError(f"unknown FAULT_SITES {unknown}; known: {list(ALL_QUANTITIES)}")
    if sites:
        fig = plt.figure(figsize=(14, 3.6 * len(sites)), constrained_layout=True)
        gs = fig.add_gridspec(len(sites), 2, width_ratios=[3, 1])
        for i, q in enumerate(sites):
            ax_c = fig.add_subplot(gs[i, 0])
            _pair(ax_c, fig.add_subplot(gs[i, 1]), res, fb, q)
            ax_c.legend(fontsize=8, frameon=False)
        ax_c.set_xlabel(x_label(res))
        fig.suptitle(pb.titled(ctx, f"block {fb} {lab} against the normal blocks: where a change is expected"))
        pb._done(fig, out / f"compare_block{fb}_{lab}_sites.png", show)
    others = [q for q in QUANTITIES if q not in sites]
    rows = int(np.ceil(len(others) / 3))
    fig = plt.figure(figsize=(15, 2.7 * rows), constrained_layout=True)
    gs = fig.add_gridspec(rows, 6, width_ratios=[3, 1.2] * 3)
    for i, q in enumerate(others):
        _pair(fig.add_subplot(gs[i // 3, 2 * (i % 3)]), fig.add_subplot(gs[i // 3, 2 * (i % 3) + 1]), res, fb, q,
              small=True)
    fig.suptitle(pb.titled(ctx, f"block {fb} {lab} against the normal blocks: other quantities "
                                f"(grey = normal mean ± SD, red = {lab} mean; x = {x_label(res)})"), fontsize=10)
    pb._done(fig, out / f"compare_block{fb}_{lab}_others.png", show)


def show_comparison(res, fault_sites):
    """Part 3 (comparison) for one recording: hip adduction as is vs re-zeroed (if re-zeroed), plots per fault block,
    then one table."""
    if res.get("hip_rezero"):
        _line(f"**{res['stem']}**: hip adduction peak per block (mean over the reps), as is and heading-re-zeroed at "
              "each block start (used below), and the heading removed.")
        table = hip_add_rezero_table(res["asis"], res)
        _display(table.round(2))
        table.to_csv(res["out"] / "hip_adduction_as_is_vs_rezeroed.csv")
    if not normal_blocks(res):
        print(f"{res['stem']}: no normal block, no comparison")
        return
    for lab in dict.fromkeys(res["blocks"].loc[fault_blocks(res), "label"]):
        if lab not in fault_sites:
            print(f"WARNING {res['stem']}: fault label '{lab}' is not in FAULT_SITES: shown without expected sites "
                  f"(known: {', '.join(fault_sites) or 'none'}).")
    for fb in fault_blocks(res):
        lab = res["blocks"].at[fb, "label"]
        sites = fault_sites.get(lab, [])
        _line(f"**{res['stem']}, block {fb} ({lab})** against the normal blocks: mean curves over the repetition "
              f"and per-rep values at the expected sites ({', '.join(sites) or 'none given'}), then the other quantities.")
        plot_fault(res, fb, sites)
    _line(f"**{res['stem']}**: fault blocks against the pooled normal repetitions (p = Welch's t-test on the per-rep "
          "values; noise floor = last − first normal block). Extra columns `*_interp`: normal value interpolated in "
          "time between the first and last normal block; `hip_add_*_midrise` = hip adduction at mid-rise.")
    table = comparison_table(res, fault_sites)
    _display(table.round(3))
    table.to_csv(res["out"] / "comparison.csv")
    _line(f"**{res['stem']}**: both directions of hip adduction, hip rotation and lower-back frontal tilt per block "
          "(mean over the reps of the maximum, the minimum and the signed extreme), then the fault blocks against the "
          "normal blocks for these values. The table above holds one direction (`hip_add_peak_deg` = maximum); a "
          "change the other way (abduction, e.g. the unloaded leg in a weight shift) shows in the minimum.")
    _line(BACK_FRONT_NOTE)
    per_block, signed = signed_tables(res, fault_sites)
    _display(per_block.round(1))
    _display(signed.round(3))
    per_block.to_csv(res["out"] / "frontal_signed_per_block.csv")
    signed.to_csv(res["out"] / "comparison_signed.csv")


def symmetry_table(res):
    """Per block (columns): SI of the leg means (Eq. 1), SI per repetition (mean ± SD), curve index and mean |diff|."""
    t, blocks = res["table"], res["blocks"]
    num, shown = {}, {}
    for b, blk in blocks.iterrows():
        col, n, s = f"{b} {blk.label}", {}, {}
        for m in SI_KEYS:
            n[f"{m} SI %"] = s[f"{m} SI %"] = round(t.at[b, f"{m} SI %"], 2)
            mu, sd = t.at[b, f"{m} SI rep mean %"], t.at[b, f"{m} SI rep sd %"]
            n[f"{m} SI per rep mean %"], n[f"{m} SI per rep SD %"] = mu, sd
            s[f"{m} SI per rep % (mean ± SD)"] = f"{mu:.2f} ± {sd:.2f}"
        for joint in ("knee", "hip"):
            for key in ("curve index %", "mean abs diff deg"):
                n[f"{joint} {key}"] = s[f"{joint} {key}"] = round(t.at[b, f"{joint} {key}"], 2)
        num[col], shown[col] = n, s
    return pd.DataFrame(shown), pd.DataFrame(num)


def plot_symmetry(res, show=True):
    """SI per block (leg means) with the SD of the per-rep SI as error bars: knee left, hip right."""
    import matplotlib.pyplot as plt
    t, blocks, ctx = res["table"], res["blocks"], res["ctx"]
    x = np.arange(len(blocks))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), constrained_layout=True, gridspec_kw=dict(width_ratios=[3, 2]))
    for ax, metrics, title in ((axes[0], SI_KEYS[:2] + SI_KEYS[4:], "knee"),
                               (axes[1], SI_KEYS[2:4], "hip (heading re-zeroed per block; drift within a block remains)"
                                if res.get("hip_rezero") else "hip (affected by heading drift)")):
        for k, (m, mk) in enumerate(zip(metrics, "os^")):
            off = (k - (len(metrics) - 1) / 2) * 0.12
            ax.errorbar(x + off, t[f"{m} SI %"], yerr=t[f"{m} SI rep sd %"], fmt=mk, ms=7, capsize=4, lw=1.2,
                        color=("0.15", "#2ca02c", "#9467bd")[k], label=m)
        ax.axhline(0, color="0.4", lw=0.8)
        if len(blocks) > 5:          # long labels of many blocks run into each other: one line, slanted
            ax.set_xticks(x, [f"{b} {lab}" for b, lab in blocks["label"].items()], rotation=30, ha="right",
                          rotation_mode="anchor")
        else:
            ax.set_xticks(x, [f"{b}\n{lab}" for b, lab in blocks["label"].items()])
        ax.set(ylabel=f"SI % (A = {res['affected']}; negative = {res['affected']} smaller)", title=title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
    if not_validated(res, "SI hip"):
        axes[1].set_title(axes[1].get_title() + f"\nhip SI {NOT_VALIDATED_REASON}", fontsize=10)
    fig.suptitle(pb.titled(ctx, "SI per block: SI of the leg means (Eq. 1), error bar = SD of the per-rep SI"))
    pb._done(fig, res["out"] / "symmetry_per_block.png", show)


def show_symmetry(res):
    """Part 3 (symmetry) for one recording: SI plot and the table per block."""
    _line(f"**{res['stem']}**: Symmetry Index per block (Eq. 1 on the leg means; error bars = SD of the per-rep SI).")
    plot_symmetry(res)
    _line(f"**{res['stem']}**: symmetry per block (A = {res['affected']}).")
    if not_validated(res, "SI hip"):
        _line(f"Hip SI (`hip_peak_deg SI %`, `hip_rom_deg SI %`): **{NOT_VALIDATED_REASON}** (NOT_VALIDATED): IMU and "
              "Vicon hip SI disagree also in blocks whose hips are not flagged (section 5, `vicon/symmetry.csv`); "
              "shown, kept out of the fault verdicts.")
    shown, num = symmetry_table(res)
    _display(shown)
    num.to_csv(res["out"] / "symmetry_per_block.csv")


# =============================================================================
# Part 4: across recordings
# =============================================================================

ACROSS_CURVES = ("knee_flex_R", "knee_flex_L", "hip_add_R", "hip_add_L", "back_front")
ACROSS_VALUES = ("knee_peak_deg", "knee_rom_deg", "hip_add_peak_deg", "back_front_peak_deg")


def across_table(results, label):
    """One row per recording: repetitions and per-rep means of all blocks with ``label``, SI of the leg means."""
    rows = {}
    for stem, res in results.items():
        bl = [b for b, lab in res["blocks"]["label"].items() if lab == label]
        if not bl:
            continue
        r = res["rep_rows"][res["rep_rows"]["block"].isin(bl)]
        invalid = res.get("hip_invalid") or set()
        A = res["affected"]
        B = "L" if A == "R" else "R"
        row = {"blocks": ", ".join(map(str, bl)), "repetitions": int((r["leg"] == A).sum())}
        for m in ACROSS_VALUES:
            for leg in ("R", "L") if not m.startswith("back_") else ("R",):
                rl = r[r["leg"] == leg]
                if m.startswith("hip_"):                     # hips flagged by HIP_ROM_MIN_FRAC left out
                    rl = rl[[(b, leg) not in invalid for b in rl["block"]]]
                row[f"{m} {leg}" if not m.startswith("back_") else m] = rl[m].mean()
        for m in ("knee_peak_deg", "knee_rom_deg", "knee_vel_peak_dps"):
            row[f"SI {m} %"] = ks.symmetry_index(r.loc[r["leg"] == A, m].mean(), r.loc[r["leg"] == B, m].mean())
        rows[stem] = row
    return pd.DataFrame(rows).T


def plot_across(results, label, out_dir, show=True):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(ACROSS_CURVES), figsize=(16, 3.6), constrained_layout=True)
    x = np.linspace(0, 100, N_POINTS)
    for k, (stem, res) in enumerate(results.items()):
        bl = [b for b, lab in res["blocks"]["label"].items() if lab == label]
        invalid = res.get("hip_invalid") or set()
        for ax, q in zip(axes, ACROSS_CURVES):
            use = [b for b in bl if not (q.startswith("hip_") and (b, QUANTITIES[q][1]) in invalid)]
            if use:                                      # hips flagged by HIP_ROM_MIN_FRAC left out
                ax.plot(x, np.vstack([res["curves"][b, q] for b in use]).mean(axis=0), color=f"C{k}", lw=1.8,
                        label=stem[8:23])
    for ax, q in zip(axes, ACROSS_CURVES):
        ax.set(title=QUANTITIES[q][4], xlabel="% of repetition", xlim=(0, 100))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("deg")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"block type '{label}': mean curve of every recording (all its '{label}' blocks pooled)")
    pb._done(fig, Path(out_dir) / f"across_{label}.png", show)


def show_across(results, out_dir):
    """Part 4: per block type one table and one overlay plot comparing the recordings."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = list(dict.fromkeys(lab for res in results.values() for lab in res["blocks"]["label"]))
    for label in labels:
        _line(f"**Block type '{label}'**: mean curves of every recording, then the numbers per recording.")
        plot_across(results, label, out_dir)
        table = across_table(results, label)
        _display(table.round(2))
        table.to_csv(out_dir / f"across_{label}.csv")


# =============================================================================
# Part 5: Vicon reference (26 Nov)
# =============================================================================

def hip_variants(res):
    """The hips of ``res`` in other variants, chosen without reference data: {name: {leg: (N, 3)}}. The same pairing
    with the other heading re-zero modes (False / True / "per_block", the analysed one left out), and the other
    HIP_PAIRING ("tiebreak" <-> "auto") without re-zero. The re-zero removes the heading as a rotation about the pelvis
    vertical: it can undo a pairing error (a 180 deg turn about the vertical) and spoil a correct pairing whose heading
    passes ~90 deg, hence the comparison."""
    st = res.get("settings", SETTINGS_DEFAULT)
    cur = st["HIP_PAIRING"]
    other = "tiebreak" if cur == "auto" else "auto"
    with contextlib.redirect_stdout(io.StringIO()):
        c = pb.load_pilot(res["data_dir"], res["stem"], shank_sync=SHANK_SYNC, knee_wrap=st["KNEE_WRAP"],
                          sync_points=st["SYNC_POINTS"], pose_window=st["POSE_WINDOW"], knee_axes=st["KNEE_AXES"],
                          hip_pairing=other)
    base = res["asis"]["ctx"] if "asis" in res else res["ctx"]
    windows = rezero_windows({**res, "ctx": base})
    modes = {False: base["hip"], True: pb.hip_rezero_heading(base, windows)[0],
             "per_block": pb.hip_rezero_heading(base, windows, max_deg=st["HIP_REZERO_MAX_DEG"])[0]}
    analysed = res.get("hip_rezero") or False
    out = {f"{cur}, re-zero {m}": h for m, h in modes.items() if m != analysed}
    out[f"{other}, re-zero False"] = c["hip"]
    return out


def hip_rezero_validation(res, curves):
    """Hip flexion against Vicon per hip and block (r, RMSE with the offset removed) for the three heading re-zero
    modes of the analysed pairing: a check afterwards, nothing is chosen from it."""
    st = res.get("settings", SETTINGS_DEFAULT)
    cur, analysed = st["HIP_PAIRING"], res.get("hip_rezero") or False
    names = {"as analysed": f"re-zero {analysed}",
             **{f"{cur}, re-zero {m}": f"re-zero {m}" for m in (False, True, "per_block") if m != analysed}}
    c = curves[(curves["joint"] == "hip_flex") & curves["hips"].isin(names)].assign(mode=lambda d: d["hips"].map(names))
    return c.pivot_table(index="block", columns=["leg", "mode"], values=["r", "rmse_no_offset_deg"])


def show_vicon(res, folder, fault_sites):
    """Part 5 for one recording: the Vicon files and their blocks, the alignment by the jumps (with the knee lag), the
    curves IMU vs Vicon per block, Bland-Altman per rep, SI from both, fault-vs-normal on both, the valgus proxy.
    ``folder``: the recording's Vicon folder (None = not listed in VICON_FOLDERS: skipped). Saved in
    ``<out>/vicon/``. Returns the tables of ``vicon.compare`` (empty dict without Vicon files)."""
    vc = importlib.import_module("vicon")
    files = vc.list_files(folder, res["ctx"]["meta"])
    if not len(files):
        print(f"{res['stem']}: no Vicon folder listed / found ({folder}): nothing to compare.")
        return {}
    st = res.get("settings", SETTINGS_DEFAULT)
    variants = hip_variants(res)
    t = vc.compare(res, folder, fault_sites, hip_variants=variants)
    t["hip_names"] = [f"{st['HIP_PAIRING']}, re-zero {res.get('hip_rezero') or False} (as analysed)",
                      *variants]
    out = Path(res["out"]) / "vicon"
    _line(f"**{res['stem']}**: Vicon files (Plug-in Gait angles) and the block each belongs to; the highest attempt "
          "counts; unmatched files are listed, not used.")
    _display(t["files"].drop(columns=["path"]))
    _line(f"Hips: 'as analysed' = {t['hip_names'][0]}; the other variants (chosen without Vicon): "
          f"{', '.join(t['hip_names'][1:])}.")
    _line(f"Alignment: offset from the middle of the 3 jumps before each block (pelvis height; force plate as check), "
          f"then the knee lag (Vicon behind IMU, knee velocity cross-correlation). Median knee lag of this subject: "
          f"**{t['median_knee_lag_ms']:.0f} ms** (systematic IMU-Vicon latency, cause unverified); applied: jump "
          "offset minus the median lag (b).")
    _display(t["alignment"].round(3))
    c = t["curves"]
    _line("Curve agreement per joint (median over the blocks; both systems zeroed at the stillest window of the pose "
          "before each block; raw = without that zero). Marked cells are kept out of pooled numbers.")
    _display(c.groupby(["hips", "joint", "leg", "marked"])[["rmse_deg", "rmse_no_offset_deg", "bias_deg", "r",
                                                            "raw_rmse_deg", "raw_bias_deg"]].median().round(2))
    le = t["lag_effect"]
    _line("Effect of the knee-lag correction: offset-removed RMSE and r, (b) jumps + median lag vs (a) jumps only "
          "(median over the blocks).")
    _display(le.groupby(["joint", "leg"])[["rmse_no_offset_deg (b)", "rmse_no_offset_deg (a)", "r (b)", "r (a)"]]
             .median().round(2))
    _line("Per repetition: Bland-Altman of IMU - Vicon (repetitions found by the same detector in each, paired by "
          "start time).")
    _display(t["bland_altman"].round(2))
    _line("Symmetry Index per block from IMU and from Vicon (same repetition definition and zero).")
    _display(t["symmetry"].round(2))
    _line("Fault blocks against the normal blocks at the expected sites, on IMU and on Vicon.")
    _display(t["fault"].round(3))
    val = hip_rezero_validation(res, t["curves"])
    val.to_csv(out / "hip_rezero_validation.csv")
    t["hip_rezero_validation"] = val
    _line(f"Hip flexion against Vicon per hip and block for the heading re-zero modes False / True / 'per_block' "
          f"(analysed: {res.get('hip_rezero') or False}); a check afterwards, nothing is chosen from it.")
    _display(val.round(2))
    _line("Valgus proxy: Vicon knee varus/valgus (minimum = most valgus) against my hip adduction peak, per rep.")
    _display(t["valgus"].round(2))
    _line("Symmetry change per fault block: (fault SI - SI of the pooled normal reps) from IMU and from Vicon.")
    _display(t["si_change"].round(2))
    _line("Pelvis frontal tilt per block: r and RMSE against Vicon's obliquity as mapped (-RPelvisAngles Y: Plug-in "
          "Gait obliquity is positive when that side is raised, my frontal tilt when the right side goes down) and, "
          "for reference, as exported.")
    _display(t["pelvis_frontal_sign"].round(2))
    pf = t["pelvis_frontal_sign"]
    if len(pf):
        w = pf.loc[(pf["imu_range_deg"] - pf["vicon_range_deg"]).abs().idxmax()]
        _line(BACK_FRONT_NOTE.replace(" (section 5, `vicon/pelvis_frontal_sign.csv`, imu / vicon range)", "") +
              f" Largest difference here: block {w.name} ({w['label']}), range IMU {w['imu_range_deg']:.1f} deg vs "
              f"Vicon {w['vicon_range_deg']:.1f} deg.")
    _line("Knee zero: per-rep Bland-Altman (IMU - Vicon) with both systems zeroed at the pose before each block vs at "
          "the first static pose of the session (before any jumps; Vicon: its static trial).")
    _display(t["knee_zero"].round(2))
    imu, vic, raw = t["contexts"]
    for b in res["blocks"].index:
        if b in t["alignment"].index and np.isfinite(t["alignment"].at[b, "offset_s"]):
            vc.plot_block(res, b, imu, vic, raw, out, show=True)
    return t


def show_vicon_across(results, tables, out_dir):
    """Pooled Bland-Altman over the recordings with Vicon data, without the marked cells, for each hip variant."""
    items = [(results[s], t) for s, t in tables.items() if t]
    if not items:
        print("no recording with Vicon data.")
        return
    vc = importlib.import_module("vicon")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = sorted({v for _, t in items for v in t["variant_results"]})
    for v in variants:
        pooled, left_out = vc.pooled_bland_altman(items, v)
        _line(f"Pooled Bland-Altman (IMU - Vicon) over {len(items)} recording(s), hips: {v}; marked cells left out:")
        _display(pooled.round(2))
        if len(left_out):
            _display(left_out)
        name = v.replace(" ", "_")
        pooled.to_csv(out_dir / f"vicon_pooled_bland_altman_{name}.csv")
        left_out.to_csv(out_dir / f"vicon_left_out_{name}.csv", index=False)
