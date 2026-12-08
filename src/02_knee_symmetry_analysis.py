"""
02_knee_symmetry_analysis.py
============================
Shared core of notebooks 02a (pilot: squat / lunge, development data) and 02b (validation: sit-to-stand against a
reference system): raw IMU session -> knee and hip axes -> knee, hip and lower-back angles -> repetitions ->
per-repetition metrics and left/right symmetry -> quality gate / agreement with the reference.
Only numpy, pandas, scipy (and matplotlib for the plots).

    raw, events, meta = load_session(DATA_DIR, STEM)                       # step 1: load
    clean, report     = check_integrity(raw, fs)                           #         drop invalid frames
    t, gyro, acc, valid, sync = synchronise(clean, events, fs)             #         one clock for all sensors
    axes, knee, q, w  = knee_quality(t, gyro, acc, valid, events, fs)      # step 2: knee axes and fused knee angles
    hip_axes, hip, back, hip_q, phase = hip_quality(...)                   # steps 3-4: hip angles, lower-back tilt
    trials            = segment_trials(events, tw, knee, fs)               # step 5: squat / lunge / sit_to_stand trials
    reps, summary, curve_index = exercise_metrics(tw, trials, knee, hip, back, fs)   # repetitions, metrics, symmetry
    plot_rep_curves(...)                                                   # step 6: angle curves of one trial
    table, verdict    = session_checks(...)                                # step 7: which results are usable
    t, imu, ref, lag  = align(t_imu, imu, t_ref, ref)                      # step 8: agreement with a reference
    compare_scalars(...), compare_curves(...), symmetry_agreement(...)

Conventions: time in seconds since the first received sample, gyro in rad/s, acc in m/s^2,
angles in degrees, all angles 0 in ``static_pose`` (standing) and flexion positive.
"""

import json
from typing import TypedDict

import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

G = 9.81
ACC_COLS = ["acc_x", "acc_y", "acc_z"]
GYRO_COLS = ["gyro_x", "gyro_y", "gyro_z"]
LEGS = {                                  # leg -> (thigh sensor, shank sensor, calibration phase)
    "R": ("femur_R", "tibia_R", "calib_right"),
    "L": ("femur_L", "tibia_L", "calib_left"),
}
EXERCISES = ("squat", "lunge", "walk", "sit_to_stand")
REP = dict(min_peak_deg=30.0,             # a repetition reaches at least this flexion
           prominence_deg=20.0,           # ... and rises this much above its surroundings
           min_distance_s=0.6)            # minimum time between two peaks of one knee
STS = dict(seated_frac=0.85,              # sit-to-stand: seated = above 85 % of the knee's own range
           stand_frac=0.15,               # ... standing = below 15 % of it
           min_duration_s=1.5,            # ... a shorter seated -> standing -> seated cycle is not a repetition
           still_frac=0.10)               # ... its ends: where the knee speed falls below 10 % of its peak


# =============================================================================
# Step 1: loading, integrity check, synchronisation
# =============================================================================

def load_session(data_dir, stem):
    """Raw samples, protocol events and meta data. All times in seconds since the first received sample."""
    raw = pd.read_csv(data_dir / f"{stem}.csv")
    events = pd.read_csv(data_dir / f"{stem}_events.csv")
    meta_path = data_dir / f"{stem}_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return *prepare_session(raw, events), meta


def pre_check_label(meta):
    """"pre-check FAILED" if the recorder's pre-exercise check failed (``pre_check_failed`` in the meta file, or, for
    older files, any FAIL in ``pre_check``), else "". Printed at the top of notebooks 02a / 02b and put in plot titles."""
    meta = meta or {}
    failed = meta.get("pre_check_failed")
    if failed is None:
        failed = any(str(v).startswith("FAIL") for v in (meta.get("pre_check") or {}).values())
    return "pre-check FAILED" if failed else ""


def prepare_session(raw, events):
    """Times in seconds since the first received sample (also for a recording that is still running).

    A ``pre_roll`` phase (notebook 01: sensors streaming while waiting for the approval) is dropped with its samples,
    so it never enters the integrity check, the synchronisation or any analysis window; time zero is then the first
    sample received after the approval."""
    raw, events = raw.copy(), events.copy()
    raw["pc_timestamp"] = pd.to_datetime(raw["pc_timestamp"], errors="coerce")
    if "pre_roll" in set(events["phase"]):
        approved = pd.to_datetime(events.loc[events["phase"] == "pre_roll", "end"].iloc[0])
        raw = raw[raw["pc_timestamp"] >= approved].reset_index(drop=True)
        events = events[events["phase"] != "pre_roll"].reset_index(drop=True)
    origin = raw["pc_timestamp"].min()
    raw["t_pc"] = (raw["pc_timestamp"] - origin).dt.total_seconds()
    raw["t_sensor"] = pd.to_numeric(raw["sensor_timestamp_ms"], errors="coerce") / 1000.0
    raw[ACC_COLS + GYRO_COLS] = raw[ACC_COLS + GYRO_COLS].apply(pd.to_numeric, errors="coerce")
    for col in ("start", "end"):
        events[col + "_s"] = (pd.to_datetime(events[col], errors="coerce") - origin).dt.total_seconds()
    return raw, events[["phase", "start_s", "end_s"]]


def check_integrity(raw, fs, acc_limit=16 * G, gyro_limit=2000.0, max_gap_s=0.1):
    """Flag invalid frames per sensor. Returns (clean samples, report with one row per sensor).

    A frame is invalid if a value is missing/NaN/inf, a timestamp is unreadable, a value is outside the
    sensor range (``acc_limit`` m/s^2, ``gyro_limit`` deg/s), or the sensor clock is duplicated / runs backwards.
    """
    values = raw[ACC_COLS + GYRO_COLS]
    bad = pd.DataFrame(index=raw.index)
    bad["missing"] = ~np.isfinite(values).all(axis=1)
    bad["bad_timestamp"] = raw["t_pc"].isna() | raw["t_sensor"].isna()
    bad["out_of_range"] = (values[ACC_COLS].abs() > acc_limit).any(axis=1) | \
                          (values[GYRO_COLS].abs() > gyro_limit).any(axis=1)
    # the sensor clock must strictly increase: compare with the largest time seen so far for that sensor
    latest = raw.groupby("role")["t_sensor"].cummax().groupby(raw["role"]).shift()
    bad["duplicate_or_backwards"] = raw["t_sensor"] <= latest
    dropped = bad.any(axis=1)

    clean = raw.loc[~dropped].sort_values(["role", "t_sensor"])
    report = bad.groupby(raw["role"]).sum()
    report.insert(0, "samples", raw.groupby("role").size())
    report["kept_pct"] = 100 * (1 - dropped.groupby(raw["role"]).sum() / report["samples"])
    dt = clean.groupby("role")["t_sensor"].diff()
    report["gaps"] = (dt > 1.5 / fs).groupby(clean["role"]).sum()
    report[f"gaps_>{max_gap_s}s"] = (dt > max_gap_s).groupby(clean["role"]).sum()
    report["max_gap_ms"] = 1000 * dt.groupby(clean["role"]).max()
    return clean, report.round(2)


def phase_window(events, phase, trim_s=0.0):
    """(start, end) of one protocol phase in seconds, shrunk by trim_s at both ends."""
    row = events.loc[events["phase"] == phase]
    if row.empty:
        raise KeyError(f"phase '{phase}' not in the events file: {list(events['phase'])}")
    return row["start_s"].iloc[0] + trim_s, row["end_s"].iloc[0] - trim_s


def phase_mask(events, t, phase, trim_s=1.0):
    """Boolean mask over the time axis t for one protocol phase (trimmed at both ends)."""
    a, b = phase_window(events, phase, trim_s)
    return (t >= a) & (t <= b)


def pose_after(events, phase):
    """Name of the first standing pose (``static_pose*``) after ``phase`` in the events file."""
    names = list(events["phase"])
    return next(p for p in names[names.index(phase) + 1:] if p.startswith("static_pose"))


class ExerciseSpec(TypedDict):
    """One entry of ``EXERCISE_REGISTRY`` (notebook 02, configuration cell)."""
    description: str
    expected_reps: int          # per knee in the protocol; 0 = not recorded
    expected_hip_reps: int      # per hip (lunge: only the front hip flexes deeply)
    duration_s: float           # planned recording time of the phase
    detection: dict             # repetition detection: ``REP``-style (peaks) or ``STS``-style (sit-to-stand)


def planned_protocol(timeline, registry, hold_s):
    """Planned phases [(name, duration_s)] in recording order.

    ``timeline`` {phase: s} holds the fixed part; its entry ``exercise_trials`` is replaced by every exercise of
    ``registry`` with ``expected_reps`` > 0, each followed by a ``hold_s`` standing pose. ``setup_buffer`` (the
    countdown before the first phase) is not a recorded phase and is left out.
    """
    n_pose = sum(p.startswith("static_pose") for p in timeline)
    out = []
    for phase, dur in timeline.items():
        if phase == "exercise_trials":
            for name, ex in registry.items():
                if ex["expected_reps"] > 0:
                    n_pose += 1
                    out += [(name, ex["duration_s"]), (f"static_pose_{n_pose}", hold_s)]
        elif phase != "setup_buffer":
            out.append((phase, dur))
    return out


def check_protocol(events, planned):
    """Planned against recorded phases: one row per phase of either, durations in s (planned 0 = any length)."""
    rec = events.set_index("phase")
    rec = (rec["end_s"] - rec["start_s"]).round(1)
    plan = pd.Series(dict(planned), dtype=float)
    out = pd.DataFrame({"planned_s": plan, "recorded_s": rec})
    out["check"] = np.where(out.isna().any(axis=1), "missing", np.where((out.planned_s > 0) & ((out.planned_s - out.recorded_s).abs() > 1), "differs", "ok"))
    return out.loc[list(dict.fromkeys(list(plan.index) + list(rec.index)))]


def sensor_tilt_change(acc, t, events, ref_phase="static_pose", trim_s=1.0):
    """Change of the gravity direction (deg) in every sensor between ``ref_phase`` and each later standing pose.

    Standing still, gravity is fixed in a sensor that sits still on its segment, so a change means the sensor moved
    on the body or the subject stood differently (a few degrees from posture are normal). One row per sensor.
    """
    poses = [p for p in events["phase"] if p.startswith("static_pose_")]
    def up(role, phase):
        a = acc[role][phase_mask(events, t, phase, trim_s)].mean(axis=0)
        return a / np.linalg.norm(a)
    return pd.DataFrame({role: {p: np.degrees(np.arccos(np.clip(up(role, ref_phase) @ up(role, p), -1, 1)))
                                for p in poses} for role in acc}).T


def jump_signal(t, acc_norm, grid):
    """|acc| deviation from rest on a time grid: every sensor sees a jump landing as a peak, whatever its mounting."""
    x = np.abs(np.interp(grid, t, acc_norm) - np.median(acc_norm))
    return gaussian_filter1d(x, 4.0)


def xcorr_delay(ref, x, fs, max_lag_s=0.6):
    """Delay (s) of x relative to ref at the peak of the normalised cross-correlation (sub-sample)."""
    ref, x = (ref - ref.mean()) / ref.std(), (x - x.mean()) / x.std()
    c = signal.correlate(x, ref, mode="full") / len(ref)
    lags = signal.correlation_lags(len(x), len(ref), mode="full")
    keep = np.abs(lags) <= max_lag_s * fs
    c, lags = c[keep], lags[keep]
    i = int(np.clip(np.argmax(c), 1, len(c) - 2))
    frac = 0.5 * (c[i - 1] - c[i + 1]) / (c[i - 1] - 2 * c[i] + c[i + 1])    # parabola through the peak
    return (lags[i] + frac) / fs, c[i]


def hinge_delay(t_f, g_f, t_t, g_t, window, fs, max_shift_s=0.15, step_s=0.005):
    """Delay (s) of the shank data behind the thigh data that minimises the knee hinge-fit ``rel_rms`` in
    ``window`` (start, end), on the sensors' own time stamps. Grid search + parabola; also returns the rel_rms there."""
    grid = np.arange(window[0], window[1], 1 / fs)
    gf = np.column_stack([np.interp(grid, t_f, g_f[:, k]) for k in range(3)])
    shifts = np.arange(-max_shift_s, max_shift_s + step_s / 2, step_s)
    score = np.array([estimate_knee_axis(gf, np.column_stack([np.interp(grid + d, t_t, g_t[:, k]) for k in range(3)]),
                                         fs)[2]["rel_rms"] for d in shifts])
    i = int(np.clip(np.argmin(score), 1, len(score) - 2))
    den = score[i - 1] - 2 * score[i] + score[i + 1]
    frac = 0.5 * (score[i - 1] - score[i + 1]) / den if den > 0 else 0.0
    return shifts[i] + frac * step_s, score[i]


def synchronise(clean, events, fs, ref_role="pelvis", margin_s=1.5, max_gap_s=0.1, shank_sync="jump", extra_windows=(),
                fit="two_point"):
    """All sensors on one uniform time grid. Returns t, gyro (rad/s), acc (m/s^2), valid mask, sync table.

    1. coarse: sensor clock -> PC clock, from the batches with the shortest Bluetooth delay
    2. fine:   cross-correlate the jumps of sync_start / sync_end with the reference sensor
    3. the two delays give a linear clock drift; all channels are resampled onto one grid.
       Grid frames inside a gap longer than ``max_gap_s`` of any sensor are marked invalid.

    ``shank_sync``: how the shank (tibia) sensors get their fine delay. "jump" (default): their own jump
    cross-correlation, like every sensor. "thigh": the delay of the thigh sensor of the same leg (no shank shift
    against the thigh). "hinge": "thigh" plus the shift that minimises the knee hinge fit in the leg's calibration
    phase (``hinge_delay``); without a calibration phase as "thigh". The table then has ``applied_delay_ms``.

    ``extra_windows``: further jump windows [(name, start, end), ...] (s, the reference sensor's coarse clock = the
    analysis clock, margins included), e.g. the jumps before each block (``pilot_blocks.find_block_jumps``); their
    delays are measured like those of the sync phases (columns ``<name>_delay_ms`` / ``_corr``, and ``<name>_centre_s``
    for every window). ``fit``: "two_point" (default): the line through the first two delays (sync_start, sync_end);
    "line": least-squares line through all delays (sync phases and extra windows). With the defaults the result is
    unchanged.
    """
    if shank_sync not in ("jump", "thigh", "hinge"):
        raise ValueError(f"shank_sync must be 'jump', 'thigh' or 'hinge', not {shank_sync!r}")
    if fit not in ("two_point", "line"):
        raise ValueError(f"fit must be 'two_point' or 'line', not {fit!r}")
    report_centres = bool(extra_windows) or fit != "two_point"
    sensors = {r: g for r, g in clean.groupby("role")}

    # 1. coarse alignment
    t_coarse = {}
    for r, g in sensors.items():
        first = ~g["t_pc"].duplicated()                          # first sample of each batch
        t_coarse[r] = g["t_sensor"].to_numpy() + np.percentile((g["t_pc"] - g["t_sensor"])[first], 5)
    acc_norm = {r: np.linalg.norm(g[ACC_COLS].to_numpy(), axis=1) for r, g in sensors.items()}

    # 2. fine: delay of every sensor against the reference in each jump window
    table, delays, centres = {r: {} for r in sensors}, {r: [] for r in sensors}, []
    windows = []
    for phase in ("sync_start", "sync_end"):
        if phase not in set(events["phase"]):
            continue
        a, b = phase_window(events, phase)
        windows.append((phase, a - margin_s, b + margin_s))
    windows += list(extra_windows)
    for phase, a, b in windows:
        a = max(a, max(t[0] for t in t_coarse.values()))
        b = min(b, min(t[-1] for t in t_coarse.values()))
        if b - a < 5:
            continue
        grid = np.arange(a, b, 1 / fs)
        ref = jump_signal(t_coarse[ref_role], acc_norm[ref_role], grid)
        centres.append(0.5 * (a + b))
        for r in sensors:
            d, c = xcorr_delay(ref, jump_signal(t_coarse[r], acc_norm[r], grid), fs)
            delays[r].append(d)
            table[r][f"{phase}_delay_ms"], table[r][f"{phase}_corr"] = 1000 * d, c
            if report_centres:
                table[r][f"{phase}_centre_s"] = centres[-1]

    shanks = {tibia: femur for femur, tibia, _ in LEGS.values() if tibia in sensors and femur in sensors}
    if shank_sync != "jump":
        for tibia, femur in shanks.items():
            delays[tibia] = list(delays[femur])

    # 3. delay as a linear function of time (clock drift), then resample
    t_common = {}
    for r in sensors:
        d = delays[r]
        if fit == "line" and len(d) >= 2:
            slope, at_c0 = np.polyfit(np.asarray(centres) - centres[0], d, 1)
        else:
            slope = (d[1] - d[0]) / (centres[1] - centres[0]) if len(d) >= 2 else 0.0
            at_c0 = d[0]
        t_common[r] = t_coarse[r] - (at_c0 + slope * (t_coarse[r] - centres[0]))
        table[r]["drift_ppm"] = 1e6 * slope
        if shank_sync != "jump":
            table[r]["applied_delay_ms"] = 1000 * d[0]
        if report_centres:
            table[r]["fit"], table[r]["fit_delay_at_c0_ms"], table[r]["fit_c0_s"] = fit, 1000 * at_c0, centres[0]

    if shank_sync == "hinge":
        for femur, tibia, calib in LEGS.values():
            if tibia not in shanks or calib not in set(events["phase"]):
                continue
            g = {r: np.deg2rad(sensors[r][GYRO_COLS].to_numpy()) for r in (femur, tibia)}
            d, _ = hinge_delay(t_common[femur], g[femur], t_common[tibia], g[tibia],
                               phase_window(events, calib, 1.0), fs)
            t_common[tibia] = t_common[tibia] - d
            table[tibia]["applied_delay_ms"] += 1000 * d

    t = np.arange(max(v[0] for v in t_common.values()), min(v[-1] for v in t_common.values()), 1 / fs)
    gyro, acc, valid = {}, {}, np.ones(len(t), bool)
    for r, g in sensors.items():
        gyro[r] = np.deg2rad(np.column_stack([np.interp(t, t_common[r], g[c]) for c in GYRO_COLS]))
        acc[r] = np.column_stack([np.interp(t, t_common[r], g[c]) for c in ACC_COLS])
        # a grid frame inside a long gap of ANY sensor has no real data behind it
        i = np.searchsorted(t_common[r], t).clip(1, len(t_common[r]) - 1)
        valid &= (t_common[r][i] - t_common[r][i - 1]) <= max_gap_s
    return t, gyro, acc, valid, pd.DataFrame(table).T


# =============================================================================
# Step 2: knee axis (closed form) and knee angle
# =============================================================================

def lowpass(x, fs, fc_hz, order=4):
    return signal.sosfiltfilt(signal.butter(order, fc_hz, fs=fs, output="sos"), x, axis=0)


def highpass(x, fs, fc_hz, order=1):
    return signal.sosfiltfilt(signal.butter(order, fc_hz, btype="high", fs=fs, output="sos"), x, axis=0)


def dominant_axis(g):
    """Axis about which a segment rotates most: first right-singular vector of the (N, 3) gyro samples."""
    return np.linalg.svd(g, full_matrices=False)[2][0]


def axis_from_constraint(g_known, j_known, g_other):
    """Axis of the other segment from ||g_o x j_o||^2 = ||g_k x j_k||^2, given the axis of one segment.

    g_o^T M g_o = ||g_o||^2 - ||g_k x j_k||^2 is linear in the 6 entries of the symmetric M = j_o j_o^T.
    """
    x, y, z = g_other.T
    A = np.column_stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z])
    rhs = (g_other ** 2).sum(1) - (np.cross(g_known, j_known) ** 2).sum(1)
    m = np.linalg.lstsq(A, rhs, rcond=None)[0]
    M = np.array([[m[0], m[3], m[4]], [m[3], m[1], m[5]], [m[4], m[5], m[2]]])
    return np.linalg.eigh(M)[1][:, -1]                  # eigenvector of the largest eigenvalue


def estimate_knee_axis(g_femur, g_tibia, fs, min_rate=0.5):
    """Knee axis (j1 in the femur frame, j2 in the tibia frame) and fit quality from calibration gyro data.

    j2 = dominant rotation axis of the shank, j1 = closed-form solution of the hinge constraint given j2.
    Samples where neither segment rotates faster than ``min_rate`` rad/s are ignored.
    """
    g1, g2 = lowpass(g_femur, fs, 15), lowpass(g_tibia, fs, 15)
    moving = (np.linalg.norm(g1, axis=1) > min_rate) | (np.linalg.norm(g2, axis=1) > min_rate)
    if moving.sum() < 50:                    # the leg hardly moved: fit on everything, the low excitation shows it
        moving[:] = True
    g1, g2 = g1[moving], g2[moving]
    j2 = dominant_axis(g2)
    j1 = axis_from_constraint(g2, j2, g1)
    perp1, perp2 = np.linalg.norm(np.cross(g1, j1), axis=1), np.linalg.norm(np.cross(g2, j2), axis=1)
    rms = np.sqrt(np.mean((perp1 - perp2) ** 2))
    excitation = np.mean(0.5 * (perp1 + perp2))
    return j1, j2, dict(n_samples=int(moving.sum()), rms_rad_s=rms, excitation_rad_s=excitation,
                        rel_rms=rms / excitation)


def _sph(x):
    """Unit vector from two angles (Seel et al. 2014): (cos p cos t, cos p sin t, sin p)."""
    return np.array([np.cos(x[0]) * np.cos(x[1]), np.cos(x[0]) * np.sin(x[1]), np.sin(x[0])])


def estimate_knee_axis_joint(g_femur, g_tibia, fs, min_rate=0.5, n_starts=8, seed=0):
    """Like ``estimate_knee_axis`` (same filter, samples and quality numbers), but both axes are optimised together:
    non-linear least squares (``scipy.optimize.least_squares``, Levenberg-Marquardt) of the Seel residual
    ||g1 x j1|| - ||g2 x j2||, started from the closed form and ``n_starts`` random axes; the lowest cost wins.
    The signs of j1 and j2 are not identifiable here, as in the closed form."""
    j1, j2, _ = estimate_knee_axis(g_femur, g_tibia, fs, min_rate)
    g1, g2 = lowpass(g_femur, fs, 15), lowpass(g_tibia, fs, 15)
    moving = (np.linalg.norm(g1, axis=1) > min_rate) | (np.linalg.norm(g2, axis=1) > min_rate)
    if moving.sum() < 50:
        moving[:] = True
    g1, g2 = g1[moving], g2[moving]
    fun = lambda x: np.linalg.norm(np.cross(g1, _sph(x[:2])), axis=1) - np.linalg.norm(np.cross(g2, _sph(x[2:])), axis=1)
    angles = lambda j: [np.arcsin(np.clip(j[2], -1, 1)), np.arctan2(j[1], j[0])]
    rng = np.random.default_rng(seed)
    starts = [np.r_[angles(j1), angles(j2)]] + [rng.uniform(-np.pi, np.pi, 4) for _ in range(n_starts)]
    best = min((least_squares(fun, x0, method="lm") for x0 in starts), key=lambda r: r.cost)
    j1, j2 = _sph(best.x[:2]), _sph(best.x[2:])
    perp1, perp2 = np.linalg.norm(np.cross(g1, j1), axis=1), np.linalg.norm(np.cross(g2, j2), axis=1)
    rms = np.sqrt(np.mean((perp1 - perp2) ** 2))
    excitation = np.mean(0.5 * (perp1 + perp2))
    return j1, j2, dict(n_samples=int(moving.sum()), rms_rad_s=rms, excitation_rad_s=excitation,
                        rel_rms=rms / excitation)


def plane_angle(a, j):
    """Angle (rad) of the vectors a inside the plane perpendicular to j (fixed in-plane basis)."""
    c = np.eye(3)[np.argmin(np.abs(j))]
    x = np.cross(j, c)
    x /= np.linalg.norm(x)
    y = np.cross(j, x)
    return np.arctan2(a @ y, a @ x)


def knee_angle(g1, g2, a1, a2, j1, j2, ref, fs, tau_s=2.0, wrap_acc=False):
    """Fused knee angle (deg) from femur (1) and tibia (2) data. ``ref`` marks the standing pose (angle = 0).

    Gyro angle (integral of g1.j1 - g2.j2, bias removed in ``ref``) above, accelerometer angle (gravity in the
    joint plane) below the crossover 1 / (2 pi tau_s); the two zero-phase first-order filters add up to one.
    ``wrap_acc``: whole-turn slips of the accelerometer angle (relative to ``ref``) removed before the filter
    (``acc_turn_slips``). The unwrapped accelerometer angle can slip by whole turns when gravity in the joint plane is
    not defined (impacts such as jumps, gravity near the knee axis); a knee never leaves +-180 deg with either sign.
    Only the NET turns of each slip event are removed, from the event's last crossing on, and inside such an event the
    accelerometer angle is bridged linearly; an excursion past 180 deg that comes back (net 0) is left as it is.
    Without a net slip the result is bit-identical to ``wrap_acc=False``.
    """
    rate = g1 @ j1 - g2 @ j2
    alpha_gyr = np.cumsum(rate - rate[ref].mean()) / fs
    alpha_acc = np.unwrap(plane_angle(lowpass(a2, fs, 3), j2) - plane_angle(lowpass(a1, fs, 3), j1))
    alpha_gyr -= alpha_gyr[ref].mean()
    alpha_acc -= alpha_acc[ref].mean()
    if wrap_acc:
        turns, events = acc_turn_slips(alpha_acc, fs)
        if turns.any():
            alpha_acc = alpha_acc - 2 * np.pi * turns
            for a, b in events:                     # inside a slip event the accelerometer angle has no meaning
                if turns[b + 1] != turns[a]:        # (impact): bridged linearly, only where the event changes turns
                    alpha_acc[a + 1:b + 1] = np.interp(np.arange(a + 1, b + 1), [a, b + 1], alpha_acc[[a, b + 1]])
    fc = 1 / (2 * np.pi * tau_s)
    return np.degrees(lowpass(alpha_acc, fs, fc, order=1) + highpass(alpha_gyr, fs, fc, order=1))


def acc_turn_slips(alpha, fs, merge_s=2.0):
    """Whole turns carried by an unwrapped angle ``alpha`` (rad, 0 = reference) as a slip correction: per sample the
    number of turns by which ``alpha`` lies outside [-pi, pi), held at its value before each event until the event's
    last crossing (crossings of +-pi closer than ``merge_s`` form one event). Returns (turns: int array, events: list
    of (first, last) crossing indices; a crossing at index i lies between samples i and i + 1)."""
    k = np.round((alpha - ((alpha + np.pi) % (2 * np.pi) - np.pi)) / (2 * np.pi)).astype(int)
    ch = np.flatnonzero(np.diff(k))
    events = []
    for i in ch:
        if events and i - events[-1][1] <= merge_s * fs:
            events[-1][1] = i
        else:
            events.append([i, i])
    turns = k.copy()
    for a, b in events:
        turns[a + 1:b + 1] = k[a]
    return turns, [tuple(e) for e in events]


def signed_knee_angle(g1, g2, a1, a2, j1, j2, ref, check, fs, tau_s=2.0, hyperext_deg=10.0, wrap_acc=False):
    """Try both relative signs of j2; keep the one whose angle hyper-extends least (in ``check``), flexion positive.

    Returns (angle in deg, chosen sign of j2, {sign: fraction of ``check`` below -hyperext_deg}).
    ``wrap_acc``: see ``knee_angle``.
    """
    candidates = {}
    for s in (+1, -1):
        alpha = knee_angle(g1, g2, a1, a2, j1, s * j2, ref, fs, tau_s, wrap_acc=wrap_acc)
        lo, hi = np.percentile(alpha[check], [1, 99])
        alpha = alpha if hi >= -lo else -alpha                 # the larger excursion is flexion
        candidates[s] = (np.mean(alpha[check] < -hyperext_deg), alpha)
    s = min(candidates, key=lambda k: candidates[k][0])
    return candidates[s][1], s, {k: v[0] for k, v in candidates.items()}


def knee_quality(t, gyro, acc, valid, events, fs, min_rate=0.5, tau_s=2.0, hyperext_deg=10.0, min_other=0.1,
                 trim_s=1.0, axis_method="closed", knee_wrap=False, axis_phases=None):
    """Step 2 for both legs: knee axes, fused angles and the quality numbers.

    Window: start of ``static_pose`` to the start of ``sync_end`` (or the end of the data). The sign is chosen in the
    exercise part (after the standing pose that follows ``calib_left``); if there is no exercise yet or it cannot tell
    the signs apart (the other sign hyper-extends less than ``min_other``), the leg's straight-leg swing phase
    (``swing_right`` / ``swing_left``) decides, or, if it was not recorded, the leg's own calibration + exercise.
    ``axis_method``: "closed" (default, ``estimate_knee_axis``) or "joint" (``estimate_knee_axis_joint``).
    ``knee_wrap``: whole-turn slips of the accelerometer angle removed (``knee_angle(wrap_acc=True)``); default off.
    ``axis_phases``: phases whose data estimate the knee axes of both legs (e.g. the normal sit-to-stand blocks);
    None (default) = each leg's own calibration phase.
    Returns axes {leg: (j1, j2)}, knee {leg: deg}, quality {leg: dict} and the window masks.
    """
    estimate = {"closed": estimate_knee_axis, "joint": estimate_knee_axis_joint}[axis_method]
    end = phase_window(events, "sync_end")[0] if "sync_end" in set(events["phase"]) else t[-1]
    win = (t >= phase_window(events, "static_pose")[0]) & (t <= end)
    tw = t[win]
    w = dict(win=win, tw=tw, valid_w=valid[win], ref=phase_mask(events, tw, "static_pose", trim_s),
             after_calib=tw >= phase_window(events, pose_after(events, "calib_left"))[1],
             static_poses=[p for p in events["phase"] if p.startswith("static_pose_")])
    axes, knee, quality = {}, {}, {}
    for leg, (femur, tibia, calib) in LEGS.items():
        if axis_phases:
            m = np.any([phase_mask(events, t, p, trim_s) for p in axis_phases], axis=0) & valid
        else:
            m = phase_mask(events, t, calib, trim_s) & valid
        j1, j2, q = estimate(gyro[femur][m], gyro[tibia][m], fs, min_rate=min_rate)
        args = (gyro[femur][win], gyro[tibia][win], acc[femur][win], acc[tibia][win], j1, j2, w["ref"])
        sign_window, hyper = "exercise", {1: 0.0, -1: 0.0}
        if w["after_calib"].sum() > 2 * fs:
            knee[leg], s, hyper = signed_knee_angle(*args, w["after_calib"], fs, tau_s, hyperext_deg, wrap_acc=knee_wrap)
        if max(hyper.values()) < min_other:              # no exercise yet, or it cannot tell the signs apart:
            swing = calib.replace("calib", "swing")      # straight-leg swings, if recorded: the wrong sign
            if swing in set(events["phase"]):            # hyper-extends in every backward swing
                sign_window, own = swing, phase_mask(events, tw, swing, trim_s)
            else:                                        # the wrong sign hyper-extends in the leg swings
                sign_window = "calibration + exercise"
                own = phase_mask(events, tw, calib, trim_s) | w["after_calib"]
            knee[leg], s, hyper = signed_knee_angle(*args, own, fs, tau_s, hyperext_deg, wrap_acc=knee_wrap)
        axes[leg] = (j1, s * j2)
        drift = {f"{p} (deg)": knee[leg][phase_mask(events, tw, p, trim_s)].mean() for p in w["static_poses"]}
        quality[leg] = dict(j1=np.round(j1, 3), j2=np.round(j2, 3), **q, sign=f"{s:+d} j2", sign_window=sign_window,
                            hyperext_chosen=hyper[s], hyperext_other=hyper[-s], **drift,
                            drift_deg=max(map(abs, drift.values()), default=0.0))
    return axes, knee, quality, w


# =============================================================================
# Steps 3-4: hip axis, hip angles (3 degrees of freedom) and lower-back tilt
# =============================================================================

HIP_ANGLES = ("flexion", "adduction", "rotation")


def hip_axis(g_pelvis, g_femur, fs, min_rate=0.5):
    """Hip flexion axis in the pelvis frame (jp) and the femur frame (jf) from a flexion-dominated movement (squat).

    Both are the dominant rotation axis of their sensor. ``dominance_*`` is the share of the rotation about the
    axis: close to 1 = flexion dominates and the axis is well defined. The relative sign of the two axes is
    decided later by gravity (``hip_angles``).
    """
    gp, gf = lowpass(g_pelvis, fs, 15), lowpass(g_femur, fs, 15)
    moving = np.linalg.norm(gf, axis=1) > min_rate
    gp, gf = gp[moving], gf[moving]
    jp, jf = dominant_axis(gp), dominant_axis(gf)
    dominance = lambda g, j: np.sum((g @ j) ** 2) / np.sum(g ** 2)
    return jp, jf, dict(n_samples=int(moving.sum()), dominance_pelvis=dominance(gp, jp),
                        dominance_femur=dominance(gf, jf))


def anatomical_frame(up, j):
    """Segment frame in sensor coordinates (columns x, y, z): y = up, z = flexion axis made perpendicular to y,
    x = y x z (forward)."""
    y = up / np.linalg.norm(up)
    z = j - (j @ y) * y
    z /= np.linalg.norm(z)
    return np.column_stack([np.cross(y, z), y, z])


def _rotvec_to_matrix(v):
    """Rotation matrix of the rotation vector v (Rodrigues)."""
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = v / angle
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def relative_orientation(g_p, g_f, a_p, a_f, R0, fs, tau_s=2.0, sigma_ms2=2.0):
    """Rotation R(t) (N, 3, 3) from femur-sensor to pelvis-sensor coordinates, starting at R0, and the tilt error
    (N,): angle (rad) between gravity of the two sensors before each correction.

    Gyroscopes:  R <- Exp(-T g_p) R Exp(T g_f).
    Gravity:     when the sensors do not accelerate both accelerometers point up, so R u_f = u_p. The remaining
                 tilt is removed with the weight T / (tau + T) per sample (the knee's complementary filter with a
                 rotation as state), lowered when |a| deviates from g. Rotation about the vertical is not corrected.
    """
    T = 1 / fs
    lam = T / (tau_s + T)
    ap, af = lowpass(a_p, fs, 3), lowpass(a_f, fs, 3)
    norm_p, norm_f = np.linalg.norm(ap, axis=1), np.linalg.norm(af, axis=1)
    up, uf = ap / norm_p[:, None], af / norm_f[:, None]
    gate = np.exp(-0.5 * (np.maximum(np.abs(norm_p - G), np.abs(norm_f - G)) / sigma_ms2) ** 2)
    R, out, err = np.array(R0, float), np.empty((len(g_p), 3, 3)), np.empty(len(g_p))
    for k in range(len(g_p)):
        R = _rotvec_to_matrix(-T * g_p[k]) @ R @ _rotvec_to_matrix(T * g_f[k])
        v = R @ uf[k]
        axis = np.cross(v, up[k])
        s = np.linalg.norm(axis)
        err[k] = np.arctan2(s, v @ up[k])
        if s > 1e-9:
            R = _rotvec_to_matrix(lam * gate[k] * err[k] * axis / s) @ R
        out[k] = R
    return out, err


HIP_TIEBREAK = dict(seated_peak_deg=40.0,   # rule 1: hip flexion peak in the sit-to-stand blocks above this
                    min_knee_r=0.0)          # rule 2: correlation of hip with knee flexion there above this


def hip_angles(g_p, g_f, a_p, a_f, jp, jf, ref, check, fs, side, tau_s=2.0, pairing="auto", knee=None, sts=None,
               gate=None, info=None):
    """Hip flexion, adduction and internal rotation in degrees (N, 3), 0 in the standing pose ``ref``.

    The gyroscope bias and "up" of both sensors come from ``ref``, where the anatomical frames coincide. The
    relative rotation in the anatomical frames, H = A_p^T R A_f, is split in the ISB order Z-X-Y: flexion about
    the pelvis medio-lateral axis, adduction about the floating axis, rotation about the femur long axis.

    Sign of the axes: with the wrong relative sign of jp and jf the frames are turned by 180 deg about the vertical,
    and a forward tilt of the thigh is predicted as a backward tilt, so gravity disagrees. Both pairings are run;
    the one with the smaller mean tilt error in ``check`` is kept. Flexion is then made positive (larger excursion
    in ``check``), and the left side is mirrored so that adduction and internal rotation are positive for both legs.
    Returns (angles, {pairing: mean tilt error in deg}).

    ``pairing``: "auto" (default): the pairing with the smaller tilt error. "tiebreak": the same while the ratio of the
    two tilt errors is at least ``gate`` (``GATE["min_pairing_ratio"]``); below it, the pairing that passes more of
    two rules over the sit-to-stand blocks ``sts`` (mask on the angle grid): (1) its hip flexion peak (95th
    percentile) is above ``HIP_TIEBREAK["seated_peak_deg"]``, (2) its hip flexion correlates positively with the knee
    flexion ``knee``; equal = the tilt error decides. ``info`` (dict): filled with both candidates' seated peak, knee
    correlation, tilt error, the pairing chosen by gravity and the rule that decided.
    """
    if pairing not in ("auto", "tiebreak"):
        raise ValueError(f"pairing must be 'auto' or 'tiebreak', not {pairing!r}")
    g_p, g_f = g_p - g_p[ref].mean(axis=0), g_f - g_f[ref].mean(axis=0)
    A_p = anatomical_frame(a_p[ref].mean(axis=0), jp)
    runs = {}
    for s in (+1, -1):
        A_f = anatomical_frame(a_f[ref].mean(axis=0), s * jf)
        R, err = relative_orientation(g_p, g_f, a_p, a_f, A_p @ A_f.T, fs, tau_s)
        runs[s] = (np.degrees(err[check].mean()), np.einsum("ji,njk,kl->nil", A_p, R, A_f))
    def finish(H):
        ang = np.degrees(Rotation.from_matrix(H).as_euler("ZXY"))
        lo, hi = np.percentile(ang[check, 0], [1, 99])
        if hi < -lo:                      # flipping the flexion axis flips flexion and adduction
            ang[:, :2] *= -1
        if side == "L":
            ang[:, 1:] *= -1
        return ang - ang[ref].mean(axis=0)

    errors = {s: v[0] for s, v in runs.items()}
    by_gravity = min(runs, key=lambda s: runs[s][0])
    if pairing == "auto":
        return finish(runs[by_gravity][1]), errors
    gate = GATE["min_pairing_ratio"] if gate is None else gate
    ratio = max(errors.values()) / min(errors.values())
    cand = {s: finish(runs[s][1]) for s in runs}
    rules = {}
    for s, ang in cand.items():
        peak = float(np.percentile(ang[sts, 0], 95)) if sts is not None and sts.any() else np.nan
        r = float(np.corrcoef(ang[sts, 0], knee[sts])[0, 1]) if sts is not None and sts.any() and knee is not None \
            else np.nan
        rules[s] = dict(seated_peak_deg=peak, knee_r=r, rule1=bool(peak > HIP_TIEBREAK["seated_peak_deg"]),
                        rule2=bool(r > HIP_TIEBREAK["min_knee_r"]))
    other = -by_gravity
    chosen, decided = by_gravity, "gravity (ratio at or above the gate)"
    if ratio < gate:
        score = {s: rules[s]["rule1"] + rules[s]["rule2"] for s in rules}
        if score[other] > score[by_gravity]:
            chosen = other
            which = [k for k in ("rule1", "rule2") if rules[other][k] and not rules[by_gravity][k]]
            decided = "tie-breaker: " + " + ".join({"rule1": "seated peak", "rule2": "knee correlation"}[k]
                                                   for k in which)
        else:
            decided = "gravity (tie-breaker undecided)" if score[other] == score[by_gravity] else \
                "tie-breaker agrees with gravity"
    if info is not None:
        info.update(ratio=ratio, gate=gate, by_gravity=by_gravity, chosen=chosen, decided_by=decided,
                    **{f"{'gravity' if s == by_gravity else 'other'} {k}": v for s in rules for k, v in rules[s].items()})
    return cand[chosen], errors


def lower_back_tilt(g_p, a_p, jp, ref, fs, tau_s=2.0):
    """Inclination (deg) of the lower-back (trunk) sensor from the vertical, (N, 2): sagittal (forward +) and
    frontal (right +), 0 in the standing pose ``ref``. Tilt only, no heading.

    Same filter as the hip (``relative_orientation``, gyroscopes + gravity with the same tau and gate), with a virtual
    second sensor that stays upright in the standing pose. The vertical is then expressed in the pelvis frame of
    ``anatomical_frame`` (x forward, y up, z = flexion axis jp). The sign of jp is not known, so the sagittal tilt is
    made positive for its larger excursion (forward lean in sit-to-stand and squats); the frontal tilt flips with it.
    """
    g = g_p - g_p[ref].mean(axis=0)
    A = anatomical_frame(a_p[ref].mean(axis=0), jp)
    upright = np.tile([0.0, G, 0.0], (len(g), 1))
    R, _ = relative_orientation(g, np.zeros_like(g), a_p, upright, A, fs, tau_s)
    v = R[:, :, 1] @ A                                     # the vertical in pelvis anatomical coordinates
    tilt = np.degrees(np.column_stack([np.arctan2(-v[:, 0], v[:, 1]), np.arctan2(-v[:, 2], v[:, 1])]))
    lo, hi = np.percentile(tilt[:, 0], [1, 99])
    tilt = tilt if hi >= -lo else -tilt
    return tilt - tilt[ref].mean(axis=0)


def hip_quality(t, gyro, acc, valid, events, fs, w, knee_axes, calib_phases=("squat", "sit_to_stand", "exercise"),
                min_rate=0.5, tau_s=2.0, trim_s=1.0, pairing="auto", knee=None):
    """Steps 3-4 for both legs: hip axes from the first phase of ``calib_phases`` in the session, hip angles,
    lower-back tilt and the quality numbers. ``w`` and ``knee_axes`` come from ``knee_quality``.
    Returns hip_axes {leg: (jp, jf)}, hip {leg: (N, 3) deg}, back (N, 2) deg, quality {leg: dict}, calibration phase.
    ``pairing`` / ``knee`` ({leg: knee flexion on the window grid}): see ``hip_angles``; with "tiebreak" the
    sit-to-stand blocks are the phases named sit_to_stand* and quality[leg] also holds the tie-breaker's numbers.
    """
    phase = next(p for p in calib_phases if p in set(events["phase"]))
    calib, win, tw = phase_mask(events, t, phase, trim_s) & valid, w["win"], w["tw"]
    pose_mean = lambda x, p: x[phase_mask(events, tw, p, trim_s)].mean(axis=0)
    axes, hip, quality = {}, {}, {}
    for leg, (femur, _, _) in LEGS.items():
        jp, jf, q = hip_axis(gyro["pelvis"][calib], gyro[femur][calib], fs, min_rate=min_rate)
        axes[leg] = (jp, jf)
        tie = {}
        if pairing == "tiebreak":
            sts = np.any([phase_mask(events, tw, p, 0.0) for p in events["phase"] if p.startswith("sit_to_stand")]
                         or [np.zeros(len(tw), bool)], axis=0)
            hip[leg], errors = hip_angles(gyro["pelvis"][win], gyro[femur][win], acc["pelvis"][win], acc[femur][win],
                                          jp, jf, w["ref"], w["after_calib"], fs, leg, tau_s=tau_s, pairing=pairing,
                                          knee=knee[leg], sts=sts, info=tie)
        else:
            hip[leg], errors = hip_angles(gyro["pelvis"][win], gyro[femur][win], acc["pelvis"][win], acc[femur][win],
                                          jp, jf, w["ref"], w["after_calib"], fs, leg, tau_s=tau_s)
        pairing_err = errors
        drift = {f"{p} {a} (deg)": pose_mean(hip[leg][:, i], p) for p in w["static_poses"]
                 for i, a in enumerate(HIP_ANGLES)}
        quality[leg] = dict(jp=np.round(jp, 3), jf=np.round(jf, 3), **q,
                            femur_vs_knee_deg=np.degrees(np.arccos(min(1.0, abs(jf @ knee_axes[leg][0])))),
                            pairing_ratio=max(pairing_err.values()) / min(pairing_err.values()), **drift,
                            drift_deg=max([abs(v) for k, v in drift.items() if "rotation" not in k], default=0.0),
                            **({"tiebreak": tie} if tie else {}))
    back = lower_back_tilt(gyro["pelvis"][win], acc["pelvis"][win], axes["R"][0], w["ref"], fs, tau_s=tau_s)
    return axes, hip, back, quality, phase


# =============================================================================
# Step 5: exercise segmentation and repetitions
# =============================================================================

def find_peaks_deg(alpha, fs, min_peak_deg=REP["min_peak_deg"], prominence_deg=REP["prominence_deg"],
                   min_distance_s=REP["min_distance_s"]):
    """Indices of the knee-flexion peaks (one per repetition / gait cycle)."""
    peaks, _ = signal.find_peaks(alpha, height=min_peak_deg, prominence=prominence_deg,
                                 distance=max(1, int(min_distance_s * fs)))
    return peaks


def suggest_label(aR, aL, peaks_R, peaks_L, fs):
    """Rule-of-thumb exercise label of an unlabelled block: knees together -> squat, alternating -> walk / lunge."""
    if np.corrcoef(aR, aL)[0, 1] >= 0.5:
        return "squat"
    cycle_s = np.median(np.r_[np.diff(peaks_R), np.diff(peaks_L)]) / fs
    return "walk" if cycle_s < 1.6 else "lunge"


def detect_trials(events, tw, angles, fs, phase="exercise", trim_s=1.0, block_gap_s=4.0, min_reps=3,
                  pad_s=1.5, rep=REP):
    """Automatic trials: blocks of flexion peaks of both knees inside ``phase``, labelled by ``suggest_label``."""
    a, b = phase_window(events, phase, trim_s)
    m = (tw >= a) & (tw <= b)
    peak_t = {leg: tw[m][find_peaks_deg(alpha[m], fs, **rep)] for leg, alpha in angles.items()}
    all_t = np.sort(np.concatenate(list(peak_t.values())))
    if len(all_t) == 0:
        return []
    breaks = np.where(np.diff(all_t) > block_gap_s)[0]
    trials = []
    for start, end in zip(np.r_[all_t[0], all_t[breaks + 1]], np.r_[all_t[breaks], all_t[-1]]):
        n = {leg: int(((pt >= start) & (pt <= end)).sum()) for leg, pt in peak_t.items()}
        if min(n.values()) < min_reps:
            continue
        start, end = max(start - pad_s, a), min(end + pad_s, b)
        sel = (tw >= start) & (tw <= end)
        label = suggest_label(angles["R"][sel], angles["L"][sel],
                              find_peaks_deg(angles["R"][sel], fs, **rep),
                              find_peaks_deg(angles["L"][sel], fs, **rep), fs)
        trials.append((label, start, end, "auto (verify!)"))
    return trials


def segment_trials(events, tw, angles, fs, manual_trials=None, exercises=EXERCISES, trim_s=1.0, detect=True,
                   **detect_kw):
    """Trial table: one row per trial with exercise, window and where the label came from.

    Source, in this order: protocol phases whose name starts with one of ``exercises`` (e.g. ``squat``,
    ``lunge``), then ``manual_trials`` ({exercise: [(start_s, end_s), ...]}), then ``detect_trials`` (only if
    ``detect``; otherwise a missing phase is an error).
    """
    phases = [(p, s, e) for p, s, e in events[["phase", "start_s", "end_s"]].itertuples(index=False)
              if str(p).lower().startswith(exercises)]
    if phases:
        trials = [(next(x for x in exercises if p.lower().startswith(x)), s + trim_s, e - trim_s, f"phase '{p}'")
                  for p, s, e in phases]
    elif manual_trials:
        trials = [(ex, s, e, "manual") for ex, windows in manual_trials.items() for s, e in windows]
    elif not detect:
        raise ValueError(f"no phase starting with {exercises} in the events: {list(events['phase'])}")
    else:
        trials = detect_trials(events, tw, angles, fs, trim_s=trim_s, **detect_kw)
    df = pd.DataFrame(trials, columns=["exercise", "start_s", "end_s", "source"]).sort_values("start_s")
    df["trial"] = df["exercise"] + "_" + (df.groupby("exercise").cumcount() + 1).astype(str)
    df["duration_s"] = df["end_s"] - df["start_s"]
    return df.set_index("trial")


def rep_cycles(alpha, peaks, lo, hi):
    """(start, peak, end) indices of every repetition: from the minimum before the peak to the minimum after it."""
    bounds = np.r_[lo, peaks, hi]
    return [(bounds[k - 1] + np.argmin(alpha[bounds[k - 1]:p + 1]), p, p + np.argmin(alpha[p:bounds[k + 1] + 1]))
            for k, p in enumerate(peaks, start=1)]


def find_sit_stand_reps(alpha, fs, seated_frac=STS["seated_frac"], stand_frac=STS["stand_frac"],
                        min_duration_s=STS["min_duration_s"], still_frac=STS["still_frac"], rep_def="seated"):
    """Sit-to-stand repetitions in the knee flexion ``alpha``: rows (start, upright, stand, lowering, end) of indices.

    Seated = above ``seated_frac``, standing = below ``stand_frac`` of the knee's own range (2nd-98th percentile).
    A repetition is a standing episode with a seated episode before and after it. Its ends are then moved to where
    the knee stops moving (speed below ``still_frac`` of the repetition's peak): start = seat-off, upright = standing
    reached, lowering = start of sitting down, end = seated again. stand = middle of the standing pause.

    ``rep_def``: "seated" (default, as above: seated -> standing -> seated) or "standing": a seated episode with a
    standing episode before and after it (standing -> seated -> standing, for a block that starts and ends standing);
    the five indices are then: start = leaving standing, seated reached, middle of the seated pause, seat-off, end =
    standing again.
    """
    if rep_def not in ("seated", "standing"):
        raise ValueError(f"rep_def must be 'seated' or 'standing', not {rep_def!r}")
    pattern = (2, 0, 2) if rep_def == "seated" else (0, 2, 0)
    lo, hi = np.percentile(alpha, [2, 98])
    zone = np.where(alpha >= lo + seated_frac * (hi - lo), 2, np.where(alpha <= lo + stand_frac * (hi - lo), 0, 1))
    idx = np.flatnonzero(zone != 1)                         # samples inside a zone, transitions left out
    cut = np.flatnonzero(np.diff(zone[idx])) + 1
    runs = [(zone[idx[a]], idx[a], idx[b - 1]) for a, b in zip(np.r_[0, cut], np.r_[cut, len(idx)]) if b > a]
    speed = np.abs(np.gradient(lowpass(alpha, fs, 4.0))) * fs
    reps = []
    for (z0, _, i0), (z1, i_on, i_off), (z2, i1, _) in zip(runs, runs[1:], runs[2:]):
        if (z0, z1, z2) != pattern:
            continue
        a, b, still = i_on, i_off, still_frac * speed[i0:i1 + 1].max()
        while i0 > 0 and speed[i0] > still:
            i0 -= 1
        while i_on < b and speed[i_on] > still:
            i_on += 1
        while i_off > i_on and speed[i_off] > still:
            i_off -= 1
        while i1 < len(alpha) - 1 and speed[i1] > still:
            i1 += 1
        if i1 - i0 >= min_duration_s * fs:
            reps.append((i0, i_on, (i_on + i_off) // 2, i_off, i1))
    return np.array(reps, int).reshape(-1, 5)


def find_reps(alpha, lo, hi, fs, exercise, rep=None):
    """Repetitions of one knee between the indices lo and hi: rows (start, reach, event, leave, end) of indices.

    sit_to_stand: ``find_sit_stand_reps``, event = standing point. Other exercises: flexion peaks
    (``find_peaks_deg`` + ``rep_cycles``), event = peak and reach = leave = event.
    """
    if exercise == "sit_to_stand":
        return lo + find_sit_stand_reps(alpha[lo:hi], fs, **(rep or STS))
    peaks = lo + find_peaks_deg(alpha[lo:hi], fs, **(rep or REP))
    return np.array([(a, p, p, p, b) for a, p, b in rep_cycles(alpha, peaks, lo, hi - 1)], int).reshape(-1, 5)


# =============================================================================
# Step 5: per-repetition metrics and left-vs-right symmetry
# =============================================================================

BILATERAL = ("squat", "sit_to_stand")     # one repetition window from the mean of both knees, used for both legs
SI_METRICS = ("knee_peak_deg", "knee_rom_deg", "hip_peak_deg", "hip_rom_deg", "knee_vel_peak_dps")


def symmetry_index(a, b):
    """SI = 100 (A - B) / mean(A, B) in % (Siebers et al. 2021, Eq. 1): 0 = symmetric, positive = A larger."""
    return 100 * (a - b) / (0.5 * (a + b))


def knee_speed(alpha, fs, fc_hz=6.0):
    """|d alpha / dt| (deg/s) of the zero-phase low-passed angle: the same for every source (IMU or reference)."""
    return np.abs(np.gradient(lowpass(np.asarray(alpha, float), fs, fc_hz))) * fs


def sparc(speed, fs, fc_hz=10.0, amp_th=0.05):
    """Spectral arc length of a speed profile (Balasubramanian 2015): 0 = smooth, more negative = less smooth."""
    n = 2 ** (int(np.ceil(np.log2(len(speed)))) + 4)
    f = np.arange(n) * fs / n
    mag = np.abs(np.fft.fft(speed, n))
    mag = mag[f <= fc_hz] / mag.max()
    last = np.flatnonzero(mag >= amp_th)[-1]
    f, mag = f[:last + 1] / f[last], mag[:last + 1]
    return -np.sum(np.hypot(np.diff(f), np.diff(mag)))


def exercise_metrics(tw, trials, knee, hip, back, fs, valid_w=None, rep_by_exercise=None, affected=None,
                     n_points=101):
    """One row per repetition and leg, a summary per exercise and the curve index per exercise and joint.

    Needs only angles on the time grid ``tw`` (deg), so it runs the same on IMU and on reference angles: ``knee``
    {leg: (N,)}, ``hip`` {leg: (N, >=2)} flexion and adduction, ``back`` (N, 2) lower-back tilt. ``valid_w``
    (default: all valid) marks usable frames; repetitions touching invalid frames are skipped.

    Repetitions: for ``BILATERAL`` exercises found once on the mean of both knees, and the same window is used for
    both legs (equal counts, paired repetitions); otherwise on each knee (``find_reps``). Angles are used
    unsmoothed, the knee speed comes from the low-passed angle (``knee_speed``).
    Summary: mean and SD per leg; SI (Eq. 1, ``symmetry_index``) of the leg means with A = ``affected`` leg (R if
    None), only for ``SI_METRICS``; for ``BILATERAL`` exercises also mean and SD of the SI of each repetition pair. Curve index (Siebers et al. 2021, Eq. 3) of the mean time-normalised knee and hip
    flexion curves: 100 mean_j |c_A - c_B| / (0.5 (range c_A + range c_B)), and mean_j |c_A - c_B| in degrees.
    """
    valid_w = np.ones(len(tw), bool) if valid_w is None else np.asarray(valid_w)
    rows, curves = [], {}
    norm = lambda x: np.interp(np.linspace(0, 1, n_points), np.linspace(0, 1, len(x)), x)
    speed = {leg: knee_speed(k, fs) for leg, k in knee.items()}
    for name, tr in trials.iterrows():
        lo, hi = np.searchsorted(tw, [tr.start_s, tr.end_s])
        rep = (rep_by_exercise or {}).get(tr.exercise)
        shared = (find_reps(np.mean([knee[leg] for leg in knee], axis=0), lo, hi, fs, tr.exercise, rep)
                  if tr.exercise in BILATERAL else None)
        for leg, k in knee.items():
            h = hip[leg]
            cycles = shared if shared is not None else find_reps(k, lo, hi, fs, tr.exercise, rep)
            for n, (i0, ia, ip, ib, i1) in enumerate(cycles, start=1):
                if i1 - i0 < 3 or not valid_w[i0:i1 + 1].all():
                    continue
                s = slice(i0, i1 + 1)
                rows.append(dict(
                    trial=name, exercise=tr.exercise, leg=leg, rep=n,
                    t_start_s=tw[i0], t_event_s=tw[ip], t_end_s=tw[i1],
                    knee_peak_deg=k[s].max(), knee_rom_deg=np.ptp(k[s]),
                    hip_peak_deg=h[s, 0].max(), hip_rom_deg=np.ptp(h[s, 0]), hip_add_peak_deg=h[s, 1].max(),
                    back_sag_peak_deg=back[s, 0].max(), back_front_peak_deg=back[s, 1][np.argmax(np.abs(back[s, 1]))],
                    knee_vel_peak_dps=speed[leg][s].max(),
                    rise_s=((ia - i0) if tr.exercise == "sit_to_stand" and (rep or {}).get("rep_def", "seated") == "seated"
                            else (i1 - ib)) / fs,
                    duration_s=(i1 - i0) / fs, sparc=sparc(speed[leg][s], fs)))
                curves.setdefault((tr.exercise, leg), []).append((norm(k[s]), norm(h[s, 0])))
    reps = pd.DataFrame(rows)
    if reps.empty:
        return reps, pd.DataFrame(), pd.DataFrame()
    A = affected or "R"
    B = next(leg for leg in knee if leg != A)
    if affected:
        reps.insert(3, "side", np.where(reps["leg"] == affected, "affected", "unaffected"))
    cols = list(reps.columns[reps.columns.get_loc("knee_peak_deg"):])
    summary, curve_index = [], []
    for ex, g in reps.groupby("exercise", sort=False):
        stats = g.groupby("leg")[cols].agg(["mean", "std"])
        if not {A, B} <= set(stats.index):
            continue
        pairs = g.set_index(["trial", "rep", "leg"])[list(SI_METRICS)].unstack("leg").dropna()   # (metric, leg)
        si_rep = {c: symmetry_index(pairs[c, A], pairs[c, B]) if ex in BILATERAL else pd.Series(dtype=float)
                  for c in SI_METRICS}
        summary.append({"exercise": ex, "metric": "reps", f"{A} mean": (g["leg"] == A).sum(),
                        f"{B} mean": (g["leg"] == B).sum()})
        for c in cols:
            a, b = stats.at[A, (c, "mean")], stats.at[B, (c, "mean")]
            summary.append({"exercise": ex, "metric": c, f"{A} mean": a, f"{A} sd": stats.at[A, (c, "std")],
                            f"{B} mean": b, f"{B} sd": stats.at[B, (c, "std")],
                            "SI %": symmetry_index(a, b) if c in SI_METRICS else np.nan,
                            "SI rep mean %": si_rep[c].mean() if c in SI_METRICS else np.nan,
                            "SI rep sd %": si_rep[c].std() if c in SI_METRICS else np.nan})
        cA, cB = (np.mean(curves[ex, leg], axis=0) for leg in (A, B))                 # (2, n_points): knee, hip
        for j, joint in enumerate(("knee", "hip")):
            mad = np.mean(np.abs(cA[j] - cB[j]))
            curve_index.append({"exercise": ex, "joint": joint, "mean abs diff (deg)": mad,
                                "curve index %": 100 * mad / (0.5 * (np.ptp(cA[j]) + np.ptp(cB[j])))})
    return (reps, pd.DataFrame(summary).set_index(["exercise", "metric"]),
            pd.DataFrame(curve_index).set_index(["exercise", "joint"]))


# =============================================================================
# Step 6: angle curves of one trial
# =============================================================================

def plot_rep_curves(tw, knee, hip, back, reps, start_s, end_s, fs, colors, title="", fc_hz=4.0):
    """Top: knee and hip flexion over the trial, events (peak / standing point) marked. Middle: hip adduction and
    lower-back tilt. Bottom: all repetitions aligned at the event (t = 0), mean +- 1 SD per leg.
    Smoothed for display only (zero-phase low-pass, ``fc_hz``); ``reps`` is the table of ``exercise_metrics``."""
    import matplotlib.pyplot as plt
    sm = lambda x: lowpass(x, fs, fc_hz)
    sig = {"knee flexion": {l: sm(knee[l]) for l in knee}, "hip flexion": {l: sm(hip[l][:, 0]) for l in hip},
           "hip adduction": {l: sm(hip[l][:, 1]) for l in hip},
           "lower back tilt": {"sagittal": sm(back[:, 0]), "frontal": sm(back[:, 1])}}
    style = {**{l: dict(color=c) for l, c in colors.items()},
             "sagittal": dict(color="0.15"), "frontal": dict(color="0.55", ls="--")}
    m = (tw >= start_s) & (tw <= end_s)
    fig = plt.figure(figsize=(15, 10), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.4, 1, 1.4])
    top, mid = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :])
    for leg in knee:
        top.plot(tw[m], sig["knee flexion"][leg][m], lw=1.6, label=f"{leg} knee", **style[leg])
        top.plot(tw[m], sig["hip flexion"][leg][m], lw=1.0, ls="--", label=f"{leg} hip", **style[leg])
        ev = reps.loc[reps["leg"] == leg, "t_event_s"].to_numpy()
        top.plot(ev, np.interp(ev, tw, sig["knee flexion"][leg]), "v", ms=8, **style[leg])
        mid.plot(tw[m], sig["hip adduction"][leg][m], lw=1.2, label=f"{leg} hip adduction", **style[leg])
    for k, y in sig["lower back tilt"].items():
        mid.plot(tw[m], y[m], lw=1.4, label=f"lower back {k}", **style[k])
    top.set_title(f"{title}: knee (solid) and hip (dashed) flexion, ▼ = event", loc="left")
    mid.set_title("hip adduction (+) and lower-back tilt (forward + / right +)", loc="left")
    top.set(ylabel="flexion (deg)")
    mid.set(ylabel="deg", xlabel="time (s)")
    for ax in (top, mid):
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=4, fontsize=8, frameon=False)
    first = reps["leg"] == reps["leg"].iloc[0]                 # the lower back is one segment: one set of reps
    for i, (name, d) in enumerate(sig.items()):
        ax, xlim = fig.add_subplot(gs[2, i]), [0, 0]
        for line, y in d.items():
            sel = reps[first] if name == "lower back tilt" else reps[reps["leg"] == line]
            idx = np.searchsorted(tw, sel[["t_start_s", "t_event_s", "t_end_s"]].to_numpy())
            x = np.arange(-(idx[:, 1] - idx[:, 0]).max(), (idx[:, 2] - idx[:, 1]).max() + 1) / fs
            Y = np.array([np.interp(x, (np.arange(a, b + 1) - e) / fs, y[a:b + 1], np.nan, np.nan) for a, e, b in idx])
            for yy in Y:
                ax.plot(x, yy, lw=0.6, alpha=0.35, **style[line])
            ok = np.isfinite(Y).sum(axis=0) >= max(1, len(Y) / 2)        # mean only where most reps have data
            mu, sd = np.nanmean(Y[:, ok], axis=0), np.nanstd(Y[:, ok], axis=0)
            xlim = [min(xlim[0], x[ok][0]), max(xlim[1], x[ok][-1])]
            ax.fill_between(x[ok], mu - sd, mu + sd, alpha=0.18, lw=0, color=style[line]["color"])
            ax.plot(x[ok], mu, lw=2.4, label=line, **style[line])
        ax.axvline(0, color="0.6", lw=0.8)
        ax.set_xlim(xlim[0] - 0.2, xlim[1] + 0.2)
        ax.set(title=name, xlabel="time from event (s)", ylabel="deg" if i == 0 else None)
        ax.legend(fontsize=8, frameon=False)
    for ax in fig.axes:
        ax.grid(alpha=0.3)
    plt.show()


# =============================================================================
# Step 7: quality checks (also run by the recorder before the exercise)
# =============================================================================

GATE = dict(min_jump_corr=0.7,            # synchronisation: jump correlation of every sensor
            min_excitation=0.8,           # rad/s: knee calibration movement
            max_rel_rms=0.5,              # knee hinge fit
            max_rel_rms_diff=0.15,        # ... difference between the two knees
            max_hyperext_chosen=0.05,     # knee sign: hyper-extension share with the chosen sign
            min_hyperext_other=0.1,       # ... and with the other sign
            max_static_deg=5.0,           # |angle| in the later standing poses (knee; hip flexion, adduction)
            max_tilt_deg=5.0,             # sensor tilt change between standing poses (warning only)
            min_dominance=0.85,           # hip axis: share of the rotation about the flexion axis
            max_axis_diff_deg=15.0,       # hip axis vs knee axis in the femur frame
            min_pairing_ratio=1.3)        # hip sign: tilt error of the wrong / the chosen pairing
# rules of thumb from the first sessions, not validated limits: adjust them after 5-10 subjects


def session_checks(limits, integrity, sync_table, knee_q, tilt, max_gap_s, hip_q=None, counts=None, stage="post",
                   legs=("R", "L")):
    """PASS / FAIL of every check and which results are usable. Returns (table, verdict in Markdown).

    stage="pre": the checks possible before the exercise (data, sync, knee calibration and sign; the knee angle in the
    standing poses only warns). stage="post": all checks, including the hip axis and the repetition counts.

    ``knee_q`` / ``hip_q`` {leg: dict}: excitation_rad_s, rel_rms, hyperext_chosen, hyperext_other, drift_deg /
    dominance_pelvis, dominance_femur, femur_vs_knee_deg, pairing_ratio, drift_deg. ``counts``: DataFrame indexed
    (part, exercise) with the columns of ``legs`` and ``expected``. A failed check blocks the results in its scope:
    "all", "knee", "hip", or "knee_lr" / "hip_lr" (only the left/right comparison); a warning never blocks.
    """
    post = stage == "post"
    parts = ("knee", "hip") if post else ("knee",)
    rows, failed = [], {f"{part} {leg}": [] for part in parts for leg in legs}
    failed_lr = {part: [] for part in parts}

    def gate(name, scope, criterion, values, ok, warn=False):
        per_leg = isinstance(ok, dict)
        values = values if per_leg else {leg: values for leg in legs}
        ok = ok if per_leg else {leg: ok for leg in legs}
        bad = [leg for leg in legs if not ok[leg]]
        if not warn and scope.endswith("_lr"):
            failed_lr[scope[:-3]] += [name] if bad else []
        elif not warn:
            for leg in bad:
                for part in (parts if scope == "all" else (scope,)):
                    failed[f"{part} {leg}"].append(name)
        status = "PASS" if not bad else ("WARN" if warn else "FAIL") + (f" ({', '.join(bad)})" if per_leg else "")
        rows.append({"check": name, "criterion": criterion, **values, "status": status})

    def per_leg(q, key, fmt, test, unit=""):
        return {l: format(q[l][key], fmt) + unit for l in legs}, {l: test(q[l][key]) for l in legs}

    gap_col = next(c for c in integrity.columns if c.startswith("gaps_>"))
    gate("data integrity", "all", f"100 % kept, no gap > {max_gap_s} s",
         f"{integrity['kept_pct'].min():.1f} %, {int(integrity[gap_col].sum())} gaps",
         integrity["kept_pct"].min() == 100 and integrity[gap_col].sum() == 0)
    corr = sync_table[[c for c in sync_table.columns if c.endswith("_corr")]].min().min()
    gate("synchronisation", "all", f"jump correlation ≥ {limits['min_jump_corr']}", f"{corr:.2f}",
         corr >= limits["min_jump_corr"])

    gate("knee excitation", "knee", f"≥ {limits['min_excitation']} rad/s",
         *per_leg(knee_q, "excitation_rad_s", ".2f", lambda v: v >= limits["min_excitation"]))
    gate("knee hinge fit rel_rms", "knee", f"≤ {limits['max_rel_rms']}",
         *per_leg(knee_q, "rel_rms", ".2f", lambda v: v <= limits["max_rel_rms"]))
    diff = abs(knee_q[legs[0]]["rel_rms"] - knee_q[legs[1]]["rel_rms"])
    gate("knee rel_rms R vs L", "knee_lr", f"difference ≤ {limits['max_rel_rms_diff']}", f"{diff:.2f}",
         diff <= limits["max_rel_rms_diff"])
    gate("knee sign margin", "knee",
         f"chosen ≤ {limits['max_hyperext_chosen']}, other ≥ {limits['min_hyperext_other']}",
         {l: f"{knee_q[l]['hyperext_chosen']:.3f} / {knee_q[l]['hyperext_other']:.3f}" for l in legs},
         {l: knee_q[l]["hyperext_chosen"] <= limits["max_hyperext_chosen"]
             and knee_q[l]["hyperext_other"] >= limits["min_hyperext_other"] for l in legs})
    gate("knee standing-pose drift", "knee", f"|angle| ≤ {limits['max_static_deg']}°",
         *per_leg(knee_q, "drift_deg", ".1f", lambda v: v <= limits["max_static_deg"], "°"), warn=not post)
    leg_tilt = {l: tilt.loc[[r for r in tilt.index if r.endswith(f"_{l}")]].max().max() for l in legs}
    gate("sensor tilt change", "all", f"≤ {limits['max_tilt_deg']}° (posture adds a few degrees)",
         {l: f"{v:.1f}°" for l, v in leg_tilt.items()}, {l: v <= limits["max_tilt_deg"] for l, v in leg_tilt.items()},
         warn=True)

    if not post:
        return _verdict(rows, failed, failed_lr, legs)
    gate("hip axis dominance", "hip", f"pelvis and femur ≥ {limits['min_dominance']}",
         {l: f"{hip_q[l]['dominance_pelvis']:.2f} / {hip_q[l]['dominance_femur']:.2f}" for l in legs},
         {l: min(hip_q[l]["dominance_pelvis"], hip_q[l]["dominance_femur"]) >= limits["min_dominance"] for l in legs})
    gate("hip axis vs knee axis", "knee", f"≤ {limits['max_axis_diff_deg']}°",
         *per_leg(hip_q, "femur_vs_knee_deg", ".1f", lambda v: v <= limits["max_axis_diff_deg"], "°"))
    gate("hip sign margin", "hip", f"tilt error wrong / chosen ≥ {limits['min_pairing_ratio']}",
         *per_leg(hip_q, "pairing_ratio", ".2f", lambda v: v >= limits["min_pairing_ratio"]))
    gate("hip standing-pose drift", "hip", f"flexion, adduction |angle| ≤ {limits['max_static_deg']}°",
         *per_leg(hip_q, "drift_deg", ".1f", lambda v: v <= limits["max_static_deg"], "°"))

    for part in ("knee", "hip"):
        c = counts.loc[part].dropna(subset=["expected"]) if part in counts.index else counts.iloc[:0]
        gate(f"{part} repetition count", part, "equal to the protocol",
             {l: ", ".join(f"{ex} {r[l]:.0f}/{r.expected:.0f}" for ex, r in c.iterrows()) for l in legs},
             {l: bool((c[l] == c["expected"]).all()) for l in legs})

    return _verdict(rows, failed, failed_lr, legs)


def _verdict(rows, failed, failed_lr, legs):
    verdict = [f"* **{part}**: " + ("✓ usable" if not f else f"✗ not usable ({', '.join(f)})")
               for part, f in failed.items()]
    for part in failed_lr:
        reasons = (["a leg fails"] if any(failed[f"{part} {leg}"] for leg in legs) else []) + failed_lr[part]
        verdict.append(f"* **{part} left vs right**: " + (f"✗ not usable ({', '.join(reasons)})" if reasons else "✓ usable"))
    return pd.DataFrame(rows).set_index("check"), "\n".join(verdict)


def pre_exercise_check(raw, events, fs, limits=GATE, max_gap_s=0.1, trim_s=1.0, shank_sync="jump", **knee_kw):
    """``session_checks(stage="pre")`` on a recording that has reached the standing pose after ``calib_left``:
    ``raw`` samples with a ``role`` column and ``events`` with start / end time stamps, as notebook 01 writes them.
    ``shank_sync``: see ``synchronise``."""
    raw, events = prepare_session(raw, events)
    clean, integrity = check_integrity(raw, fs, max_gap_s=max_gap_s)
    t, gyro, acc, valid, sync = synchronise(clean, events, fs, max_gap_s=max_gap_s, shank_sync=shank_sync)
    knee_q = knee_quality(t, gyro, acc, valid, events, fs, min_other=limits["min_hyperext_other"], trim_s=trim_s,
                          **knee_kw)[2]
    tilt = sensor_tilt_change(acc, t, events, trim_s=trim_s)
    return session_checks(limits, integrity, sync, knee_q, tilt, max_gap_s, stage="pre")


# =============================================================================
# Step 8: agreement with a reference system (validation, notebook 02b)
# =============================================================================

ANGLE_COLUMNS = ("knee_R_flex", "knee_L_flex", "hip_R_flex", "hip_L_flex", "hip_R_add", "hip_L_add",
                 "back_sag", "back_front")


def load_reference(path):
    """Reference angles (ZHAW video / infrared system) of one session. NOT IMPLEMENTED: the file format is not known.

    Must return a DataFrame with ``time_s`` (s, increasing) and the columns of ``ANGLE_COLUMNS`` in degrees:
    ``knee_R_flex``, ``knee_L_flex`` (knee flexion), ``hip_R_flex``, ``hip_L_flex`` (hip flexion), ``hip_R_add``,
    ``hip_L_add`` (hip adduction), ``back_sag`` (lower-back tilt, forward +), ``back_front`` (lower-back tilt,
    right +). Same convention as the IMU pipeline: 0 in the standing pose ``static_pose`` (subtract its mean),
    flexion and adduction positive for both legs. The time base may differ from the IMU's (``align`` finds the lag).
    """
    raise NotImplementedError(f"reference file format not defined yet: {path}")


def fake_reference(table, offset_deg=3.0, lag_s=0.05, noise_deg=0.3, seed=0):
    """DRY RUN only: a fake reference from an ``angle_table``: every angle + ``offset_deg`` + Gaussian noise
    (SD ``noise_deg``), time stamps ``lag_s`` later."""
    ref, cols = table.copy(), [c for c in ANGLE_COLUMNS if c in table]
    ref[cols] += offset_deg + np.random.default_rng(seed).normal(0, noise_deg, (len(ref), len(cols)))
    ref["time_s"] += lag_s
    return ref


def angle_table(tw, knee, hip, back):
    """Angles as ``load_reference`` returns them: ``time_s`` + ``ANGLE_COLUMNS`` (deg)."""
    return pd.DataFrame({"time_s": tw, **{f"knee_{l}_flex": knee[l] for l in LEGS},
                         **{f"hip_{l}_{a}": hip[l][:, i] for i, a in enumerate(("flex", "add")) for l in LEGS},
                         "back_sag": back[:, 0], "back_front": back[:, 1]})


def angle_arrays(table):
    """Inverse of ``angle_table``: (t, knee, hip, back) as ``exercise_metrics`` takes them."""
    x = lambda c: table[c].to_numpy(float)
    return (x("time_s"), {l: x(f"knee_{l}_flex") for l in LEGS},
            {l: np.c_[x(f"hip_{l}_flex"), x(f"hip_{l}_add")] for l in LEGS}, np.c_[x("back_sag"), x("back_front")])


def align(t_a, x_a, t_b, x_b, fs=100.0, max_lag_s=2.0, t_offset=0.0):
    """Two angle tables (columns of ``ANGLE_COLUMNS``) on one time grid at ``fs`` (overlap only).

    The lag of b behind a (s) is the peak of the cross-correlation (``xcorr_delay``) of the mean knee flexion
    velocity (6 Hz low-pass; the angle itself does not return to 0 at the ends, which biases the peak towards 0);
    b is shifted by it. ``t_offset`` (s): coarse lag of b behind a (e.g. from a sync event), removed from b's time
    stamps before the cross-correlation. Returns (t, x_a, x_b, lag_s), lag_s including ``t_offset``.
    """
    cols = [c for c in ANGLE_COLUMNS if c in x_a and c in x_b]
    on = lambda t, x, grid: pd.DataFrame({c: np.interp(grid, t, x[c]) for c in cols})
    overlap = lambda ta, tb: np.arange(max(ta[0], tb[0]), min(ta[-1], tb[-1]), 1 / fs)
    knee_vel = lambda t, x, grid: np.gradient(lowpass(
        on(t, x, grid)[[c for c in cols if c.startswith("knee_")]].mean(axis=1).to_numpy(), fs, 6.0))
    t_a, t_b = np.asarray(t_a, float), np.asarray(t_b, float) - t_offset
    grid = overlap(t_a, t_b)
    lag = xcorr_delay(knee_vel(t_a, x_a, grid), knee_vel(t_b, x_b, grid), fs, max_lag_s)[0]
    grid = overlap(t_a, t_b - lag)
    return grid, on(t_a, x_a, grid), on(t_b - lag, x_b, grid), lag + t_offset


def compare_scalars(df_imu, df_ref, tol_s=0.5):
    """Bland-Altman agreement per metric of two ``exercise_metrics`` repetition tables (reference on the IMU clock,
    see ``align``). Repetitions are paired per leg by the nearest start time within ``tol_s`` (one-to-one).
    Returns (table, unmatched): per metric n, bias = mean(IMU - reference), SD of the differences, 95 % limits of
    agreement bias +- 1.96 SD; unmatched = {"imu": n, "reference": n} repetitions without a partner."""
    a, b = df_imu.sort_values("t_start_s"), df_ref.sort_values("t_start_s").assign(t_ref_s=df_ref["t_start_s"])
    m = pd.merge_asof(a, b, on="t_start_s", by="leg", tolerance=tol_s, direction="nearest", suffixes=("_imu", "_ref"))
    m = m.dropna(subset=["t_ref_s"]).assign(dt=lambda d: (d["t_start_s"] - d["t_ref_s"]).abs())
    m = m.sort_values("dt").drop_duplicates(["leg", "t_ref_s"])
    out = {}
    for c in df_imu.columns[df_imu.columns.get_loc("knee_peak_deg"):]:
        d = m[f"{c}_imu"] - m[f"{c}_ref"]
        out[c] = dict(n=d.count(), bias=d.mean(), sd=d.std(), loa_low=d.mean() - 1.96 * d.std(),
                      loa_high=d.mean() + 1.96 * d.std())
    return pd.DataFrame(out).T, {"imu": len(a) - len(m), "reference": len(b) - len(m)}


def compare_curves(c_imu, c_ref):
    """Per joint (common column) of two aligned angle tables: RMSE (deg), RMSE after removing the mean offset
    (= SD of the difference), bias = mean(IMU - reference) and Pearson r."""
    out = {}
    for c in (c for c in c_imu.columns if c in c_ref and c != "time_s"):
        a, b = c_imu[c].to_numpy(float), c_ref[c].to_numpy(float)
        d = a - b
        out[c] = dict(rmse_deg=np.sqrt(np.mean(d ** 2)), rmse_no_offset_deg=d.std(), bias_deg=d.mean(),
                      r=np.corrcoef(a, b)[0, 1])
    return pd.DataFrame(out).T


def symmetry_agreement(si_imu, si_ref):
    """Per metric: SI of IMU and reference (e.g. ``summary["SI %"]``), their difference in percentage points and
    whether the sign (which leg is larger) agrees."""
    df = pd.concat({"SI imu %": si_imu, "SI ref %": si_ref}, axis=1).dropna()
    df["diff (pp)"] = df["SI imu %"] - df["SI ref %"]
    df["same sign"] = np.sign(df["SI imu %"]) == np.sign(df["SI ref %"])
    return df
