"""
vicon.py
========
Vicon reference of the measurement day (26 Nov): Nexus CSV exports (one per movement, "Model Outputs" section,
240 Hz, Plug-in Gait angles) -> matched to the blocks of a recording -> aligned by the 3 jumps before each block ->
resampled onto the analysis time grid of 02c. Files are only read.

    files = list_files(folder, meta)                   # every file of the recording's Vicon folder, its block
    trial = load_trial(path)                           # t (s from the first frame), angles, jump signals
    jumps = vicon_jumps(trial)                         # take-off / landing of every jump (force plate, pelvis height)
    al    = align_trial(trial, my_jumps)               # offset (s) Vicon -> analysis clock, residual per jump
    ang   = on_grid(trial, offset, tw)                 # Vicon angles on the analysis grid (15 Hz low-pass)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vicon_names as vn                                                       # noqa: E402

G = 9.81
# joint -> (Plug-in Gait group per leg or None, axis); my angle in the analysis: knee[leg], hip[leg][:, i], back[:, i]
JOINTS = {
    "knee_flex": ("{L}KneeAngles", "X"),            # flexion +
    "knee_varus": ("{L}KneeAngles", "Y"),           # varus + / valgus - (Plug-in Gait), no IMU counterpart
    "hip_flex": ("{L}HipAngles", "X"),              # flexion +
    "hip_add": ("{L}HipAngles", "Y"),               # adduction +
    "hip_rot": ("{L}HipAngles", "Z"),               # internal rotation +
    "pelvis_sag": ("RPelvisAngles", "X"),           # anterior tilt + (one segment: the right-side set)
    "pelvis_front": ("RPelvisAngles", "Y"),         # obliquity: right side up + (sign flipped, JOINT_SIGN)
}
# Sign of the Vicon column against my angle, by definition (not chosen by agreement):
#   pelvis_front: Plug-in Gait pelvic obliquity is positive when the respective side is raised ("A positive pelvic
#   obliquity value (up) relates to the situation in which the same side of the pelvis is higher", Vicon Nexus 2.16
#   help, "Plug-in Gait kinematic variables"; in the 26 Nov exports LPelvisAngles Y = -RPelvisAngles Y exactly, tilt X
#   identical on both sides). My lower-back frontal tilt is positive for a rightward tilt (right side down,
#   ks.lower_back_tilt), i.e. a negative right-side obliquity: the mapping is -RPelvisAngles Y.
#   pelvis_sag: Plug-in Gait tilt positive = PSIS higher than ASIS (anterior tilt) = my forward tilt: no flip.
JOINT_SIGN = {"pelvis_front": -1.0}
ANGLE_SETS = {"Plug-in Gait": re.compile(r"^[LR](Knee|Hip|Pelvis|Ankle)Angles$"),
              "lab model (Left*/Right*)": re.compile(r"^(Left|Right)(Knee|Hip|Pelvis|Ankle)Angles$")}
JUMP = dict(force_n_kg=1.0,        # left ground reaction force (N/kg, vertical) below this = flight
            acc_ms2=-0.7 * G,      # pelvis height: vertical acceleration below this = flight (free fall is -g)
            min_flight_s=0.15,     # a shorter flight is not a jump (as the IMU: steps reach 0.08 s)
            cluster_s=2.5,         # jumps closer than this form one set (as find_block_jumps)
            n=3)


# ----------------------------------------------------------------------------- reading

def read_nexus(path):
    """The "Model Outputs" section of a Nexus CSV export. Returns (rate in Hz, DataFrame indexed by frame with
    columns '<group> <axis>' (the subject prefix 'sub2:' removed), {column: unit}). Empty cells are NaN."""
    with open(path, encoding="utf-8-sig") as fh:
        lines = fh.read().split("\n")
    start = next(i for i, line in enumerate(lines) if line.strip() == "Model Outputs")
    rate = float(lines[start + 1].strip())
    groups, axes, units = (lines[start + k].rstrip("\r").split(",") for k in (2, 3, 4))
    cols, cur = [], None
    for i, a in enumerate(axes):
        if i < len(groups) and groups[i]:
            cur = groups[i].split(":")[-1]
        cols.append(a if i < 2 else f"{cur} {a}")
    rows = []
    for line in lines[start + 5:]:
        if not line.strip():
            break
        rows.append(line.rstrip("\r").split(","))
    width = len(cols)
    rows = [r + [""] * (width - len(r)) if len(r) < width else r[:width] for r in rows]
    df = pd.DataFrame(rows, columns=cols).replace("", np.nan).astype(float).set_index("Frame")
    return rate, df, dict(zip(cols, units))


def angle_sets(df):
    """Which angle sets a file holds: {set name: [groups]} (Plug-in Gait L*/R*, the lab's Left*/Right*)."""
    groups = sorted({c.rsplit(" ", 1)[0] for c in df.columns if " " in c})
    return {name: [g for g in groups if rx.match(g)] for name, rx in ANGLE_SETS.items()}


def list_files(folder, meta):
    """Every CSV of the subject's folder: matched phase (``vicon_names.vicon_block``; None = unmatched, reported,
    never guessed), attempt, counted (the highest attempt of a phase counts, as the recorder's last attempt),
    the file the recorder counted for that phase (``vicon_attempts``) and whether its movement part agrees, frames,
    duration, angle sets. ``folder``: the Vicon folder of THIS recording (given explicitly: the subject number repeats
    across days and the recorder's planned file names do too); empty table if it is None or missing."""
    if folder is None or not Path(folder).is_dir():
        return pd.DataFrame()
    folder = Path(folder)
    counted_by_recorder = {k: v.get("counts") for k, v in (meta.get("vicon_attempts") or {}).items()}
    rows = []
    for f in sorted(folder.glob("*.csv")):
        match = vn.vicon_block(f.name)
        rate, df, _ = read_nexus(f)
        sets = angle_sets(df)
        rec = counted_by_recorder.get(match.phase) if match else None
        rows.append(dict(file=f.name, phase=match.phase if match else None, attempt=match.attempt if match else None,
                         recorder_counted=rec,
                         same_movement_as_recorder=(vn.movement_key(rec)[0] == match.movement) if rec and match else None,
                         frames=len(df), rate_hz=rate, duration_s=len(df) / rate,
                         plug_in_gait=len(sets["Plug-in Gait"]) > 0,
                         lab_model_sets=len(sets["lab model (Left*/Right*)"]) > 0, path=str(f)))
    out = pd.DataFrame(rows)
    out["counted"] = False
    ok = out["phase"].notna()
    for phase, g in out[ok].groupby("phase"):
        out.loc[g["attempt"].fillna(0).idxmax(), "counted"] = True
    out["note"] = np.where(~ok, "unmatched: not a movement of the protocol (not used)",
                           np.where(out["counted"], "", "earlier attempt (not used)"))
    order = {p: i for i, p in enumerate(vn.PROTOCOL_ORDER)}
    return out.sort_values(["phase", "attempt"], key=lambda s: s.map(order) if s.name == "phase" else s,
                           na_position="last").reset_index(drop=True)


def load_trial(path):
    """One trial: rate, t (s from the first frame), the frame table, units."""
    rate, df, units = read_nexus(path)
    return dict(path=str(path), rate=rate, t=np.arange(len(df)) / rate, df=df, units=units)


# ----------------------------------------------------------------------------- jumps and alignment

def _runs(mask, t, min_s):
    """(start, end) times of the True runs of ``mask`` lasting at least ``min_s``."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return [(t[a], t[b - 1]) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if t[b - 1] - t[a] >= min_s]


def _last_set(flights, cfg=JUMP, before=None):
    """The flights of the first set of ``n`` jumps (consecutive flights within ``cluster_s``) that starts the
    trial's jumps: clusters of flights, the first cluster with exactly ``n`` (the 3 jumps before the block), else the
    first cluster."""
    clusters = []
    for f in flights:
        if clusters and f[0] - clusters[-1][-1][1] <= cfg["cluster_s"]:
            clusters[-1].append(f)
        else:
            clusters.append([f])
    return clusters


def vicon_jumps(trial, cfg=JUMP):
    """Flights in a trial from two sources: the left vertical ground reaction force (below ``force_n_kg``) and the
    pelvis height (vertical acceleration, 2nd derivative of PEL TZ after a 10 Hz low-pass, below ``acc_ms2``).
    Returns {source: list of clusters of (take-off, landing) in s from the first frame}."""
    import importlib
    ks = importlib.import_module("02_knee_symmetry_analysis")
    t, df, fs = trial["t"], trial["df"], trial["rate"]
    out = {}
    if "LGroundReactionForce Z" in df:
        f = df["LGroundReactionForce Z"].interpolate(limit_direction="both").to_numpy()
        out["force"] = _last_set(_runs(np.abs(f) < cfg["force_n_kg"], t, cfg["min_flight_s"]), cfg)
    if "PEL TZ" in df:
        z = ks.lowpass(df["PEL TZ"].interpolate(limit_direction="both").to_numpy() / 1000.0, fs, 10.0)
        acc = np.gradient(np.gradient(z)) * fs ** 2
        out["pelvis"] = _last_set(_runs(acc < cfg["acc_ms2"], t, cfg["min_flight_s"]), cfg)
    return out


def jump_set(clusters, n=JUMP["n"], which=0):
    """The ``which``-th cluster with exactly ``n`` flights (0 = the jumps before the block, 1 = e.g. the end jumps in
    the last block's trial); None if there is none."""
    sets = [c for c in clusters if len(c) == n]
    return sets[which] if len(sets) > which else None


def align_trial(trial, my_flights, which=0, cfg=JUMP):
    """Offset (s) that puts the trial on the analysis clock: t_analysis = t_vicon + offset, from the middle of each of
    the ``n`` flights (pelvis height; my flights = (take-off, landing) of the pelvis IMU free fall). The middle of a
    flight does not depend on the two systems' flight thresholds. Returns a dict: offset_s, residual per jump (ms,
    middle of flight), take-off and landing residuals (ms), flight durations of both, and the force-plate check
    (residual of the force-plate flights on the same offset, if that set exists); None if a set is missing."""
    j = vicon_jumps(trial, cfg)
    pel = jump_set(j.get("pelvis", []), cfg["n"], which)
    if pel is None or my_flights is None or len(my_flights) != cfg["n"]:
        return None
    mid_v = np.array([(a + b) / 2 for a, b in pel])
    mid_m = np.array([(a + b) / 2 for a, b in my_flights])
    offset = float(np.mean(mid_m - mid_v))
    res = 1000 * (mid_m - (mid_v + offset))
    out = dict(offset_s=offset, residual_ms=res, max_residual_ms=float(np.abs(res).max()),
               takeoff_res_ms=1000 * (np.array([a for a, _ in my_flights]) - (np.array([a for a, _ in pel]) + offset)),
               landing_res_ms=1000 * (np.array([b for _, b in my_flights]) - (np.array([b for _, b in pel]) + offset)),
               flight_vicon_s=np.array([b - a for a, b in pel]), flight_imu_s=np.array([b - a for a, b in my_flights]))
    force = jump_set(j.get("force", []), cfg["n"], which)
    if force is not None:
        mid_f = np.array([(a + b) / 2 for a, b in force])
        out["force_residual_ms"] = 1000 * (mid_m - (mid_f + offset))
    return out


def on_grid(trial, offset_s, tw, fc_hz=15.0, max_gap_s=0.1):
    """Every Plug-in Gait angle column of the trial on the analysis grid ``tw`` (s): gaps up to ``max_gap_s``
    interpolated, zero-phase low-pass at ``fc_hz``, shifted by ``offset_s`` and interpolated; NaN outside the trial
    and in longer gaps. Returns a DataFrame indexed like ``tw`` with the same column names."""
    import importlib
    ks = importlib.import_module("02_knee_symmetry_analysis")
    df, t, fs = trial["df"], trial["t"] + offset_s, trial["rate"]
    cols = [c for c in df.columns if c.split(" ")[0] in
            {g.format(L=L) for g, _ in JOINTS.values() for L in "LR"}]
    out = {}
    for c in cols:
        x = df[c].interpolate(limit=int(max_gap_s * fs), limit_area="inside")
        bad = x.isna().to_numpy()
        y = ks.lowpass(x.fillna(x.mean()).to_numpy(), fs, fc_hz)
        y[bad] = np.nan
        v = np.interp(tw, t, y, left=np.nan, right=np.nan)
        near_bad = np.interp(tw, t, bad.astype(float), left=1, right=1) > 0
        v[near_bad] = np.nan
        out[c] = v
    return pd.DataFrame(out, index=pd.Index(tw, name="t_s"))


def vicon_joint(grid, joint, leg=None):
    """One joint from ``on_grid`` (``JOINTS``): the Plug-in Gait column of leg ``leg`` (knee / hip) or the pelvis."""
    group, axis = JOINTS[joint]
    return JOINT_SIGN.get(joint, 1.0) * grid[f"{group.format(L=leg or 'R')} {axis}"].to_numpy()


def xcorr_check(tw, imu_knee, vicon_knee, window, fs, max_lag_s=0.5):
    """Lag (s) of the Vicon knee flexion behind the IMU one after the jump alignment, from the cross-correlation of the
    knee flexion velocities (as ``ks.align``) in ``window`` (start, end), and the correlation of the angles there."""
    import importlib
    ks = importlib.import_module("02_knee_symmetry_analysis")
    m = (tw >= window[0]) & (tw <= window[1]) & np.isfinite(vicon_knee) & np.isfinite(imu_knee)
    if m.sum() < 3 * fs:
        return np.nan, np.nan
    va = np.gradient(ks.lowpass(imu_knee[m], fs, 6.0))
    vb = np.gradient(ks.lowpass(vicon_knee[m], fs, 6.0))
    lag, _ = ks.xcorr_delay(va, vb, fs, max_lag_s)
    return lag, float(np.corrcoef(imu_knee[m], vicon_knee[m])[0, 1])


# ----------------------------------------------------------------------------- comparison with the 02c result

# IMU signal -> Vicon joint of the same quantity (leg-wise for knee / hip; one pelvis segment)
PAIRS = {"knee_flex": ("knee", None), "hip_flex": ("hip", 0), "hip_add": ("hip", 1), "hip_rot": ("hip", 2),
         "pelvis_sag": ("back", 0), "pelvis_front": ("back", 1)}
MARKED = {("subject01", "R", "knee"): "knee swing 0.81-0.89 (right knee compressed)"}
# hips: no whole-hip mark; implausible hip blocks are flagged per block (sts_report.hip_validity, res["hip_invalid"])


def _imu(ctx, joint, leg):
    kind, i = PAIRS[joint]
    if kind == "knee":
        return ctx["knee"][leg]
    return ctx["hip"][leg][:, i] if kind == "hip" else ctx["back"][:, i]


def subject_of(stem):
    m = re.search(r"(subject0*\d+)$", stem)
    return m[1] if m else stem


def mark(stem, leg, joint):
    """Reason why a (subject, leg, joint) is kept out of pooled numbers, or ''."""
    return MARKED.get((subject_of(stem), leg, "knee" if joint.startswith("knee") else
                       "hip" if joint.startswith("hip") else "pelvis"), "")


def my_flights(ctx, b):
    """(take-off, landing) of the 3 jumps before block ``b`` (``block_jumps`` of the context, else found again)."""
    import importlib
    pb = importlib.import_module("pilot_blocks")
    J = ctx.get("block_jumps")
    if J is None or not len(J):
        J = pb.find_block_jumps(ctx["t"], ctx["acc"]["pelvis"], ctx["events"], ctx["data_dir"], ctx["stem"], ctx["meta"])
    r = J.loc[b]
    if r["status"] != "ok":
        return None
    return [(r[f"takeoff_{k}_s"], r[f"landing_{k}_s"]) for k in range(1, JUMP["n"] + 1)]


def alignment(res, folder):
    """Per counted block file: jump offset, jump residuals, force-plate check, knee lag after the jump alignment
    (cross-correlation of the knee flexion velocities, mean of both knees, block window) and its r; the per-subject
    median lag. Returns (table indexed by block, median lag in s, {block: trial})."""
    ctx, blocks = res["ctx"], res["blocks"]
    files = list_files(folder, ctx["meta"])
    rows, trials = [], {}
    if not len(files):
        return pd.DataFrame(), np.nan, trials
    knee = 0.5 * (ctx["knee"]["R"] + ctx["knee"]["L"])
    for _, f in files[files["counted"] & (files["phase"] != "static_pose") & files["phase"].notna()].iterrows():
        if f.phase not in set(blocks["phase"]):
            continue
        b = blocks.index[blocks["phase"] == f.phase][0]
        trial = load_trial(f.path)
        al = align_trial(trial, my_flights(ctx, b))
        if al is None:
            rows.append(dict(block=b, file=f.file, note="no jump set in the trial or in the recording"))
            continue
        g = on_grid(trial, al["offset_s"], ctx["tw"])
        vk = np.nanmean([vicon_joint(g, "knee_flex", leg) for leg in "RL"], axis=0)
        win = (blocks.at[b, "phase_start_s"] if "phase_start_s" in blocks else blocks.at[b, "start_s"], blocks.at[b, "end_s"])
        lag, r = xcorr_check(ctx["tw"], knee, vk, win, ctx["fs"])
        trials[b] = trial
        rows.append(dict(block=b, label=blocks.at[b, "label"], file=f.file, offset_s=al["offset_s"],
                         jump_residual_ms=" / ".join(f"{x:.1f}" for x in al["residual_ms"]),
                         max_jump_residual_ms=al["max_residual_ms"],
                         force_plate_residual_ms=" / ".join(f"{x:.1f}" for x in al.get("force_residual_ms", [])),
                         knee_lag_ms=1000 * lag, knee_r=r, note=""))
    out = pd.DataFrame(rows).set_index("block")
    return out, np.nanmedian(out["knee_lag_ms"]) / 1000 if "knee_lag_ms" in out else np.nan, trials


def vicon_context(res, table, trials, lag_s, zero=True, static=None):
    """The 02c context with knee, hip and pelvis angles replaced by Vicon's on the same grid (offset = jump offset -
    ``lag_s``), and the IMU context it is compared with; with ``zero`` both are zeroed per block at the stillest window
    of the pose before the block (``pose_windows``), on [pose start, block end]; with ``zero="static"`` instead at the
    first static pose of the session: the IMU is 0 there by construction, Vicon minus its static trial (``static``:
    {column: mean of the static trial}). Samples without Vicon are invalid in
    the Vicon context. Returns (imu ctx, vicon ctx, {block: static offset per joint and leg: Vicon - IMU, deg})."""
    import importlib
    pb = importlib.import_module("pilot_blocks")
    ctx, blocks = res["ctx"], res["blocks"]
    tw, names = ctx["tw"], list(ctx["events"]["phase"])
    W = pb._pose_win(ctx, 2.0)
    v_knee = {leg: np.full(len(tw), np.nan) for leg in "RL"}
    v_hip = {leg: np.full((len(tw), 3), np.nan) for leg in "RL"}
    v_back = np.full((len(tw), 2), np.nan)
    i_knee = {leg: np.full(len(tw), np.nan) for leg in "RL"}
    i_hip = {leg: np.full((len(tw), 3), np.nan) for leg in "RL"}
    i_back = np.full((len(tw), 2), np.nan)
    offsets = {}
    for b in blocks.index:
        if b not in trials:
            continue
        g = on_grid(trials[b], table.at[b, "offset_s"] - lag_s, tw)
        pose = names[names.index(blocks.at[b, "phase"]) - 1]
        z = (tw >= W[pose][0]) & (tw <= W[pose][1])
        seg = (tw >= ctx["events"].set_index("phase").at[pose, "start_s"]) & (tw <= blocks.at[b, "end_s"])
        off = {}
        for joint, (kind, i) in PAIRS.items():
            for leg in ("RL" if kind != "back" else "R"):
                v = vicon_joint(g, joint, leg)
                x = _imu(ctx, joint, leg)
                if zero == "static":
                    group, axis = JOINTS[joint]
                    vz, xz = JOINT_SIGN.get(joint, 1.0) * static[f"{group.format(L=leg)} {axis}"], 0.0
                else:
                    vz, xz = (np.nanmean(v[z]), np.nanmean(x[z])) if zero else (0.0, 0.0)
                off[(joint, leg if kind != "back" else "-")] = np.nanmean(v[z]) - np.nanmean(x[z])
                vv = v[seg] - vz
                if kind == "knee":
                    v_knee[leg][seg] = vv
                    i_knee[leg][seg] = x[seg] - xz
                elif kind == "hip":
                    v_hip[leg][seg, i] = vv
                    i_hip[leg][seg, i] = x[seg] - xz
                else:
                    v_back[seg, i] = vv
                    i_back[seg, i] = x[seg] - xz
        offsets[b] = off
    valid_v = np.isfinite(v_knee["R"]) & np.isfinite(v_knee["L"])
    valid_i = np.isfinite(i_knee["R"]) & np.isfinite(i_knee["L"])
    # outside the compared segments (and in Vicon gaps) the nearest valid value, marked invalid: the core filters the
    # whole signal (knee speed), so a NaN or a step there would reach into the blocks
    fill = lambda x: pd.DataFrame(x).ffill().bfill().fillna(0.0).to_numpy().reshape(np.shape(x))
    imu = {**ctx, "knee": {k: fill(v) for k, v in i_knee.items()}, "hip": {k: fill(v) for k, v in i_hip.items()},
           "back": fill(i_back), "w": {**ctx["w"], "valid_w": ctx["w"]["valid_w"] & valid_i}}
    vic = {**ctx, "knee": {k: fill(v) for k, v in v_knee.items()}, "hip": {k: fill(v) for k, v in v_hip.items()},
           "back": fill(v_back), "w": {**ctx["w"], "valid_w": ctx["w"]["valid_w"] & valid_v}}
    return imu, vic, offsets


def curve_agreement(res, imu, vic, trials, raw=None):
    """Per block, joint and leg over the block window (pose start to block end): RMSE, bias and r of the zeroed
    curves (and the raw RMSE / bias if ``raw`` = (imu ctx, vicon ctx) not zeroed), with the mark of the cell."""
    blocks, tw, rows = res["blocks"], res["ctx"]["tw"], []
    for b in blocks.index:
        if b not in trials:
            continue
        m = (tw >= blocks.at[b, "start_s"]) & (tw <= blocks.at[b, "end_s"])
        for joint, (kind, _) in PAIRS.items():
            for leg in ("RL" if kind != "back" else "R"):
                x, v = _imu(imu, joint, leg)[m], _imu(vic, joint, leg)[m]
                ok = np.isfinite(x) & np.isfinite(v) & imu["w"]["valid_w"][m] & vic["w"]["valid_w"][m]
                d = x[ok] - v[ok]
                row = dict(block=b, label=blocks.at[b, "label"], joint=joint, leg=leg if kind != "back" else "-",
                           n=int(ok.sum()), rmse_deg=np.sqrt(np.mean(d ** 2)), bias_deg=d.mean(),
                           rmse_no_offset_deg=d.std(), r=np.corrcoef(x[ok], v[ok])[0, 1],
                           marked=mark(res["stem"], leg, joint) if kind != "back" else "")
                if raw is not None:
                    xr, vr = _imu(raw[0], joint, leg)[m], _imu(raw[1], joint, leg)[m]
                    okr = np.isfinite(xr) & np.isfinite(vr) & raw[0]["w"]["valid_w"][m] & raw[1]["w"]["valid_w"][m]
                    row.update(raw_rmse_deg=np.sqrt(np.mean((xr[okr] - vr[okr]) ** 2)), raw_bias_deg=(xr[okr] - vr[okr]).mean())
                rows.append(row)
    return pd.DataFrame(rows)


def vicon_result(res, imu, vic):
    """02c results (``res``-like) for the zeroed IMU context and the Vicon context: repetitions found by the same
    detector in each (Vicon block windows clipped to the part with Vicon data), block table and curves, so that the
    02c comparison / symmetry functions run on both unchanged."""
    import importlib
    pb, sr = importlib.import_module("pilot_blocks"), importlib.import_module("sts_report")
    blocks, tw = res["blocks"], res["ctx"]["tw"]
    out = {}
    for name, c in (("imu", imu), ("vicon", vic)):
        bl = blocks.copy()
        if name == "vicon":
            ok = c["w"]["valid_w"]
            for b in bl.index:
                m = ok & (tw >= bl.at[b, "start_s"]) & (tw <= bl.at[b, "end_s"])
                if m.any():
                    bl.at[b, "start_s"], bl.at[b, "end_s"] = tw[m][0], tw[m][-1]
        rows, table = pb.block_metrics(c, bl, res["affected"], sts=res.get("sts"))
        r = sr.add_midrise({**res, "ctx": c, "blocks": bl, "rep_rows": rows, "table": table,
                            "curves": sr.rep_curves(c, rows, bl.index)})
        out[name] = r
    return out["imu"], out["vicon"]


BA_METRICS = ("knee_peak_deg", "knee_rom_deg", "hip_peak_deg", "hip_rom_deg", "hip_add_peak_deg", "knee_vel_peak_dps",
              "back_sag_peak_deg", "back_front_peak_deg")


def bland_altman(res, r_imu, r_vic):
    """Per leg and metric: Bland-Altman of the per-rep values (IMU - Vicon; repetitions paired by start time,
    ``ks.compare_scalars``), with Pearson r of the pairs and the mark of the cell."""
    import importlib
    ks = importlib.import_module("02_knee_symmetry_analysis")
    rows = []
    for leg in "RL":
        a = r_imu["rep_rows"][r_imu["rep_rows"]["leg"] == leg]
        b = r_vic["rep_rows"][r_vic["rep_rows"]["leg"] == leg]
        if not len(a) or not len(b):
            continue
        t, unmatched = ks.compare_scalars(a, b)
        m = pd.merge_asof(a.sort_values("t_start_s"), b.sort_values("t_start_s").assign(t_ref=b["t_start_s"]),
                          on="t_start_s", by="leg", tolerance=0.5, direction="nearest", suffixes=("_imu", "_ref"))
        m = m.dropna(subset=["t_ref"])
        for metric in BA_METRICS:
            if metric not in t.index or (metric.startswith("back_") and leg == "L"):
                continue
            joint = metric.split("_")[0]
            r = np.corrcoef(m[f"{metric}_imu"], m[f"{metric}_ref"])[0, 1] if len(m) > 2 else np.nan
            rows.append(dict(leg=leg if joint != "back" else "-", metric=metric, **t.loc[metric].to_dict(), r=r,
                             unmatched_imu=unmatched["imu"], unmatched_vicon=unmatched["reference"],
                             marked=mark(res["stem"], leg, "pelvis" if joint == "back" else joint)
                             if joint != "back" else ""))
    return pd.DataFrame(rows)


def symmetry_side_by_side(r_imu, r_vic, keys=("knee_peak_deg", "knee_rom_deg", "hip_peak_deg", "hip_rom_deg")):
    """Per block: SI % of the leg means from IMU and from Vicon (same repetition definition and zero) and their
    difference in percentage points. Hip SI of a block with a hip flagged as not valid (``hip_invalid``,
    HIP_ROM_MIN_FRAC / HIP_KNEE_MIN_R) is left out (NaN in both, column ``excluded``), as 02c's hip SI; with
    NOT_VALIDATED, column ``validated`` marks the quantities in it (e.g. "SI hip")."""
    import importlib
    sr = importlib.import_module("sts_report")
    bad = {b for b, _ in (r_imu.get("hip_invalid") or ())}
    nv = tuple(r_imu.get("settings", {}).get("NOT_VALIDATED") or ())
    rows = []
    for b in r_imu["table"].index:
        for k in keys:
            a, v = r_imu["table"].at[b, f"{k} SI %"], r_vic["table"].at[b, f"{k} SI %"] if b in r_vic["table"].index else np.nan
            excluded = "hip not valid in this block" if k.startswith("hip") and b in bad else ""
            if excluded:
                a = v = np.nan
            rows.append(dict(block=b, label=r_imu["blocks"].at[b, "label"], metric=k, SI_imu=a, SI_vicon=v,
                             difference_pp=a - v, excluded=excluded,
                             **({"validated": sr.NOT_VALIDATED_REASON if sr.not_validated(r_imu, f"SI {k}") else ""}
                                if nv else {})))
    return pd.DataFrame(rows)


def fault_side_by_side(r_imu, r_vic, fault_sites):
    """The 02c fault-vs-normal comparison (``sts_report.comparison_table``) on IMU and on Vicon, at the expected sites:
    difference, noise floor, p, beyond noise of each, same direction, both beyond noise."""
    import importlib
    sr = importlib.import_module("sts_report")
    a, v = sr.comparison_table(r_imu, fault_sites), sr.comparison_table(r_vic, fault_sites)
    a = a[a["site"] == "yes"]
    v = v.reindex(a.index)
    out = pd.DataFrame({"value": a["value"], "diff_imu": a["difference"], "noise_imu": a["noise_floor"],
                        "p_imu": a["p_value"], "beyond_imu": a["beyond_noise"], "diff_vicon": v["difference"],
                        "noise_vicon": v["noise_floor"], "p_vicon": v["p_value"], "beyond_vicon": v["beyond_noise"]})
    out["same_direction"] = np.sign(out["diff_imu"]) == np.sign(out["diff_vicon"])
    out["both_beyond_noise"] = (out["beyond_imu"] == "yes") & (out["beyond_vicon"] == "yes")
    if "verdict" in a:                                   # NOT_VALIDATED quantities: shown, kept out of the verdict
        out["verdict"] = np.where(a["verdict"] == a["beyond_noise"], "", a["verdict"])
        out.loc[out["verdict"] != "", "both_beyond_noise"] = False
    return out


def si_change(r_imu, r_vic, fault_sites):
    """Symmetry change per fault block: (fault SI - SI of the pooled normal reps) from IMU and from Vicon (the SI rows of
    ``sts_report.comparison_table``), same direction, and their difference in percentage points. Rows that depend on a
    hip flagged in the fault block or in a normal block (``sts_report.hip_not_valid_rows``) are left out (NaN, column
    ``excluded``), as 02c's hip SI; NOT_VALIDATED rows are marked (column ``validated``)."""
    import importlib
    sr = importlib.import_module("sts_report")
    a, v = sr.comparison_table(r_imu, fault_sites), sr.comparison_table(r_vic, fault_sites)
    a = a[a.index.get_level_values("quantity").str.startswith("SI ")]
    v = v.reindex(a.index)
    out = pd.DataFrame({"normal_SI_imu": a["normal_mean"], "fault_SI_imu": a["fault_mean"], "change_imu": a["difference"],
                        "beyond_imu": a["beyond_noise"], "normal_SI_vicon": v["normal_mean"],
                        "fault_SI_vicon": v["fault_mean"], "change_vicon": v["difference"],
                        "beyond_vicon": v["beyond_noise"]})
    out["excluded"] = np.where(sr.hip_not_valid_rows(r_imu, a.reset_index()).to_numpy(), sr.HIP_NOT_VALID_REASON, "")
    if "verdict" in a:                                   # NOT_VALIDATED (e.g. hip SI): shown, marked
        out["validated"] = np.where(a["verdict"].astype(str).str.startswith(sr.NOT_VALIDATED_REASON),
                                    sr.NOT_VALIDATED_REASON, "")
    out.loc[out["excluded"] != "", ["change_imu", "change_vicon", "normal_SI_imu", "fault_SI_imu", "normal_SI_vicon",
                                    "fault_SI_vicon"]] = np.nan
    out["same_direction"] = (np.sign(out["change_imu"]) == np.sign(out["change_vicon"])).where(out["excluded"] == "")
    out["difference_pp"] = out["change_imu"] - out["change_vicon"]
    return out


def pelvis_frontal_sign(res, imu, vic):
    """Pelvis frontal tilt per block: r and RMSE of my lower-back frontal tilt against Vicon's obliquity as mapped
    (-RPelvisAngles Y, ``JOINT_SIGN``, by definition) and, for reference, as exported (+RPelvisAngles Y); both zeroed
    as ``vicon_context``."""
    blocks, tw, rows = res["blocks"], res["ctx"]["tw"], []
    for b in blocks.index:
        m = (tw >= blocks.at[b, "start_s"]) & (tw <= blocks.at[b, "end_s"]) & imu["w"]["valid_w"] & vic["w"]["valid_w"]
        if m.sum() < 10:
            continue
        x, v = imu["back"][m, 1], vic["back"][m, 1]          # v: as mapped
        rows.append(dict(block=b, label=blocks.at[b, "label"], r_mapped=np.corrcoef(x, v)[0, 1],
                         r_as_exported=np.corrcoef(x, -v)[0, 1], rmse_mapped=np.sqrt(np.mean((x - v) ** 2)),
                         rmse_as_exported=np.sqrt(np.mean((x + v) ** 2)), imu_range_deg=np.ptp(x),
                         vicon_range_deg=np.ptp(v)))
    return pd.DataFrame(rows).set_index("block")


def static_means(folder, meta):
    """{column: mean} of the counted static trial of the folder (the Vicon zero of the session)."""
    f = list_files(folder, meta)
    f = f[(f["phase"] == "static_pose") & f["counted"]]
    if not len(f):
        return None
    return load_trial(f["path"].iloc[0])["df"].mean().to_dict()


def knee_zero_check(res, align, trials, lag, folder):
    """Per-rep Bland-Altman of the knee (IMU - Vicon) with two zeros: at the pose before each block (as the comparison)
    and at the first static pose of the session (before any jumps; IMU 0 there by construction, Vicon minus its static
    trial). Returns one table with both."""
    st = static_means(folder, res["ctx"]["meta"])
    out = []
    for name, kw in (("pose before each block", dict(zero=True)), ("first static pose", dict(zero="static", static=st))):
        if kw.get("zero") == "static" and st is None:
            continue
        imu, vic, _ = vicon_context(res, align, trials, lag, **kw)
        ri, rv = vicon_result(res, imu, vic)
        ba = bland_altman(res, ri, rv)
        out.append(ba[ba["metric"].str.startswith("knee_")].assign(zero=name))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def valgus_reps(res, r_imu, vic_knee_y):
    """The valgus proxy per repetition (IMU windows): the Vicon knee varus/valgus extreme (minimum of knee Y = most
    valgus, Plug-in Gait varus +, zeroed like the other angles) and my hip adduction peak, per leg, with block, label,
    the hip plausibility flag of the block and NOT_VALIDATED (hip adduction)."""
    blocks, tw, rows = res["blocks"], res["ctx"]["tw"], []
    invalid = res.get("hip_invalid") or set()
    nv = tuple(res.get("settings", {}).get("NOT_VALIDATED") or ())
    rr = r_imu["rep_rows"]
    for leg in "RL":
        a = rr[rr["leg"] == leg]
        idx = np.searchsorted(tw, a[["t_start_s", "t_end_s"]].to_numpy(float))
        y = vic_knee_y[leg]
        valgus = [np.nanmin(y[i0:i1 + 1]) if np.isfinite(y[i0:i1 + 1]).any() else np.nan for i0, i1 in idx]
        for (_, r), v in zip(a.iterrows(), valgus):
            rows.append(dict(subject=subject_of(res["stem"]), block=int(r["block"]),
                             label=blocks["label"].get(int(r["block"]), ""), leg=leg, t_start_s=r["t_start_s"],
                             vicon_valgus_deg=v, imu_hip_add_peak_deg=r["hip_add_peak_deg"],
                             hip_valid=(int(r["block"]), leg) not in invalid,
                             not_validated="hip_add".startswith(nv) if nv else False))
    return pd.DataFrame(rows)


def valgus_check(res, r_imu, r_vic, vic_knee_y):
    """The valgus proxy per leg from ``valgus_reps``: correlation of the Vicon knee valgus extreme with my hip adduction
    peak over all blocks, and each one's fault-vs-normal difference in the valgus block of that leg."""
    reps = valgus_reps(res, r_imu, vic_knee_y)
    rows = []
    for leg in "RL":
        g = reps[reps["leg"] == leg]
        valgus, add = g["vicon_valgus_deg"].to_numpy(float), g["imu_hip_add_peak_deg"].to_numpy(float)
        ok = np.isfinite(valgus) & np.isfinite(add)
        lab = g["label"].to_numpy()
        normal, fault = lab == "normal", lab == f"valgus_{leg}"
        rows.append(dict(leg=leg, n_reps=int(ok.sum()), r_valgus_vs_hip_add=np.corrcoef(valgus[ok], add[ok])[0, 1],
                         vicon_valgus_normal_deg=np.nanmean(valgus[normal]), vicon_valgus_fault_deg=np.nanmean(valgus[fault]),
                         vicon_valgus_change_deg=np.nanmean(valgus[fault]) - np.nanmean(valgus[normal]),
                         imu_hip_add_normal_deg=np.nanmean(add[normal]), imu_hip_add_fault_deg=np.nanmean(add[fault]),
                         imu_hip_add_change_deg=np.nanmean(add[fault]) - np.nanmean(add[normal]),
                         marked=mark(res["stem"], leg, "hip")))
    return pd.DataFrame(rows)


def plot_block(res, b, imu, vic, raw, out_dir, show=False):
    """One figure per block: knee flexion, hip flexion / adduction / rotation per leg and the pelvis tilts, IMU (solid)
    against Vicon (dashed), zeroed at the pose before the block (top) and raw (bottom)."""
    import importlib
    import matplotlib.pyplot as plt
    pb = importlib.import_module("pilot_blocks")
    blocks, tw = res["blocks"], res["ctx"]["tw"]
    m = (tw >= blocks.at[b, "start_s"]) & (tw <= blocks.at[b, "end_s"])
    joints = [("knee_flex", "knee flexion"), ("hip_flex", "hip flexion"), ("hip_add", "hip adduction"),
              ("hip_rot", "hip int. rotation"), ("pelvis_sag", "pelvis sagittal"), ("pelvis_front", "pelvis frontal")]
    fig, ax = plt.subplots(2, len(joints), figsize=(4 * len(joints), 6.5), constrained_layout=True, sharex=True)
    for row, (ci, cv, what) in enumerate(((imu, vic, "offset removed"), (raw[0], raw[1], "raw"))):
        for k, (joint, title) in enumerate(joints):
            a = ax[row, k]
            for leg, col in (("R", "#2a78d6"), ("L", "#eb6834")):
                if PAIRS[joint][0] == "back" and leg == "L":
                    continue
                c = col if PAIRS[joint][0] != "back" else "0.2"
                a.plot(tw[m], _imu(ci, joint, leg)[m], color=c, lw=1.1, label=f"IMU {leg}" if PAIRS[joint][0] != "back" else "IMU")
                a.plot(tw[m], _imu(cv, joint, leg)[m], color=c, lw=1.1, ls="--",
                       label=f"Vicon {leg}" if PAIRS[joint][0] != "back" else "Vicon")
            a.set_title(f"{title} ({what})", fontsize=9)
            a.grid(alpha=0.3)
            if row == 1:
                a.set_xlabel("time (s)")
        ax[0, 0].legend(fontsize=7)
    fig.suptitle(pb.titled(res["ctx"], f"{res['stem']} block {b} {blocks.at[b, 'label']}: IMU (solid) vs Vicon (dashed)"))
    pb._done(fig, Path(out_dir) / f"block{b}_{blocks.at[b, 'label']}_imu_vs_vicon.png", show)


def knee_varus(res, table, trials, lag_s):
    """Vicon knee varus/valgus (Plug-in Gait knee Y, varus +) per leg on the analysis grid, zeroed at the pose before
    each block like ``vicon_context``."""
    import importlib
    pb = importlib.import_module("pilot_blocks")
    ctx, blocks = res["ctx"], res["blocks"]
    tw, names = ctx["tw"], list(ctx["events"]["phase"])
    W = pb._pose_win(ctx, 2.0)
    out = {leg: np.full(len(tw), np.nan) for leg in "RL"}
    for b in blocks.index:
        if b not in trials:
            continue
        g = on_grid(trials[b], table.at[b, "offset_s"] - lag_s, tw)
        pose = names[names.index(blocks.at[b, "phase"]) - 1]
        z = (tw >= W[pose][0]) & (tw <= W[pose][1])
        seg = (tw >= ctx["events"].set_index("phase").at[pose, "start_s"]) & (tw <= blocks.at[b, "end_s"])
        for leg in "RL":
            y = vicon_joint(g, "knee_varus", leg)
            out[leg][seg] = y[seg] - np.nanmean(y[z])
    return out


def compare(res, folder, fault_sites, hip_variants=None):
    """Everything of the Vicon section for one 02c result. ``hip_variants``: {name: hip angles {leg: (N, 3)}} compared
    next to the hips of ``res`` (e.g. the other HIP_PAIRING). Alignment (b): jump offset - the subject's median knee
    lag; (a) (jumps only) is computed for the lag effect on the curve agreement. Returns a dict of tables (empty if
    the recording has no Vicon folder); everything is saved in ``res["out"] / "vicon"``."""
    out_dir = Path(res["out"]) / "vicon"
    files = list_files(folder, res["ctx"]["meta"])
    if not len(files):
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    files.drop(columns=["path"]).to_csv(out_dir / "files.csv", index=False)
    align, lag, trials = alignment(res, folder)
    align["median_knee_lag_ms"] = 1000 * lag
    align["applied_offset_s"] = align["offset_s"] - lag
    imu, vic, offsets = vicon_context(res, align, trials, lag)
    raw = vicon_context(res, align, trials, lag, zero=False)[:2]
    curves = curve_agreement(res, imu, vic, trials, raw).assign(hips="as analysed")
    imu_a, vic_a, _ = vicon_context(res, align, trials, 0.0)
    curves_a = curve_agreement(res, imu_a, vic_a, trials)
    keys = ["block", "joint", "leg"]
    lag_effect = curves[keys + ["rmse_no_offset_deg", "r", "marked"]].merge(
        curves_a[keys + ["rmse_no_offset_deg", "r"]], on=keys, suffixes=(" (b)", " (a)"))
    r_imu, r_vic = vicon_result(res, imu, vic)
    tables = dict(files=files, alignment=align, curves=curves, lag_effect=lag_effect,
                  si_change=si_change(r_imu, r_vic, fault_sites), pelvis_frontal_sign=pelvis_frontal_sign(res, imu, vic),
                  knee_zero=knee_zero_check(res, align, trials, lag, folder),
                  rep_pairs=rep_pairs(res, r_imu, r_vic), curves_zeroed=curves_zeroed(res, imu, vic),
                  valgus_reps=valgus_reps(res, r_imu, knee_varus(res, align, trials, lag)),
                  bland_altman=bland_altman(res, r_imu, r_vic).assign(hips="as analysed"),
                  symmetry=symmetry_side_by_side(r_imu, r_vic), fault=fault_side_by_side(r_imu, r_vic, fault_sites),
                  valgus=valgus_check(res, r_imu, r_vic, knee_varus(res, align, trials, lag)).assign(hips="as analysed"),
                  offsets=pd.DataFrame([dict(block=b, joint=j, leg=l, vicon_minus_imu_deg=v)
                                        for b, o in offsets.items() for (j, l), v in o.items()]),
                  results=(r_imu, r_vic), contexts=(imu, vic, raw), variant_results={"as analysed": (r_imu, r_vic)},
                  median_knee_lag_ms=1000 * lag)
    for name, hip in (hip_variants or {}).items():
        res_h = {**res, "ctx": {**res["ctx"], "hip": hip}}
        imu_h, vic_h, _ = vicon_context(res_h, align, trials, lag)
        raw_h = vicon_context(res_h, align, trials, lag, zero=False)[:2]
        c = curve_agreement(res_h, imu_h, vic_h, trials, raw_h)
        tables["curves"] = pd.concat([tables["curves"], c[c["joint"].str.startswith("hip")].assign(hips=name)])
        ri, rv = vicon_result(res_h, imu_h, vic_h)
        tables["variant_results"][name] = (ri, rv)
        ba = bland_altman(res_h, ri, rv)
        tables["bland_altman"] = pd.concat([tables["bland_altman"],
                                            ba[ba["metric"].str.startswith("hip")].assign(hips=name)])
        tables["valgus"] = pd.concat([tables["valgus"],
                                      valgus_check(res_h, ri, rv, knee_varus(res, align, trials, lag)).assign(hips=name)])
    invalid = res.get("hip_invalid") or set()
    if invalid:                                          # HIP_ROM_MIN_FRAC flags, for the hips as analysed
        c = tables["curves"]
        tables["curves"]["hip_valid"] = [
            "not valid (hip plausibility)" if j.startswith("hip") and h == "as analysed" and (b, l) in invalid else ""
            for j, h, b, l in zip(c["joint"], c["hips"], c["block"], c["leg"])]
    nv = tuple(res.get("settings", {}).get("NOT_VALIDATED") or ())
    if nv:
        reason = "not validated (IMU-Vicon agreement poor)"
        tables["curves"]["validated"] = np.where(tables["curves"]["joint"].str.startswith(nv), reason, "")
        tables["bland_altman"]["validated"] = np.where(tables["bland_altman"]["metric"].str.startswith(nv), reason, "")
        tables["valgus"]["validated"] = reason          # the proxy is hip adduction
    for k in ("files", "alignment", "curves", "lag_effect", "bland_altman", "symmetry", "fault", "valgus", "offsets",
              "si_change", "pelvis_frontal_sign", "knee_zero"):
        tables[k].to_csv(out_dir / f"{k}.csv")
    for k in ("rep_pairs", "curves_zeroed", "valgus_reps"):          # per rep / per sample, read by 03_Results
        tables[k].to_csv(out_dir / f"{k}.csv", index=False)
    return tables


def pooled_bland_altman(items, variant="as analysed"):
    """Bland-Altman over several recordings ``items`` = [(res, tables of ``compare``)]: the per-rep pairs (IMU - Vicon,
    matched by start time as ``ks.compare_scalars``) of all recordings together, per leg and metric, without the marked
    cells (``MARKED``; they are listed in ``left_out``). Hip metrics from the hip variant ``variant``."""
    pairs = []
    for res, t in items:
        ri, rv = t["variant_results"].get(variant, t["variant_results"]["as analysed"])
        r0, v0 = t["variant_results"]["as analysed"]
        for leg in "RL":
            for name, (a_rows, b_rows) in (("hip", (ri, rv)), ("other", (r0, v0))):
                a = a_rows["rep_rows"][a_rows["rep_rows"]["leg"] == leg].sort_values("t_start_s")
                b = b_rows["rep_rows"][b_rows["rep_rows"]["leg"] == leg].sort_values("t_start_s")
                m = pd.merge_asof(a, b.assign(t_ref=b["t_start_s"]), on="t_start_s", by="leg", tolerance=0.5,
                                  direction="nearest", suffixes=("_imu", "_ref")).dropna(subset=["t_ref"])
                for metric in BA_METRICS:
                    joint = metric.split("_")[0]
                    if (joint == "hip") != (name == "hip") or (joint == "back" and leg == "L"):
                        continue
                    reason = mark(res["stem"], leg, joint) if joint != "back" else ""
                    invalid = res.get("hip_invalid") or set()
                    for b, x, y in zip(m["block_imu"], m[f"{metric}_imu"], m[f"{metric}_ref"]):
                        why = reason or ("hip not valid in this block (hip plausibility)"
                                         if joint == "hip" and (b, leg) in invalid else "")
                        pairs.append(dict(subject=subject_of(res["stem"]), leg=leg if joint != "back" else "-",
                                          metric=metric, d=x - y, marked=why))
    P = pd.DataFrame(pairs)
    if not len(P):
        return pd.DataFrame(), pd.DataFrame()
    used = P[P["marked"] == ""]
    g = used.groupby(["leg", "metric"])["d"]
    out = pd.DataFrame({"n": g.count(), "subjects": used.groupby(["leg", "metric"])["subject"].nunique(),
                        "bias": g.mean(), "sd": g.std()})
    out["loa_low"], out["loa_high"] = out["bias"] - 1.96 * out["sd"], out["bias"] + 1.96 * out["sd"]
    left_out = P[P["marked"] != ""].groupby(["subject", "leg", "metric", "marked"]).size().rename("n_reps").reset_index()
    return out.assign(hips=variant), left_out


# ----------------------------------------------------------------------------- per-rep and per-sample outputs (read by 03_Results)

PAIR_TOLERANCE_S = 0.5           # as ks.compare_scalars


def rep_pairs(res, r_imu, r_vic):
    """The per-rep pairs behind ``bland_altman``: per leg the IMU and Vicon repetitions paired exactly as
    ``ks.compare_scalars`` pairs them (nearest start time within 0.5 s, one Vicon rep per IMU rep), long format: one row
    per pair and metric (``BA_METRICS``) with block, label, the two values, the mark of the cell, the hip plausibility
    flag of the block (HIP_ROM_MIN_FRAC / HIP_KNEE_MIN_R) and NOT_VALIDATED. Bias and limits recomputed from it equal
    ``bland_altman``."""
    invalid = res.get("hip_invalid") or set()
    nv = tuple(res.get("settings", {}).get("NOT_VALIDATED") or ())
    labels = res["blocks"]["label"]
    rows = []
    for leg in "RL":
        a = r_imu["rep_rows"][r_imu["rep_rows"]["leg"] == leg]
        b = r_vic["rep_rows"][r_vic["rep_rows"]["leg"] == leg]
        if not len(a) or not len(b):
            continue
        a, b = a.sort_values("t_start_s"), b.sort_values("t_start_s").assign(t_ref_s=b["t_start_s"])
        m = pd.merge_asof(a, b, on="t_start_s", by="leg", tolerance=PAIR_TOLERANCE_S, direction="nearest",
                          suffixes=("_imu", "_ref"))
        m = m.dropna(subset=["t_ref_s"]).assign(dt=lambda d: (d["t_start_s"] - d["t_ref_s"]).abs())
        m = m.sort_values("dt").drop_duplicates(["leg", "t_ref_s"]).sort_values("t_start_s")
        for metric in BA_METRICS:
            if metric.startswith("back_") and leg == "L":
                continue
            joint = metric.split("_")[0]
            for _, p in m.iterrows():
                blk = int(p["block_imu"])
                rows.append(dict(subject=subject_of(res["stem"]), block=blk, label=labels.get(blk, ""),
                                 leg=leg if joint != "back" else "-", t_start_s=p["t_start_s"], t_vicon_s=p["t_ref_s"],
                                 metric=metric, imu=p[f"{metric}_imu"], vicon=p[f"{metric}_ref"],
                                 marked=mark(res["stem"], leg, joint) if joint != "back" else "",
                                 hip_valid=not (joint == "hip" and (blk, leg) in invalid),
                                 not_validated=metric.startswith(nv) if nv else False))
    return pd.DataFrame(rows)


def curves_zeroed(res, imu, vic):
    """The zeroed IMU and Vicon angles (``vicon_context``) of every block on the analysis grid, valid samples of the
    block window only: block, label, t_s, then imu_<joint>_<leg> / vicon_<joint>_<leg> for every pair of ``PAIRS``."""
    blocks, tw = res["blocks"], res["ctx"]["tw"]
    ok = imu["w"]["valid_w"] & vic["w"]["valid_w"]
    out = []
    for b in blocks.index:
        m = (tw >= blocks.at[b, "start_s"]) & (tw <= blocks.at[b, "end_s"]) & ok
        if not m.any():
            continue
        d = {"block": b, "label": blocks.at[b, "label"], "t_s": tw[m]}
        for joint, (kind, _) in PAIRS.items():
            for leg in ("RL" if kind != "back" else "R"):
                name = f"{joint}_{leg}" if kind != "back" else joint
                d[f"imu_{name}"] = _imu(imu, joint, leg)[m]
                d[f"vicon_{name}"] = _imu(vic, joint, leg)[m]
        out.append(pd.DataFrame(d))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
