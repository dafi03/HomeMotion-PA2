"""
pilot_blocks.py
===============
Block-by-block analysis of a sit-to-stand pilot session recorded with notebook 01 (blocks = protocol phases whose
name starts with ``sit_to_stand``: normal, weight shift right, valgus right, normal again). Only new functions; the
analysis core ``02_knee_symmetry_analysis.py`` is imported and used unchanged. Called from the last cell of
notebook 02a. Every table and plot title carries ``pre_check_label`` of the session.

    ctx    = load_pilot(data_dir, stem, shank_sync="thigh")      # synchronised angles, as notebook 02a
    blocks = block_table(ctx["events"])                          # step 1: block windows
    reps, episodes, ranges = block_reps(ctx, blocks)             # step 2: repetitions per block, with flags
    plot_block_reps(ctx, blocks, reps, episodes, ranges, out_dir)
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
ks = importlib.import_module("02_knee_symmetry_analysis")

BLOCK_PREFIX = "sit_to_stand"
DISCARDED = "discarded_"        # recorder (manual mode): a phase that was repeated later keeps its data under this prefix
FLAGS = dict(min_s=1.5,         # a repetition shorter than this is flagged
             max_s=8.0,         # ... longer than this
             edge_s=2.0)        # ... starting or ending within this of the block end (quick stand-up transition)


def load_pilot(data_dir, stem, shank_sync="thigh", trim_s=1.0, tau_s=2.0, knee_wrap=False, sync_points="start_end",
               pose_window="last", knee_axes="calibration", hip_pairing="auto"):
    """Load, check, synchronise (``shank_sync``) and compute knee, hip and lower-back angles as notebook 02a does.
    Returns a dict with t, gyro, acc, valid, events, meta, sync, knee, knee_q, hip, back, hip_q, w, tw, label.
    ``knee_wrap``: whole-turn slips of the knee accelerometer angle removed (``ks.knee_quality``); where it slipped is
    in ``knee_wrap_events`` (empty table when off).
    ``sync_points``: "start_end" (default): clock drift from the sync_start / sync_end jumps. "all_jumps": the 3 jumps
    before every block are found (``find_block_jumps``) and the drift is the least-squares line through all jump sets,
    applied only if it passes ``block_jump_sync``'s checks (else start / end, with the reason). Then ``block_jumps``
    (jump times per block, for the Vicon files), ``sync_fit`` (both fits per sensor) and ``sync_sets`` (delay and
    residual per jump set) are in the result; empty tables with "start_end".
    ``pose_window``: which part of every ``static_pose*`` the pose checks and the hip re-zero read ("last": its last
    2 s, default; "stillest": ``pose_windows``); stored in the result, the pose functions take it from there.
    ``knee_axes``: "calibration" (default: each leg's calibration phase) or "blocks": the knee axes of both legs from
    the normal sit-to-stand blocks (``normal_blocks``: sit_to_stand, sit_to_stand_normal*), e.g. when the
    calibration movement fits the hinge model poorly; sign choice unchanged.
    ``hip_pairing``: "auto" (default: the relative sign of the hip axes by the gravity tilt error) or "tiebreak" (the
    same, but below the pairing-ratio gate the rules of ``ks.hip_angles`` decide; no reference data used); the
    decision per hip is in ``hip_pairing_report`` (empty table with "auto")."""
    if pose_window not in ("last", "stillest"):
        raise ValueError(f"pose_window must be 'last' or 'stillest', not {pose_window!r}")
    if knee_axes not in ("calibration", "blocks"):
        raise ValueError(f"knee_axes must be 'calibration' or 'blocks', not {knee_axes!r}")
    raw, events, meta = ks.load_session(Path(data_dir), stem)
    events, attempts = last_calibration(events), calibration_attempts(events)
    fs = float(meta.get("sampling_rate_hz", 104))
    clean, integrity = ks.check_integrity(raw, fs)
    t, gyro, acc, valid, sync = ks.synchronise(clean, events, fs, shank_sync=shank_sync)
    jumps, sync_fit, sync_sets, sync_note = pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), ""
    if sync_points == "all_jumps":
        jumps = find_block_jumps(t, acc["pelvis"], events, Path(data_dir), stem, meta)
        t, gyro, acc, valid, sync, sync_fit, sync_sets, sync_note = block_jump_sync(clean, events, fs, shank_sync, jumps,
                                                                                    sync)
    elif sync_points != "start_end":
        raise ValueError(f"sync_points must be 'start_end' or 'all_jumps', not {sync_points!r}")
    axis_phases = None
    if knee_axes == "blocks":
        axis_phases = [blocks_phase for blocks_phase in block_table(events)["phase"]
                       if blocks_phase == BLOCK_PREFIX or blocks_phase.startswith(BLOCK_PREFIX + "_normal")]
        if not axis_phases:
            raise ValueError(f"knee_axes='blocks': no normal block in {list(events['phase'])}")
    axes, knee, knee_q, w = ks.knee_quality(t, gyro, acc, valid, events, fs, tau_s=tau_s, trim_s=trim_s,
                                            knee_wrap=knee_wrap, axis_phases=axis_phases)
    # hip axes: from the phase 'sit_to_stand' (or squat / exercise); without one, from the first sit-to-stand block
    calib = next((p for p in ("sit_to_stand", "squat", "exercise") if p in set(events["phase"])), None) or \
        next(p for p in events["phase"] if p.startswith(BLOCK_PREFIX))
    hip_axes, hip, back, hip_q, _ = ks.hip_quality(t, gyro, acc, valid, events, fs, w, axes, (calib,),
                                                   tau_s=tau_s, trim_s=trim_s, pairing=hip_pairing, knee=knee)
    return dict(stem=stem, data_dir=Path(data_dir), fs=fs, raw_rows=len(raw), integrity=integrity, t=t, gyro=gyro,
                acc=acc, valid=valid,
                events=events, meta=meta, sync=sync, axes=axes, knee=knee, knee_q=knee_q, hip_axes=hip_axes, hip=hip,
                back=back, hip_q=hip_q, w=w, tw=w["tw"], label=ks.pre_check_label(meta), shank_sync=shank_sync,
                calibration_attempts=attempts, hip_calibration_phase=calib, knee_wrap=knee_wrap,
                pose_window=pose_window, knee_axes=knee_axes, knee_axis_phases=axis_phases, hip_pairing=hip_pairing,
                hip_pairing_report=hip_pairing_report(hip_q) if hip_pairing != "auto" else pd.DataFrame(),
                sync_points=sync_points,
                block_jumps=jumps, sync_fit=sync_fit, sync_sets=sync_sets, sync_note=sync_note,
                knee_wrap_events=knee_wrap_events(t, gyro, acc, events, w, axes, fs) if knee_wrap else
                pd.DataFrame(columns=KNEE_WRAP_COLUMNS))


JUMPS = dict(free_fall=4.0,      # m/s^2: |acc| of the pelvis below this = flight (free fall)
             min_flight_s=0.15,  # a flight shorter than this is not a jump (steps reach 0.08 s)
             cluster_s=2.5,      # jumps closer than this (landing -> next take-off) form one set
             n=3,                # jumps per set
             margin_s=1.5,       # sync window: first take-off - margin .. last landing + margin (as the sync phases)
             min_window_s=6.0)   # ... widened about its centre to at least this (synchronise needs 5 s)
SYNC_GATE = dict(residual_ms=10.0,   # every jump set's residual from the all-jumps line below this
                 max_dropped=2,      # at most this many block sets dropped as off (more: drift not linear / bad)
                 fit_diff_ms=5.0)    # the two fits may differ by at most this anywhere in the session


def _flights(t, acc_norm, a, b, cfg=JUMPS):
    """(take-off, landing, min |acc|) of every free fall of at least ``min_flight_s`` in [a, b]."""
    m = (t >= a) & (t <= b)
    x, tt = acc_norm[m], t[m]
    d = np.diff(np.r_[0, (x < cfg["free_fall"]).astype(int), 0])
    return [(tt[i], tt[j - 1], x[i:j].min()) for i, j in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))
            if tt[j - 1] - tt[i] >= cfg["min_flight_s"]]


def find_block_jumps(t, acc_pelvis, events, data_dir, stem, meta, cfg=JUMPS):
    """The set of ``n`` jumps before each block: free falls of the pelvis sensor (|acc| < ``free_fall``) in the gap
    between the phase before the block's pose and 1 s into the pose; the LAST cluster of flights there (consecutive
    flights within ``cluster_s``). One row per block: status "ok" (exactly ``n`` jumps) or "not found (k jumps)";
    take-off, landing and impact peak (max |acc| within 0.3 s after landing) of each jump on the analysis clock (s)
    and the PC clock (ISO, from the events file), the sync window, the Vicon file of the block and the jumps of other
    clusters in the same gap (``other_jumps``, e.g. a repeated set)."""
    an = np.linalg.norm(acc_pelvis, axis=1)
    names = list(events["phase"])
    raw_ev = pd.read_csv(Path(data_dir) / f"{stem}_events.csv")
    first = raw_ev[raw_ev["phase"] == events["phase"].iloc[0]].iloc[0]
    origin = pd.to_datetime(first["start"]) - pd.to_timedelta(events["start_s"].iloc[0], unit="s")
    vicon = meta.get("vicon_files", {}) or {}
    rows = []
    for b, blk in block_table(events).iterrows():
        i = names.index(blk.phase)
        pose = names[i - 1] if i > 0 and names[i - 1].startswith("static_pose") else None
        ps = events.loc[events["phase"] == pose, "start_s"].iloc[0] if pose else blk.start_s
        k = (names.index(pose) if pose else i) - 1
        gap_start = events["end_s"].iloc[k] if k >= 0 else t[0]
        fl = _flights(t, an, gap_start, ps + 1.0, cfg)
        clusters = []
        for f in fl:
            if clusters and f[0] - clusters[-1][-1][1] <= cfg["cluster_s"]:
                clusters[-1].append(f)
            else:
                clusters.append([f])
        last = clusters[-1] if clusters else []
        row = dict(block=b, phase=blk.phase, pose=pose, vicon_file=vicon.get(blk.phase, ""),
                   status="ok" if len(last) == cfg["n"] else f"not found ({len(last)} jumps)",
                   other_jumps=sum(map(len, clusters[:-1])))
        for j, (up, down, _) in enumerate(last[:cfg["n"]], start=1):
            pk = (t >= down) & (t <= down + 0.3)
            row.update({f"takeoff_{j}_s": up, f"landing_{j}_s": down, f"impact_{j}_ms2": an[pk].max(),
                        f"takeoff_{j}_pc": (origin + pd.to_timedelta(up, unit="s")).isoformat(),
                        f"landing_{j}_pc": (origin + pd.to_timedelta(down, unit="s")).isoformat()})
        if last:
            a, e = last[0][0] - cfg["margin_s"], last[-1][1] + cfg["margin_s"]
            widen = max(0.0, cfg["min_window_s"] - (e - a)) / 2
            row.update(window_start_s=a - widen, window_end_s=e + widen)
        rows.append(row)
    return pd.DataFrame(rows).set_index("block")


def block_jump_sync(clean, events, fs, shank_sync, jumps, sync_two_point, gate=SYNC_GATE):
    """Clock drift from all jump sets (sync_start, the sets before the blocks, sync_end): least-squares line per sensor.

    Delays are measured once at every set; the sensors that set the clock are checked (pelvis is the reference;
    shanks only with ``shank_sync="jump"``, else they take the thigh's delay). Gate: every set's residual from the
    line < ``residual_ms``; the worst block set above it is dropped and the line refitted, at most ``max_dropped``
    times; a start / end set above it, or more drops, = not applied. Then the two fits must agree within
    ``fit_diff_ms`` over the whole session, else not applied either. Returns the synchronised data (all-jumps line if
    applied, else the start / end result passed in), the fit table per sensor, the table per set and a note."""
    ok = jumps[jumps["status"] == "ok"]
    windows = [(f"block{b}_jumps", r.window_start_s, r.window_end_s) for b, r in ok.iterrows()]
    _, _, _, _, meas = ks.synchronise(clean, events, fs, shank_sync=shank_sync, extra_windows=windows)
    names = ["sync_start", "sync_end"] + [w[0] for w in windows]
    unmeasured = [n for n in names if f"{n}_delay_ms" not in meas.columns]
    names = [n for n in names if n not in unmeasured]
    windows = [w for w in windows if w[0] in names]
    centres = np.array([float(meas[f"{n}_centre_s"].iloc[0]) for n in names])
    checked = [r for r in meas.index if r != "pelvis" and (shank_sync == "jump" or not r.startswith("tibia"))]
    D = meas.loc[checked, [f"{n}_delay_ms" for n in names]].to_numpy(dtype=float)    # sensors x sets, ms
    keep, dropped, note = list(range(len(names))), [], ""
    while True:
        coef = [np.polyfit(centres[keep], D[i, keep], 1) for i in range(len(checked))]
        res = np.array([D[i] - np.polyval(coef[i], centres) for i in range(len(checked))])
        worst = max(keep, key=lambda j: np.abs(res[:, j]).max())
        if np.abs(res[:, worst]).max() < gate["residual_ms"]:
            break
        if names[worst] in ("sync_start", "sync_end") or len(dropped) == gate["max_dropped"]:
            note = (f"not applied: {names[worst]} is {np.abs(res[:, worst]).max():.1f} ms off the all-jumps line"
                    + (f" after dropping {', '.join(dropped)}" if dropped else ""))
            break
        dropped.append(names[worst])
        keep.remove(worst)
    two = sync_two_point.loc[checked]
    span = np.array([clean["t_pc"].min(), clean["t_pc"].max()])               # whole session, PC clock
    fit_rows = []
    for i, r in enumerate(checked):
        line_all = np.polyval(coef[i], span)
        line_two = two.at[r, "sync_start_delay_ms"] + 1e-3 * two.at[r, "drift_ppm"] * (span - centres[0])
        fit_rows.append({"sensor": r, "drift_ppm start/end": two.at[r, "drift_ppm"],
                         "drift_ppm all jumps": 1e3 * coef[i][0],
                         "max |difference| of the fits (ms)": np.abs(line_all - line_two).max(),
                         "residual rms (ms), kept sets": np.sqrt(np.mean(res[i, keep] ** 2)),
                         "residual max (ms), kept sets": np.abs(res[i, keep]).max()})
    fit = pd.DataFrame(fit_rows).set_index("sensor")
    if not note and fit["max |difference| of the fits (ms)"].max() > gate["fit_diff_ms"]:
        note = (f"not applied: the two fits differ by up to {fit['max |difference| of the fits (ms)'].max():.1f} ms "
                f"(> {gate['fit_diff_ms']:g} ms); check before relying on either")
    applied = not note
    sets = pd.DataFrame({"set": names, "centre_s": centres,
                         **{f"{r} delay (ms)": D[i] for i, r in enumerate(checked)},
                         **{f"{r} residual (ms)": res[i] for i, r in enumerate(checked)},
                         "used": [j in keep for j in range(len(names))],
                         "note": ["dropped: residual above the gate (misdetected?)" if n in dropped else ""
                                  for n in names]}).set_index("set")
    for b, r in jumps[jumps["status"] != "ok"].iterrows():
        sets.loc[f"block{b}_jumps", "note"] = f"no sync point: {r.status}"
    for n in unmeasured:
        sets.loc[n, "note"] = "no sync point: window outside the data or shorter than 5 s"
    fit["applied"] = "all jumps" if applied else "start / end"
    note = note or (f"applied: all-jumps line through {len(keep)} sets"
                    + (f"; dropped {', '.join(dropped)}" if dropped else ""))
    if applied:
        t, gyro, acc, valid, sync = ks.synchronise(clean, events, fs, shank_sync=shank_sync,
                                                   extra_windows=[w for w in windows if w[0] in
                                                                  [names[j] for j in keep]], fit="line")
    else:
        t, gyro, acc, valid, sync = ks.synchronise(clean, events, fs, shank_sync=shank_sync)
    return t, gyro, acc, valid, sync, fit, sets, note


def hip_pairing_report(hip_q):
    """Per hip: pairing ratio and gate, the rule that decided (``ks.hip_angles`` with pairing "tiebreak"), the pairing
    chosen against the one gravity chose, and both candidates' seated hip flexion peak (95th percentile in the
    sit-to-stand blocks) and correlation with the knee flexion."""
    rows = []
    for leg, q in hip_q.items():
        t = q.get("tiebreak") or {}
        rows.append(dict(leg=leg, pairing_ratio=t.get("ratio", q["pairing_ratio"]), gate=t.get("gate"),
                         decided_by=t.get("decided_by"),
                         chosen="as gravity" if t.get("chosen") == t.get("by_gravity") else "other than gravity",
                         **{k: v for k, v in t.items() if k.startswith(("gravity ", "other "))}))
    return pd.DataFrame(rows).set_index("leg")


KNEE_WRAP_COLUMNS = ["leg", "start_s", "end_s", "crossings", "net_turns", "turns_before", "turns_after", "changed",
                     "where", "inside", "flag"]


def where_in_protocol(events, a, b):
    """Phase(s) that the interval [a, b] (analysis clock) overlaps, else the gap it falls in ("gap <prev> -> <next>"),
    and the kind of the most critical one: "block" (sit_to_stand*), "pose" (static_pose*), "phase" or "gap"."""
    ev = events[~events["phase"].str.startswith(DISCARDED)]
    hit = ev[(ev["start_s"] <= b) & (ev["end_s"] >= a)]
    if len(hit):
        kinds = ["block" if p.startswith(BLOCK_PREFIX) else "pose" if p.startswith("static_pose") else "phase"
                 for p in hit["phase"]]
        kind = next((k for k in ("block", "pose", "phase") if k in kinds))
        return ", ".join(hit["phase"]), kind
    before, after = ev[ev["end_s"] < a], ev[ev["start_s"] > b]
    prev = before["phase"].iloc[-1] if len(before) else "start"
    nxt = after["phase"].iloc[0] if len(after) else "end"
    return f"gap {prev} -> {nxt}", "gap"


def knee_wrap_events(t, gyro, acc, events, w, axes, fs):
    """Where the knee accelerometer angle (relative to ``static_pose``, final axes and sign) crossed +-180 deg, i.e. the
    events of ``ks.acc_turn_slips``: one row per leg and event. ``turns_before`` / ``turns_after``: whole turns the
    unwrapped angle carried before / after it; ``net_turns`` their difference. ``changed`` = net_turns != 0: only these
    events change the angle with ``knee_wrap`` (from the event on, by net_turns x 360 deg in the accelerometer part).
    ``where``: phase(s) or gap; ``flag`` = True for a changing event that touches a block or a pose (expected only in
    the gaps, at the jumps)."""
    win, tw, rows = w["win"], w["tw"], []
    for leg, (femur, tibia, _) in ks.LEGS.items():
        j1, j2 = axes[leg]
        u = np.unwrap(ks.plane_angle(ks.lowpass(acc[tibia][win], fs, 3), j2)
                      - ks.plane_angle(ks.lowpass(acc[femur][win], fs, 3), j1))
        u -= u[w["ref"]].mean()
        k = np.round((u - ((u + np.pi) % (2 * np.pi) - np.pi)) / (2 * np.pi)).astype(int)
        for a, b in ks.acc_turn_slips(u, fs)[1]:
            where, kind = where_in_protocol(events, tw[a], tw[b + 1])
            net = int(k[b + 1] - k[a])
            rows.append(dict(leg=leg, start_s=tw[a], end_s=tw[b + 1], crossings=int((np.diff(k[a:b + 2]) != 0).sum()),
                             net_turns=net, turns_before=int(k[a]), turns_after=int(k[b + 1]), changed=net != 0,
                             where=where, inside=kind, flag=net != 0 and kind in ("block", "pose")))
    return pd.DataFrame(rows, columns=KNEE_WRAP_COLUMNS).sort_values("start_s").reset_index(drop=True)


CALIB_PHASES = ("calib_right", "swing_right", "calib_left", "swing_left")


def last_calibration(events):
    """Events in which only the LAST calibration counts: earlier attempts are renamed ``discarded_<name>``, which no
    analysis step uses (the core takes the first phase of a name). The recorder already writes them like this; this
    covers files where a phase name appears twice.

    A second ``static_pose`` = the whole calibration group was repeated: everything from the first to the last
    ``static_pose`` (calibration, poses, check, blocks recorded with the old calibration) is discarded, so the last
    ``static_pose`` is the zero reference; sync and pre-roll phases stay. After that, of a calibration or swing phase
    that still appears twice the last one is kept. Events without a repeated phase come back unchanged."""
    names = list(events["phase"])
    poses = [i for i, n in enumerate(names) if n == "static_pose"]
    for i in range(poses[0], poses[-1]) if len(poses) > 1 else ():
        if not names[i].startswith(("sync", "pre_roll", DISCARDED)):
            names[i] = DISCARDED + names[i]
    for phase in CALIB_PHASES:
        for i in [i for i, n in enumerate(names) if n == phase][:-1]:
            names[i] = DISCARDED + names[i]
    return events if names == list(events["phase"]) else events.assign(phase=names)


def calibration_attempts(events):
    """{leg: number of calibration phases of that leg in the events}, discarded and repeated ones included."""
    names = list(events["phase"])
    return {leg: sum(n in (calib, DISCARDED + calib) for n in names) for leg, (_, _, calib) in ks.LEGS.items()}


def titled(ctx, text):
    """``text`` with the session's pre-check label in front (if any)."""
    return f"{ctx['label']}: {text}" if ctx["label"] else text


# =============================================================================
# Step 1: block windows
# =============================================================================

def block_table(events, prefix=BLOCK_PREFIX):
    """One row per block: protocol phase, start, end and duration (s, analysis clock), in recording order.
    Raises if no block is found or two blocks overlap."""
    ev = events[events["phase"].str.startswith(prefix)].reset_index(drop=True)
    if ev.empty:
        raise ValueError(f"no phase starting with '{prefix}' in the events: {list(events['phase'])}")
    out = pd.DataFrame(dict(block=np.arange(1, len(ev) + 1), phase=ev["phase"], start_s=ev["start_s"],
                            end_s=ev["end_s"], duration_s=ev["end_s"] - ev["start_s"]))
    overlap = out["start_s"].iloc[1:].to_numpy() < out["end_s"].iloc[:-1].to_numpy()
    if overlap.any():
        raise ValueError(f"overlapping blocks: {list(out['phase'][1:][overlap])}")
    return out.set_index("block")


def search_from_pose(events, blocks):
    """``blocks`` with every block's window starting at the start of the ``static_pose*`` right before it (if the
    phase before the block is one), so a first repetition that began while the pose was still running is inside;
    the phase start is kept in ``phase_start_s``. Everything that reads the block window (repetitions, block metrics,
    stand-ups, plots, knee swing check) then uses this search window."""
    names = list(events["phase"])
    out = blocks.copy()
    out["phase_start_s"] = blocks["start_s"]
    for b, blk in blocks.iterrows():
        i = names.index(blk.phase)
        if i > 0 and names[i - 1].startswith("static_pose"):
            out.at[b, "start_s"] = events["start_s"].iloc[i - 1]
    out["duration_s"] = out["end_s"] - out["start_s"]
    return out


# =============================================================================
# Step 2: repetitions per block, with flags
# =============================================================================

def zones(alpha, sts=ks.STS):
    """Seated (2) / transition (1) / standing (0) per sample and the range used, exactly as in
    ``find_sit_stand_reps``: 2nd-98th percentile of ``alpha`` (the window that is passed in)."""
    lo, hi = np.percentile(alpha, [2, 98])
    z = np.where(alpha >= lo + sts["seated_frac"] * (hi - lo), 2, np.where(alpha <= lo + sts["stand_frac"] * (hi - lo), 0, 1))
    return z, lo, hi


def standing_episodes(alpha, reps, sts=ks.STS):
    """Every middle run of a repetition in ``alpha`` and whether it became one, so nothing is dropped silently.
    Seated cycle (default): the standing runs (zone 0), reasons 'repetition', 'no seated before', 'no seated
    after', 'too short' (< ``min_duration_s``). Standing cycle (``rep_def="standing"``): the seated runs (zone 2),
    reasons 'repetition', 'no standing before', 'no standing after', 'too short'."""
    z, _, _ = zones(alpha, sts)
    idx = np.flatnonzero(z != 1)
    cut = np.flatnonzero(np.diff(z[idx])) + 1
    runs = [(z[idx[a]], idx[a], idx[b - 1]) for a, b in zip(np.r_[0, cut], np.r_[cut, len(idx)]) if b > a]
    middle, outer, name = (2, 0, "standing") if sts.get("rep_def", "seated") == "standing" else (0, 2, "seated")
    out = []
    for k, (zone, a, b) in enumerate(runs):
        if zone != middle:
            continue
        before = k > 0 and runs[k - 1][0] == outer
        after = k + 1 < len(runs) and runs[k + 1][0] == outer
        counted = any(r[1] <= b and r[3] >= a for r in reps)
        reason = ("repetition" if counted else f"no {name} before" if not before else f"no {name} after"
                  if not after else "too short")
        out.append(dict(start=a, end=b, status=reason))
    return out


def block_reps(ctx, blocks, flags=FLAGS, sts=ks.STS):
    """``find_sit_stand_reps`` on each block window separately (mean of both knees, as for bilateral exercises in
    ``exercise_metrics``). ``sts``: its parameters; with ``rep_def="standing"`` the repetition is standing ->
    seated -> standing and its times are start (leaving standing), seated_s (seated reached), sit_s (middle of the
    seated pause), seat_off_s, end_s (standing again) instead of upright_s / stand_s / lowering_s.
    Returns (reps, episodes, ranges):

    reps:     one row per repetition: times, duration, knee peak R / L (deg), seated at its start, and flags
              (short, long, near the block end).
    episodes: every standing run in the block and whether it became a repetition (or why not).
    ranges:   per block the 2nd-98th percentile range and the seated / standing thresholds that the zones used.
    """
    tw, fs, knee = ctx["tw"], ctx["fs"], ctx["knee"]
    mean = 0.5 * (knee["R"] + knee["L"])
    rows, eps, rng = [], [], []
    for b, blk in blocks.iterrows():
        lo, hi = np.searchsorted(tw, [blk.start_s, blk.end_s])
        alpha = mean[lo:hi]
        found = ks.find_sit_stand_reps(alpha, fs, **sts)
        standing_def = sts.get("rep_def", "seated") == "standing"
        z, p2, p98 = zones(alpha, sts)
        rng.append(dict(block=b, phase=blk.phase, p2_deg=p2, p98_deg=p98, range_deg=p98 - p2,
                        seated_above_deg=p2 + sts["seated_frac"] * (p98 - p2),
                        standing_below_deg=p2 + sts["stand_frac"] * (p98 - p2)))
        for n, (i0, ia, ip, ib, i1) in enumerate(found, start=1):
            s = slice(lo + i0, lo + i1 + 1)
            dur = (i1 - i0) / fs
            seated = p2 + sts["seated_frac"] * (p98 - p2)
            times = (dict(seated_s=tw[lo + ia], sit_s=tw[lo + ip], seat_off_s=tw[lo + ib]) if standing_def else
                     dict(upright_s=tw[lo + ia], stand_s=tw[lo + ip], lowering_s=tw[lo + ib]))
            row = dict(block=b, phase=blk.phase, rep=n, start_s=tw[lo + i0], **times, end_s=tw[lo + i1], duration_s=dur,
                       knee_peak_R=knee["R"][s].max(), knee_peak_L=knee["L"][s].max(),
                       knee_at_start=alpha[i0], knee_at_end=alpha[i1],
                       # seated at the start: within 10 % of the range below the seated threshold (rep_def
                       # "standing": standing at the start, within 10 % of the range above the standing threshold)
                       **({"starts_standing": bool(alpha[i0] <= p2 + (sts["stand_frac"] + 0.1) * (p98 - p2))}
                          if standing_def else {"starts_seated": bool(alpha[i0] >= seated - 0.1 * (p98 - p2))}),
                       flag_short=dur < flags["min_s"], flag_long=dur > flags["max_s"],
                       flag_block_end=bool(tw[lo + i1] > blk.end_s - flags["edge_s"]
                                           or tw[lo + i0] > blk.end_s - flags["edge_s"]))
            row["flagged"] = row["flag_short"] or row["flag_long"] or row["flag_block_end"] or \
                not row["starts_standing" if standing_def else "starts_seated"]
            rows.append(row)
        for e in standing_episodes(alpha, found, sts):
            eps.append(dict(block=b, phase=blk.phase, start_s=tw[lo + e["start"]], end_s=tw[lo + e["end"]],
                            duration_s=(e["end"] - e["start"]) / fs, status=e["status"]))
    return pd.DataFrame(rows), pd.DataFrame(eps), pd.DataFrame(rng).set_index("block")


def _done(fig, path, show):
    """Save the figure; show it inline (notebook) or close it."""
    import matplotlib.pyplot as plt
    fig.savefig(path, dpi=110)
    plt.show() if show else plt.close(fig)


def plot_block_reps(ctx, blocks, reps, episodes, ranges, out_dir, margin_s=3.0, show=False):
    """One PNG per block: knee R and L, repetitions shaded (flagged ones red), standing runs that are not a
    repetition hatched, the seated / standing thresholds of the block as dotted lines. ``show``: also inline."""
    import matplotlib
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tw, knee, paths = ctx["tw"], ctx["knee"], []
    for b, blk in blocks.iterrows():
        m = (tw >= blk.start_s - margin_s) & (tw <= blk.end_s + margin_s)
        fig, ax = plt.subplots(figsize=(14, 4), constrained_layout=True)
        ax.axvspan(blk.start_s, blk.end_s, color="0.92", zorder=0)
        for leg, c in (("R", "#2a78d6"), ("L", "#eb6834")):
            ax.plot(tw[m], knee[leg][m], lw=1.0, color=c, label=f"{leg} knee")
        for _, r in reps[reps["block"] == b].iterrows():
            ax.axvspan(r.start_s, r.end_s, color="#d62728" if r.flagged else "#2ca02c", alpha=0.18, lw=0)
            ax.text(r.stand_s if "stand_s" in r else r.sit_s, 2, str(r.rep), ha="center", fontsize=8,
                    color="#d62728" if r.flagged else "0.2")
        for _, e in episodes[(episodes["block"] == b) & (episodes["status"] != "repetition")].iterrows():
            ax.axvspan(e.start_s, e.end_s, facecolor="none", edgecolor="0.4", hatch="///", lw=0)
            ax.text(0.5 * (e.start_s + e.end_s), 12, e.status, ha="center", fontsize=7, color="0.3")
        for col, ls in (("seated_above_deg", ":"), ("standing_below_deg", ":")):
            ax.axhline(ranges.at[b, col], color="0.4", ls=ls, lw=0.8)
        n, nf = (reps["block"] == b).sum(), int(reps.loc[reps["block"] == b, "flagged"].sum())
        ax.set(xlabel="time (s)", ylabel="knee flexion (deg)",
               title=titled(ctx, f"block {b} '{blk.phase}': {n} repetitions ({nf} flagged, red); hatched = "
                                 f"{'seated' if 'sit_s' in reps else 'standing'} run not counted; dotted = seated / "
                                 "standing thresholds"))
        ax.legend(loc="upper right", fontsize=8)
        path = out_dir / f"block{b}_{blk.phase}_reps.png"
        _done(fig, path, show)
        paths.append(path)
    return paths


# =============================================================================
# Step 3: metrics per block
# =============================================================================

METRICS = ("knee_peak_deg", "knee_rom_deg", "hip_peak_deg", "hip_rom_deg", "knee_vel_peak_dps")


def block_metrics(ctx, blocks, affected="R", sts=None):
    """``exercise_metrics`` on each block as its own trial (same repetition windows as ``block_reps``: mean of both
    knees, block window). Returns (reps, table): all repetitions, and one row per block with n reps, mean and SD per
    leg of ``METRICS``, SI of the leg means, SI per repetition (mean, SD), curve index and mean |difference| (deg).
    A block without a repetition gets a row with 0 reps and NaN values (and no rows in ``reps``)."""
    all_reps, rows = [], []
    for b, blk in blocks.iterrows():
        trial = pd.DataFrame(dict(exercise=["sit_to_stand"], start_s=[blk.start_s], end_s=[blk.end_s]),
                             index=[f"block{b}"])
        reps, summary, ci = ks.exercise_metrics(ctx["tw"], trial, ctx["knee"], ctx["hip"], ctx["back"], ctx["fs"],
                                                ctx["w"]["valid_w"], affected=affected,
                                                rep_by_exercise={"sit_to_stand": sts} if sts else None)
        B = "L" if affected == "R" else "R"
        if summary.empty:                   # no repetition found in the block: same columns, NaN values, 0 reps
            s = pd.DataFrame(np.nan, index=["reps", *METRICS],
                             columns=[f"{affected} mean", f"{affected} sd", f"{B} mean", f"{B} sd", "SI %",
                                      "SI rep mean %", "SI rep sd %"])
            s.loc["reps"] = 0
            ci = pd.DataFrame(np.nan, index=pd.MultiIndex.from_product([["sit_to_stand"], ["knee", "hip"]]),
                              columns=["curve index %", "mean abs diff (deg)"])
        else:
            reps.insert(0, "block", b)
            all_reps.append(reps)
            s = summary.loc["sit_to_stand"]
        row = dict(block=b, phase=blk.phase, n_reps_R=int(s.at["reps", f"{affected} mean"]),
                   n_reps_L=int(s.at["reps", f"{B} mean"]))
        for c in METRICS:
            for leg in (affected, B):
                row[f"{c} {leg} mean"], row[f"{c} {leg} sd"] = s.at[c, f"{leg} mean"], s.at[c, f"{leg} sd"]
            row[f"{c} SI %"] = s.at[c, "SI %"]
            row[f"{c} SI rep mean %"], row[f"{c} SI rep sd %"] = s.at[c, "SI rep mean %"], s.at[c, "SI rep sd %"]
        for joint in ("knee", "hip"):
            row[f"{joint} curve index %"] = ci.loc[("sit_to_stand", joint), "curve index %"]
            row[f"{joint} mean abs diff deg"] = ci.loc[("sit_to_stand", joint), "mean abs diff (deg)"]
        rows.append(row)
    return pd.concat(all_reps, ignore_index=True), pd.DataFrame(rows).set_index("block")


# =============================================================================
# Step 4: noise floor (normal vs normal) and fault blocks against it
# =============================================================================

def noise_floor(table, reps, normals=(1, 4)):
    """Per metric and leg (and for the SI, the curve indices): normal block A vs normal block B (the noise floor,
    incl. drift and fatigue), and every other block against the mean of the two normal blocks, absolute and in units
    of the normal-block SD (pooled SD of the repetitions of both normal blocks; SI/curve: SD of the per-repetition SI
    for the SI, none for the curve values). "above noise" = |difference| > |normal A - normal B|."""
    a, b = normals
    nrm = reps[reps["block"].isin(normals)]
    rows = []
    quantities = [(f"{c} {leg} mean", nrm.loc[nrm["leg"] == leg, c].std()) for c in METRICS for leg in ("R", "L")]
    quantities += [(f"{c} SI %", np.nan) for c in METRICS]
    quantities += [(f"{j} curve index %", np.nan) for j in ("knee", "hip")]
    quantities += [(f"{j} mean abs diff deg", np.nan) for j in ("knee", "hip")]
    for q, sd in quantities:
        floor = table.at[b, q] - table.at[a, q]
        base = 0.5 * (table.at[a, q] + table.at[b, q])
        row = {"quantity": q, f"normal{a}": table.at[a, q], f"normal{b}": table.at[b, q],
               "noise floor (normal B - A)": floor, "normal SD": sd}
        for blk in table.index.difference(normals):
            d = table.at[blk, q] - base
            name = table.at[blk, "phase"].replace("sit_to_stand_", "")
            row[f"{name}: diff"] = d
            row[f"{name}: diff / SD"] = d / sd if sd and np.isfinite(sd) else np.nan
            row[f"{name}: above noise"] = bool(abs(d) > abs(floor))
        rows.append(row)
    return pd.DataFrame(rows).set_index("quantity")


def frontal_hip(ctx, reps, n_points=101):
    """Hip adduction and rotation per block and leg: per-repetition peak and range (mean, SD), and the mean
    time-normalised curve of each. Uses the repetition windows of ``reps`` (rows of the right leg)."""
    tw, hip = ctx["tw"], ctx["hip"]
    norm = lambda x: np.interp(np.linspace(0, 1, n_points), np.linspace(0, 1, len(x)), x)
    rows, curves = [], {}
    for (b, leg), g in reps.groupby(["block", "leg"]):
        vals = {k: [] for k in ("add_peak", "add_range", "rot_peak", "rot_range")}
        for _, r in g.iterrows():
            s = slice(*np.searchsorted(tw, [r.t_start_s, r.t_end_s]) + [0, 1])
            add, rot = hip[leg][s, 1], hip[leg][s, 2]
            vals["add_peak"].append(add.max()), vals["add_range"].append(np.ptp(add))
            vals["rot_peak"].append(rot.max()), vals["rot_range"].append(np.ptp(rot))
            curves.setdefault((b, leg), []).append(np.c_[norm(add), norm(rot)])
        rows.append(dict(block=b, leg=leg, **{f"{k} mean": np.mean(v) for k, v in vals.items()},
                         **{f"{k} sd": np.std(v, ddof=1) for k, v in vals.items()}))
    return pd.DataFrame(rows).set_index(["block", "leg"]), {k: np.mean(v, axis=0) for k, v in curves.items()}


def plot_frontal_hip(ctx, blocks, curves, out_dir, show=False, xlabel="repetition (% from seat-off to seated)"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 7), sharex=True, constrained_layout=True)
    x = np.linspace(0, 100, 101)
    styles, markers = ("-", "--", "-.", ":"), ("o", "s", "^", "D", "v", "P", "X", "*")
    many = len(blocks) > len(styles)          # more than four blocks: short labels, legend below the plots
    short = lambda b: blocks.at[b, "phase"].removeprefix(BLOCK_PREFIX).lstrip("_") or "normal"
    for (b, leg), c in curves.items():
        # blocks 1-4: line style only; from block 5 the line styles repeat with a marker per block
        ls = styles[(b - 1) % len(styles)]
        mk = dict(marker=markers[(b - 5) % len(markers)], markevery=10, ms=4) if b > len(styles) else {}
        col = "#2a78d6" if leg == "R" else "#eb6834"
        for j, name in enumerate(("adduction (+)", "internal rotation (+)")):
            ax[j, 0 if leg == "R" else 1].plot(x, c[:, j], ls=ls, color=col, lw=1.4,
                                               label=f"{b} {short(b)}" if many else f"block {b} {blocks.at[b, 'phase']}",
                                               **mk)
    for j, title in enumerate(("hip adduction (+), deg", "hip internal rotation (+), deg")):
        for k, leg in enumerate(("R", "L")):
            ax[j, k].set(title=titled(ctx, f"{leg} {title.split(',')[0]}: mean curve per block"), ylabel=title)
            if not many:
                ax[j, k].legend(fontsize=7)
            elif j == 1:
                ax[j, k].legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False,
                                title="block")
    for k in range(2):
        ax[1, k].set_xlabel(xlabel)
    _done(fig, Path(out_dir) / "hip_frontal_curves.png", show)


# =============================================================================
# Step 5: hinge fit on the repetition windows
# =============================================================================

def hinge_on_reps(ctx, reps, min_rate=0.5):
    """rel_rms per block and overall on the repetition samples: (a) calibration axes (``knee_quality``),
    (b) axes fitted on those samples (``estimate_knee_axis``). Same 15 Hz filter and moving-sample rule as the check."""
    fs, win = ctx["fs"], ctx["w"]["win"]
    tw, rows = ctx["tw"], []
    for leg, (femur, tibia, _) in ks.LEGS.items():
        g_f, g_t = ctx["gyro"][femur][win], ctx["gyro"][tibia][win]
        g1, g2 = ks.lowpass(g_f, fs, 15), ks.lowpass(g_t, fs, 15)
        moving = (np.linalg.norm(g1, axis=1) > min_rate) | (np.linalg.norm(g2, axis=1) > min_rate)
        j1, j2 = ctx["axes"][leg]
        groups = [(b, g) for b, g in reps[reps["leg"] == leg].groupby("block")] + [("all", reps[reps["leg"] == leg])]
        for b, g in groups:
            mask = np.zeros(len(tw), bool)
            for _, r in g.iterrows():
                lo, hi = np.searchsorted(tw, [r.t_start_s, r.t_end_s])
                mask[lo:hi + 1] = True
            mv = mask & moving
            p1, p2 = np.linalg.norm(np.cross(g1[mv], j1), axis=1), np.linalg.norm(np.cross(g2[mv], j2), axis=1)
            a = np.sqrt(np.mean((p1 - p2) ** 2)) / np.mean(0.5 * (p1 + p2))
            _, _, q = ks.estimate_knee_axis(g_f[mask], g_t[mask], fs, min_rate)
            rows.append(dict(leg=leg, block=b, seconds=mask.sum() / fs, rel_rms_calibration=ctx["knee_q"][leg]["rel_rms"],
                             rel_rms_calib_axes=a, excitation_calib_axes=np.mean(0.5 * (p1 + p2)),
                             rel_rms_own_axes=q["rel_rms"], excitation_own_axes=q["excitation_rad_s"]))
    return pd.DataFrame(rows).set_index(["block", "leg"]).sort_index()


# =============================================================================
# Step 6: data quality snapshot
# =============================================================================

POSE_STILL = dict(threshold_dps=10.0,   # "still": max over all sensors of |gyro| (0.25 s mean) below this
                  min_s=1.0,            # shortest window
                  step_s=0.25,          # window lengths tried: tail_s, tail_s - step, ... down to min_s
                  smooth_s=0.25)


def stillness(ctx, smooth_s=POSE_STILL["smooth_s"]):
    """Max over all sensors of the gyroscope magnitude (deg/s), moving mean over ``smooth_s``, on ``ctx["t"]``."""
    from scipy.ndimage import uniform_filter1d
    g = np.max([np.degrees(np.linalg.norm(v, axis=1)) for v in ctx["gyro"].values()], axis=0)
    return uniform_filter1d(g, max(1, int(round(smooth_s * ctx["fs"]))))


def pose_windows(ctx, tail_s=2.0, cfg=POSE_STILL):
    """The window of every ``static_pose*`` that the pose checks and the hip re-zero read, by ``ctx["pose_window"]``:

    "last" (default): the last ``tail_s`` of the pose (as before).
    "stillest": the longest window of at most ``tail_s`` and at least ``min_s`` in which the stillness (``stillness``)
    stays below ``threshold_dps``; of those of that length the one with the lowest mean. None at ``min_s``: the
    ``min_s`` window with the lowest mean, ``still`` = False. For poses cut short by a block that starts early.

    One row per pose: pose start / end, window start / end (s and relative to the pose start), length, mean and max
    stillness in the window (deg/s), still (max below the threshold)."""
    ev, t = ctx["events"], ctx["t"]
    g = stillness(ctx)
    mode = ctx.get("pose_window", "last")
    rows = []
    for p in [x for x in ev["phase"] if x.startswith("static_pose")]:
        a, b = ks.phase_window(ev, p)
        if mode == "last":
            w0, w1 = b - tail_s, b
        else:
            i0, i1 = np.searchsorted(t, [a, b], side="left")[0], np.searchsorted(t, b, side="right")
            x = g[i0:i1]
            cs = np.r_[0.0, np.cumsum(x)]
            w0 = w1 = None
            length = tail_s
            while length >= cfg["min_s"] - 1e-9 and w0 is None:
                n = int(round(length * ctx["fs"]))
                if 0 < n <= len(x):
                    means = (cs[n:] - cs[:-n]) / n
                    from scipy.ndimage import maximum_filter1d
                    maxes = maximum_filter1d(x, n, origin=-(n // 2))[:len(x) - n + 1] if n > 1 else x
                    ok = np.flatnonzero(maxes < cfg["threshold_dps"])
                    if len(ok):
                        k = ok[np.argmin(means[ok])]
                        w0, w1 = t[i0 + k], t[i0 + k + n - 1]
                length -= cfg["step_s"]
            if w0 is None:
                n = min(len(x), int(round(cfg["min_s"] * ctx["fs"])))
                means = (cs[n:] - cs[:-n]) / n
                k = int(np.argmin(means))
                w0, w1 = t[i0 + k], t[i0 + k + n - 1]
        m = (t >= w0) & (t <= w1)
        rows.append(dict(pose=p, pose_start_s=a, pose_end_s=b, start_s=w0, end_s=w1, from_pose_start_s=w0 - a,
                         to_pose_start_s=w1 - a, length_s=w1 - w0, still_mean_dps=g[m].mean(),
                         still_max_dps=g[m].max(), still=bool(g[m].max() < cfg["threshold_dps"]), mode=mode))
    return pd.DataFrame(rows).set_index("pose")


def _pose_win(ctx, tail_s):
    """{pose: (start, end)} of ``pose_windows``."""
    pw = pose_windows(ctx, tail_s)
    return {p: (r.start_s, r.end_s) for p, r in pw.iterrows()}


def pose_tail(ctx, tail_s=2.0):
    """Sensor tilt change against ``static_pose`` and knee angle in the LAST ``tail_s`` seconds of every later
    standing pose. In this pilot the subject stood up at the start of the poses after blocks 2-4, so the whole-pose
    means (``sensor_tilt_change``, ``knee_quality``) contain the stand-up."""
    ev, t, tw, acc = ctx["events"], ctx["t"], ctx["tw"], ctx["acc"]
    up = lambda r, m: (lambda a: a / np.linalg.norm(a))(acc[r][m].mean(axis=0))
    ref = {r: up(r, ks.phase_mask(ev, t, "static_pose", 1.0)) for r in acc}
    tilt, knee = {}, {}
    W = _pose_win(ctx, tail_s)
    for p in [x for x in ev["phase"] if x.startswith("static_pose_")]:
        a, b = W[p]
        m, mw = (t >= a) & (t <= b), (tw >= a) & (tw <= b)
        tilt[p] = {r: np.degrees(np.arccos(np.clip(ref[r] @ up(r, m), -1, 1))) for r in acc}
        knee[p] = {f"knee {leg}": ctx["knee"][leg][mw].mean() for leg in ks.LEGS}
    return pd.DataFrame(tilt), pd.DataFrame(knee)


def hip_quality_table(ctx, limits=ks.GATE):
    """The hip checks of ``session_checks`` for this session, plus the hip rotation in the standing poses (heading
    drift: rotation about the vertical is not corrected by gravity)."""
    rows = {}
    for leg, q in ctx["hip_q"].items():
        rows[leg] = dict(dominance_pelvis=q["dominance_pelvis"], dominance_femur=q["dominance_femur"],
                         femur_vs_knee_deg=q["femur_vs_knee_deg"], pairing_ratio=q["pairing_ratio"],
                         drift_deg=q["drift_deg"],
                         **{k.replace(" (deg)", ""): v for k, v in q.items() if "rotation" in k},
                         dominance_ok=min(q["dominance_pelvis"], q["dominance_femur"]) >= limits["min_dominance"],
                         axis_ok=q["femur_vs_knee_deg"] <= limits["max_axis_diff_deg"],
                         sign_ok=q["pairing_ratio"] >= limits["min_pairing_ratio"],
                         drift_ok=q["drift_deg"] <= limits["max_static_deg"])
    return pd.DataFrame(rows).T


def quality_snapshot(ctx, out_dir, tail_s=2.0, show=False):
    """Sensor tilt change against ``static_pose`` in the last ``tail_s`` of every standing pose (``pose_tail``; plot
    over time, whole-pose values as thin lines for comparison), the knee in those windows, and the pre-roll /
    approval facts from the events and meta files."""
    import matplotlib.pyplot as plt
    ev, tw = ctx["events"], ctx["tw"]
    whole = ks.sensor_tilt_change(ctx["acc"], ctx["t"], ev)
    tilt, knee_tail = pose_tail(ctx, tail_s)
    times = {p: ks.phase_window(ev, p)[1] for p in tilt.columns}
    which = f"last {tail_s:g} s" if ctx.get("pose_window", "last") == "last" else "stillest window"
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    for role, r in tilt.iterrows():
        line, = ax.plot([times[p] for p in tilt.columns], r.values, "o-", label=f"{role} ({which})",
                        lw=2 if role.endswith("_R") else 1)
        ax.plot([times[p] for p in tilt.columns], whole.loc[role, tilt.columns].values, ":", lw=0.8,
                color=line.get_color())
    for p, x in times.items():
        ax.text(x, ax.get_ylim()[1] * 0.97, p.replace("static_pose_", "pose "), fontsize=7, ha="center", va="top")
    ax.axhline(ks.GATE["max_tilt_deg"], color="r", ls="--", lw=0.8, label="warning limit")
    ax.set(xlabel="time (s)", ylabel="tilt change vs static_pose (deg)",
           title=titled(ctx, f"sensor tilt change, {which} of each standing pose "
                             "(dotted: whole pose, includes the stand-up)"))
    ax.legend(fontsize=8, ncol=3)
    _done(fig, Path(out_dir) / "sensor_tilt.png", show)
    angles = knee_tail
    meta = ctx["meta"]
    csv = pd.to_datetime(pd.read_csv(ctx["data_dir"] / f"{ctx['stem']}.csv", usecols=["pc_timestamp"])["pc_timestamp"])
    file_ev = pd.read_csv(ctx["data_dir"] / f"{ctx['stem']}_events.csv")
    approved = pd.to_datetime(file_ev.loc[file_ev["phase"] == "pre_roll", "end"]).min()
    facts = dict(pre_roll_in_meta=meta.get("pre_roll"), pre_roll_in_events_file="pre_roll" in set(file_ev["phase"]),
                 pre_roll_in_analysis_events="pre_roll" in set(ev["phase"]),
                 rows_in_file=len(csv), rows_before_approval=int((csv < approved).sum()) if pd.notna(approved) else 0,
                 rows_loaded=ctx["raw_rows"],
                 sync_start_starts_at_s=round(ks.phase_window(ev, "sync_start")[0], 2), prep_s=meta.get("prep_s"),
                 aborted=meta.get("aborted"), pre_check_failed=meta.get("pre_check_failed"),
                 check_phase_s=round(float(np.diff(ks.phase_window(ev, "check"))[0]), 1)
                 if "check" in set(ev["phase"]) else None)
    return tilt, angles, facts


# =============================================================================
# Sessions A / B (follow-up): stand-ups, posture of the poses, hip heading drift, comparison
# =============================================================================

def pose_posture(ctx, tail_s=2.0, seated_deg=45.0):
    """Posture of every standing-pose phase (``static_pose*``) from the mean knee angle in its last ``tail_s``:
    "seated" above ``seated_deg``, else "standing". The checks that assume standing are n/a for seated poses."""
    ev, tw, knee = ctx["events"], ctx["tw"], ctx["knee"]
    W = _pose_win(ctx, tail_s)
    stillest = ctx.get("pose_window", "last") != "last"
    rows = []
    for p in [x for x in ev["phase"] if x.startswith("static_pose")]:
        a, b = ks.phase_window(ev, p)
        m = (tw >= W[p][0]) & (tw <= W[p][1])
        first = (tw >= a) & (tw <= a + tail_s)
        k = 0.5 * (knee["R"] + knee["L"])
        rows.append(dict(pose=p, start_s=a, end_s=b, knee_first_deg=k[first].mean(), knee_last_deg=k[m].mean(),
                         posture="seated" if k[m].mean() > seated_deg else "standing",
                         changed_inside=bool(abs(k[first].mean() - k[m].mean()) > seated_deg / 2),
                         **(dict(window_start_s=W[p][0], window_end_s=W[p][1]) if stillest else {})))
    return pd.DataFrame(rows).set_index("pose")


def pose_checks(ctx, tail_s=2.0):
    """The standing-pose checks with posture taken into account, last ``tail_s`` of every pose: tilt change of every
    sensor and knee angle against the reference of the SAME posture (standing: ``static_pose``; seated: the first
    seated pose). ``knee_quality`` / ``sensor_tilt_change`` themselves are unchanged and still compare everything
    with standing; their values for seated poses are n/a."""
    ev, t, tw, acc = ctx["events"], ctx["t"], ctx["tw"], ctx["acc"]
    post = pose_posture(ctx, tail_s)
    up = lambda r, m: (lambda a: a / np.linalg.norm(a))(acc[r][m].mean(axis=0))
    W = _pose_win(ctx, tail_s)
    win = lambda p, grid: (grid >= W[p][0]) & (grid <= W[p][1])
    refs = {"standing": "static_pose", "seated": next((p for p in post.index if post.at[p, "posture"] == "seated"), None)}
    rows = []
    for p in post.index:
        ref = refs[post.at[p, "posture"]]
        row = dict(pose=p, posture=post.at[p, "posture"], reference=ref)
        for r in acc:
            row[f"tilt {r}"] = np.degrees(np.arccos(np.clip(up(r, win(ref, t)) @ up(r, win(p, t)), -1, 1)))
        for leg in ks.LEGS:
            row[f"knee {leg} vs ref"] = ctx["knee"][leg][win(p, tw)].mean() - ctx["knee"][leg][win(ref, tw)].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("pose")


def _excursions(alpha, sts=ks.STS, min_depth=0.25):
    """Leaving the seated zone without reaching the standing zone (between two seated runs), deeper than
    ``min_depth`` of the range below the seated threshold: (start, end, index of the minimum)."""
    z, p2, p98 = zones(alpha, sts)
    seated_thr = p2 + sts["seated_frac"] * (p98 - p2)
    seated = z == 2
    edges = np.flatnonzero(np.diff(seated.astype(int)))
    out = []
    for a, b in zip(edges[::2] if seated[0] else edges[1::2], (edges[1::2] if seated[0] else edges[2::2])):
        seg = slice(a + 1, b + 1)
        if not (z[seg] == 0).any() and alpha[seg].min() < seated_thr - min_depth * (p98 - p2):
            out.append((a + 1, b, a + 1 + int(np.argmin(alpha[seg]))))
    return out


def standups(ctx, blocks, reps, episodes, flags=FLAGS):
    """Every stand-up per block, mapped to the detector: 'repetition' (seat-off of a detected repetition, which runs
    seated -> standing -> seated, i.e. one stand-up plus the following sit-down), 'final, stayed standing' or
    'final, cut off by the block end' (a stand-up whose sit-down is not inside the block: no repetition), and
    'partial (standing zone not reached)' (the mean of both knees never reached the standing zone: no repetition).
    Returns (stand-ups, per-block summary with counts, first sit-down, and the margin from the last stand-up to the
    block end). "Cut off" = seated again before the end of the pose that follows the block."""
    tw, fs, knee = ctx["tw"], ctx["fs"], ctx["knee"]
    names = list(ctx["events"]["phase"])
    mean = 0.5 * (knee["R"] + knee["L"])
    rows, summary = [], []
    for b, blk in blocks.iterrows():
        lo, hi = np.searchsorted(tw, [blk.start_s, blk.end_s])
        alpha = mean[lo:hi]
        _, p2, p98 = zones(alpha)
        seated_thr = p2 + ks.STS["seated_frac"] * (p98 - p2)
        for _, r in reps[reps["block"] == b].iterrows():
            rows.append(dict(block=b, t_s=r.start_s, upright_s=r.upright_s, kind="repetition", rep=r.rep,
                             min_knee_R=knee["R"][np.searchsorted(tw, r.start_s):np.searchsorted(tw, r.end_s)].min(),
                             min_knee_L=knee["L"][np.searchsorted(tw, r.start_s):np.searchsorted(tw, r.end_s)].min()))
        ep = episodes[episodes["block"] == b]
        for _, e in ep[ep["status"] == "no seated after"].iterrows():
            i = np.searchsorted(tw, e.end_s)
            pose = next((p for p in names[names.index(blk.phase) + 1:] if p.startswith("static_pose")), None)
            after = (tw > blk.end_s) & (tw <= (ks.phase_window(ctx["events"], pose)[1] if pose else blk.end_s))
            back = np.flatnonzero(mean[after] >= seated_thr)
            kind = (f"final, cut off by the block end (seated again {tw[after][back[0]] - blk.end_s:.1f} s after it)"
                    if len(back) else "final, stayed standing")
            starts_seated = mean[max(np.searchsorted(tw, e.start_s) - int(fs), 0)] >= seated_thr - 0.25 * (p98 - p2)
            if starts_seated:
                rows.append(dict(block=b, t_s=e.start_s, upright_s=e.start_s, kind=kind, rep=np.nan,
                                 min_knee_R=knee["R"][np.searchsorted(tw, e.start_s):i + 1].min(),
                                 min_knee_L=knee["L"][np.searchsorted(tw, e.start_s):i + 1].min()))
        for a, e_, mn in _excursions(alpha):
            rows.append(dict(block=b, t_s=tw[lo + a], upright_s=tw[lo + mn], kind="partial (standing zone not reached)",
                             rep=np.nan, min_knee_R=knee["R"][lo + a:lo + e_ + 1].min(),
                             min_knee_L=knee["L"][lo + a:lo + e_ + 1].min()))
        first = ep[ep["status"] == "no seated before"]
        su = [r for r in rows if r["block"] == b]
        last = max(su, key=lambda r: r["t_s"]) if su else None
        summary.append(dict(block=b, phase=blk.phase, standups=len(su),
                            repetitions=sum(r["kind"] == "repetition" for r in su),
                            final_not_a_rep=sum(r["kind"].startswith("final") for r in su),
                            partial_not_a_rep=sum(r["kind"].startswith("partial") for r in su),
                            starts=("standing, first sit-down at %.1f s (before repetition 1, in no repetition)"
                                    % first["end_s"].iloc[0]) if len(first) else "seated",
                            margin_last_standup_to_end_s=blk.end_s - last["upright_s"] if last else np.nan,
                            reps_within_2s_of_start=int((reps.loc[reps["block"] == b, "start_s"]
                                                         < blk.start_s + flags["edge_s"]).sum())))
    out = pd.DataFrame(rows).sort_values(["block", "t_s"]).reset_index(drop=True)
    out.insert(1, "standup", out.groupby("block").cumcount() + 1)
    return out, pd.DataFrame(summary).set_index("block")


def standups_standing(ctx, blocks, reps, episodes, sts, flags=FLAGS):
    """``standups`` for the standing cycle (``rep_def="standing"``: standing -> sit down -> stand up -> standing).
    Every stand-up per block (``t_s`` = seat-off, ``upright_s`` = standing reached): 'repetition' (the stand-up that
    ends a repetition), 'first, block started seated' (a stand-up with no standing before its sit-down in the
    block), 'not a repetition, too short' (the cycle is shorter than ``min_duration_s``) and 'partial (standing zone
    not reached)'; a sit-down whose stand-up is not in the block is listed as 'last, stand-up after the block end
    (x s after it)' or 'last, stayed seated'. Summary per block: counts, how the block starts and ends, the margin
    from the last stand-up to the block end and the repetitions starting within ``edge_s`` of the block start."""
    tw, knee = ctx["tw"], ctx["knee"]
    names = list(ctx["events"]["phase"])
    mean = 0.5 * (knee["R"] + knee["L"])
    rows, summary = [], []
    mins = lambda a, e: dict(min_knee_R=knee["R"][np.searchsorted(tw, a):np.searchsorted(tw, e) + 1].min(),
                             min_knee_L=knee["L"][np.searchsorted(tw, a):np.searchsorted(tw, e) + 1].min())
    for b, blk in blocks.iterrows():
        lo, hi = np.searchsorted(tw, [blk.start_s, blk.end_s])
        alpha = mean[lo:hi]
        _, p2, p98 = zones(alpha, sts)
        standing_thr = p2 + sts["stand_frac"] * (p98 - p2)
        for _, r in reps[reps["block"] == b].iterrows():
            rows.append(dict(block=b, t_s=r.seat_off_s, upright_s=r.end_s, kind="repetition", rep=r.rep,
                             **mins(r.seat_off_s, r.end_s)))
        ep = episodes[episodes["block"] == b]
        for _, e in ep[ep["status"].isin(["no standing before", "too short"])].iterrows():
            after = (tw > e.end_s) & (tw <= blk.end_s) & (mean <= standing_thr)
            if after.any():                                  # stood up again inside the block
                up = tw[after][0]
                kind = ("first, block started seated" if e.status == "no standing before"
                        else "not a repetition, too short")
                rows.append(dict(block=b, t_s=e.end_s, upright_s=up, kind=kind, rep=np.nan, **mins(e.end_s, up)))
        for _, e in ep[ep["status"] == "no standing after"].iterrows():
            pose = next((p for p in names[names.index(blk.phase) + 1:] if p.startswith("static_pose")), None)
            later = (tw > blk.end_s) & (tw <= (ks.phase_window(ctx["events"], pose)[1] if pose else blk.end_s))
            up = np.flatnonzero(mean[later] <= standing_thr)
            if len(up):
                rows.append(dict(block=b, t_s=blk.end_s, upright_s=tw[later][up[0]],
                                 kind=f"last, stand-up after the block end ({tw[later][up[0]] - blk.end_s:.1f} s after it)",
                                 rep=np.nan, **mins(e.start_s, tw[later][up[0]])))
            else:
                rows.append(dict(block=b, t_s=blk.end_s, upright_s=np.nan, kind="last, stayed seated", rep=np.nan,
                                 min_knee_R=np.nan, min_knee_L=np.nan))
        for a, e_, mn in _excursions(alpha, sts):
            rows.append(dict(block=b, t_s=tw[lo + a], upright_s=tw[lo + mn], kind="partial (standing zone not reached)",
                             rep=np.nan, min_knee_R=knee["R"][lo + a:lo + e_ + 1].min(),
                             min_knee_L=knee["L"][lo + a:lo + e_ + 1].min()))
        su = [r for r in rows if r["block"] == b]
        ups = [r["upright_s"] for r in su if np.isfinite(r["upright_s"]) and r["upright_s"] <= blk.end_s]
        z = zones(alpha, sts)[0]
        summary.append(dict(block=b, phase=blk.phase, standups=sum(r["kind"] != "last, stayed seated" for r in su),
                            repetitions=sum(r["kind"] == "repetition" for r in su),
                            other_not_a_rep=sum(r["kind"].startswith(("first", "last", "not a rep")) for r in su),
                            partial_not_a_rep=sum(r["kind"].startswith("partial") for r in su),
                            starts="seated" if z[z != 1][:1].tolist() == [2] else "standing",
                            ends="seated" if z[z != 1][-1:].tolist() == [2] else "standing",
                            margin_last_standup_to_end_s=blk.end_s - max(ups) if ups else np.nan,
                            reps_within_2s_of_start=int((reps.loc[reps["block"] == b, "start_s"]
                                                         < blk.start_s + flags["edge_s"]).sum())))
    out = pd.DataFrame(rows, columns=["block", "t_s", "upright_s", "kind", "rep", "min_knee_R", "min_knee_L"])
    out = out.sort_values(["block", "t_s"]).reset_index(drop=True)
    out.insert(1, "standup", out.groupby("block").cumcount() + 1)
    return out, pd.DataFrame(summary).set_index("block")


def plot_standups(ctx, blocks, reps, su, ranges, out_dir, margin_s=6.0, show=False):
    """As ``plot_block_reps``, with every stand-up marked: green = repetition (shaded window), orange triangle =
    final stand-up (no repetition; standing cycle: first / last / too short), purple triangle = partial stand-up (no
    repetition); red shading = flagged repetition. Includes the time just around the block (grey = the block)."""
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tw, knee, paths = ctx["tw"], ctx["knee"], []
    for b, blk in blocks.iterrows():
        m = (tw >= blk.start_s - margin_s) & (tw <= blk.end_s + margin_s)
        fig, ax = plt.subplots(figsize=(14, 4), constrained_layout=True)
        ax.axvspan(blk.start_s, blk.end_s, color="0.92", zorder=0)
        for leg, c in (("R", "#2a78d6"), ("L", "#eb6834")):
            ax.plot(tw[m], knee[leg][m], lw=1.0, color=c, label=f"{leg} knee")
        for _, r in reps[reps["block"] == b].iterrows():
            ax.axvspan(r.start_s, r.end_s, color="#d62728" if r.flagged else "#2ca02c", alpha=0.18, lw=0)
        for _, s in su[su["block"] == b].iterrows():
            col = "#2ca02c" if s.kind == "repetition" else "#9467bd" if s.kind.startswith("partial") else "#ff7f0e"
            x = s.upright_s if np.isfinite(s.upright_s) else s.t_s
            ax.plot(x, -6, "^", color=col, ms=8)
            ax.text(x, -12, str(s.standup), ha="center", fontsize=7, color=col)
        for col in ("seated_above_deg", "standing_below_deg"):
            ax.axhline(ranges.at[b, col], color="0.4", ls=":", lw=0.8)
        n = (su["block"] == b).sum()
        nr = int((reps["block"] == b).sum())
        ax.set(xlabel="time (s)", ylabel="knee flexion (deg)", ylim=(-16, None),
               title=titled(ctx, f"block {b} '{blk.phase}': {n} stand-ups, {nr} repetitions (shaded; red = flagged); "
                                 "triangles: green = repetition, orange = "
                                 f"{'first / last / too short' if 'sit_s' in reps else 'final'}, purple = partial"))
        ax.legend(loc="upper right", fontsize=8)
        path = out_dir / f"block{b}_{blk.phase}_standups.png"
        _done(fig, path, show)
        paths.append(path)
    return paths


# ------------------------------------------------------------------ hip heading drift

def _hip_rotations(ctx, leg):
    """Hip rotation matrices H(t) rebuilt from the hip angles (ZXY). The sign conventions of ``hip_angles`` (flexion
    sign, mirrored left side) are fixed conjugations, so angles BETWEEN two H are the true ones."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler("ZXY", np.radians(ctx["hip"][leg]))


def hip_pose_drift(ctx, tail_s=2.0):
    """Hip heading drift per sensor pair (pelvis-femur_R, pelvis-femur_L) at every pose (last ``tail_s``): angle
    between the mean hip rotation in the pose and in the reference pose of the same posture (standing:
    ``static_pose``; seated: first seated pose), and its part about the pelvis vertical (heading, the part gravity
    cannot correct). Same posture assumed = same true hip orientation."""
    from scipy.spatial.transform import Rotation
    post = pose_posture(ctx, tail_s)
    tw = ctx["tw"]
    refs = {"standing": "static_pose", "seated": next((p for p in post.index if post.at[p, "posture"] == "seated"), None)}
    W = _pose_win(ctx, tail_s)
    rows = []
    for leg in ks.LEGS:
        H = _hip_rotations(ctx, leg)
        mean = lambda p: H[(tw >= W[p][0]) & (tw <= W[p][1])].mean()
        for p in post.index:
            ref = refs[post.at[p, "posture"]]
            e = (mean(p) * mean(ref).inv()).as_rotvec()
            rows.append(dict(leg=leg, pose=p, t_s=post.at[p, "end_s"], posture=post.at[p, "posture"], reference=ref,
                             drift_deg=np.degrees(np.linalg.norm(e)), heading_deg=np.degrees(e[1])))
    return pd.DataFrame(rows).set_index(["leg", "pose"])


def hip_block_drift(drift, blocks, events):
    """Hip heading drift across each block: pose before vs pose after (only if both have the same posture)."""
    names = list(events["phase"])
    rows = []
    for b, blk in blocks.iterrows():
        i = names.index(blk.phase)
        before = next(p for p in names[:i][::-1] if p.startswith("static_pose"))
        after = next((p for p in names[i + 1:] if p.startswith("static_pose")), None)
        for leg in ks.LEGS:
            ok = after is not None and drift.at[(leg, before), "posture"] == drift.at[(leg, after), "posture"]
            rows.append(dict(block=b, phase=blk.phase, leg=leg, pose_before=before, pose_after=after,
                             heading_change_deg=(drift.at[(leg, after), "heading_deg"] - drift.at[(leg, before), "heading_deg"])
                             if ok else np.nan, note="" if ok else "posture differs: n/a"))
    return pd.DataFrame(rows).set_index(["block", "leg"])


def plot_hip_drift(ctx, drift, out_dir, show=False):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 4), constrained_layout=True)
    for leg, col in (("R", "#2a78d6"), ("L", "#eb6834")):
        d = drift.loc[leg]
        for posture, mk in (("standing", "o-"), ("seated", "s--")):
            s = d[d["posture"] == posture]
            if len(s):
                ax[0].plot(s["t_s"], s["heading_deg"], mk, color=col, label=f"pelvis-femur_{leg}, {posture}")
                ax[1].plot(s["t_s"], s["drift_deg"], mk, color=col, label=f"pelvis-femur_{leg}, {posture}")
    for _, e in ctx["events"].iterrows():
        if e.phase.startswith(BLOCK_PREFIX):
            for a in ax:
                a.axvspan(e.start_s, e.end_s, color="0.9", zorder=0)
    ax[0].set(xlabel="time (s)", ylabel="deg", title=titled(ctx, "hip heading drift at the poses (about the vertical)"))
    ax[1].set(xlabel="time (s)", ylabel="deg", title=titled(ctx, "total hip drift at the poses (same-posture reference)"))
    for a in ax:
        a.axhline(0, color="0.5", lw=0.6)
        a.legend(fontsize=7)
    _done(fig, Path(out_dir) / "hip_heading_drift.png", show)


def rezero_windows(ctx, blocks, reps, tail_s=2.0):
    """Still windows right before each block's first repetition, for the heading re-zero diagnostic: the last
    ``tail_s`` of the preceding pose if it is standing (session B), else the still seated part between the block
    start and the first seat-off (session A)."""
    post = pose_posture(ctx, tail_s)
    W = _pose_win(ctx, tail_s)
    names = list(ctx["events"]["phase"])
    out = {}
    for b, blk in blocks.iterrows():
        before = next(p for p in names[:names.index(blk.phase)][::-1] if p.startswith("static_pose"))
        first = reps.loc[reps["block"] == b, "start_s"].min()
        if post.at[before, "posture"] == "standing":
            out[b] = ("standing", *W[before])
        else:
            out[b] = ("seated", max(blk.start_s, first - 0.3 - tail_s), first - 0.3)
    return out


def hip_rezero_heading(ctx, windows, max_deg=None):
    """DIAGNOSTIC, not used by default: hip angles with the heading re-zeroed at each window. In the window the hip
    rotation is compared with the reference of the same posture (standing: identity = ``static_pose``; seated: the
    first seated window); its part about the pelvis vertical (approximated by the y axis of the pelvis frame,
    i.e. pelvis upright) is removed from there until the next window. Returns ({leg: (N, 3) deg}, applied headings).
    ``max_deg``: re-zero a block only if the heading it removes is below this (deg); a block above it is left as is
    (no correction from its window to the next one) and the table gets the column ``applied``. None = every block."""
    from scipy.spatial.transform import Rotation
    tw, out, applied = ctx["tw"], {}, []
    seated_ref = next((w for w in windows.values() if w[0] == "seated"), None)
    starts = sorted(windows.items(), key=lambda kv: kv[1][1])
    for leg in ks.LEGS:
        H = _hip_rotations(ctx, leg)
        mean = lambda a, b: H[(tw >= a) & (tw <= b)].mean()
        corr, last = np.zeros(len(tw)), 0.0
        for k, (b, (posture, a, e)) in enumerate(starts):
            end = starts[k + 1][1][1] if k + 1 < len(starts) else tw[-1] + 1
            empty = not ((tw >= a) & (tw <= e)).any() or (posture == "seated" and
                                                          not ((tw >= seated_ref[1]) & (tw <= seated_ref[2])).any())
            if empty:                       # no sample in the window: this block not re-zeroed (NaN), the
                corr[(tw >= a) & (tw < end)] = last     # correction of the window before carries on
                applied.append(dict(leg=leg, block=b, posture=posture, heading_removed_deg=np.nan))
                continue
            ref = Rotation.identity() if posture == "standing" else mean(*seated_ref[1:])
            psi = (mean(a, e) * ref.inv()).as_rotvec()[1]
            if max_deg is not None and abs(np.degrees(psi)) >= max_deg:
                corr[(tw >= a) & (tw < end)] = last = 0.0      # not re-zeroed: this block as is
                applied.append(dict(leg=leg, block=b, posture=posture, heading_removed_deg=np.degrees(psi),
                                    applied=False))
                continue
            corr[(tw >= a) & (tw < end)] = last = psi
            applied.append(dict(leg=leg, block=b, posture=posture, heading_removed_deg=np.degrees(psi),
                                **({"applied": True} if max_deg is not None else {})))
        Hc = Rotation.from_rotvec(np.outer(-corr, [0, 1, 0])) * H
        out[leg] = np.degrees(Hc.as_euler("ZXY"))
    return out, pd.DataFrame(applied).set_index(["block", "leg"])


def pose_bias(ctx, tail_s=2.0, roles=("pelvis", "femur_R", "femur_L")):
    """Gyroscope mean (deg/s) per axis and magnitude in the last ``tail_s`` of every pose (bias estimate; any slow
    movement adds to it), and the change of each against ``static_pose`` (the bias the angles subtract)."""
    ev, t = ctx["events"], ctx["t"]
    rows = []
    W = _pose_win(ctx, tail_s)
    for p in [x for x in ev["phase"] if x.startswith("static_pose")]:
        a, b = W[p]
        m = (t >= a) & (t <= b)
        for r in roles:
            g = np.degrees(ctx["gyro"][r][m].mean(axis=0))
            rows.append(dict(pose=p, sensor=r, x=g[0], y=g[1], z=g[2]))
    df = pd.DataFrame(rows).set_index(["sensor", "pose"])
    ref = df.xs("static_pose", level="pose")
    df["change_vs_static_pose"] = [np.linalg.norm(df.loc[i, ["x", "y", "z"]].to_numpy() - ref.loc[i[0]].to_numpy())
                                   for i in df.index]
    return df


# ------------------------------------------------------------------ one session, comparison

def normal_blocks(blocks, prefix=BLOCK_PREFIX):
    """Blocks labelled normal by their phase name: ``sit_to_stand`` or ``sit_to_stand_normal...``."""
    return [b for b, p in blocks["phase"].items() if p == prefix or p.startswith(prefix + "_normal")]


def analyse_session(data_dir, stem, out_dir, name="", affected="R", shank_sync="thigh", show=False, normals=None,
                    knee_wrap=False, sync_points="start_end", pose_window="last", rep_search="block", rep_def="seated",
                    min_rep_s=None, knee_axes="calibration", hip_pairing="auto"):
    """Steps 1-3 for one session, every table saved as CSV and every plot as PNG in ``out_dir``. Returns a dict.
    ``normals``: the normal blocks (block numbers); the noise floor compares the first and the last of them. None =
    by label (``normal_blocks``). With fewer than 2 the noise floor is skipped (``noise`` empty).
    ``knee_wrap``, ``sync_points``, ``pose_window``: see ``load_pilot`` (defaults = unchanged results); their tables
    are saved too (``knee_wrap_events``, ``block_jumps``, ``sync_fit``, ``sync_sets``, ``pose_windows``) when the
    setting is on. ``rep_search``: "block" (default): repetitions searched in the block phase; "pose": from the start
    of the pose before each block (``search_from_pose``), reps get ``starts_in_pose``. ``rep_def``: "seated"
    (default: seated -> standing -> seated) or "standing" (standing -> seated -> standing, ``ks.find_sit_stand_reps``);
    the stand-up table and plot follow it. ``min_rep_s``: shortest repetition (s) and the limit of the "too short"
    flag; None = ``ks.STS`` / ``FLAGS`` (1.5 s)."""
    sts = None if rep_def == "seated" and min_rep_s is None else \
        {**ks.STS, "rep_def": rep_def, **({"min_duration_s": min_rep_s} if min_rep_s is not None else {})}
    if rep_search not in ("block", "pose"):
        raise ValueError(f"rep_search must be 'block' or 'pose', not {rep_search!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = load_pilot(data_dir, stem, shank_sync=shank_sync, knee_wrap=knee_wrap, sync_points=sync_points,
                     pose_window=pose_window, knee_axes=knee_axes, hip_pairing=hip_pairing)
    blocks = block_table(ctx["events"])
    if rep_search == "pose":
        blocks = search_from_pose(ctx["events"], blocks)
    # the "too short" flag uses the counting minimum when one is given (02c: MIN_REP_S), else FLAGS (1.5 s)
    flags = FLAGS if min_rep_s is None else {**FLAGS, "min_s": min_rep_s}
    reps, episodes, ranges = block_reps(ctx, blocks, flags=flags, sts=sts or ks.STS)
    if rep_search == "pose" and len(reps):
        reps["starts_in_pose"] = reps["start_s"] < reps["block"].map(blocks["phase_start_s"])
    reps["flag_block_start"] = reps.apply(lambda r: r.start_s < blocks.at[r.block, "start_s"] + FLAGS["edge_s"], axis=1)
    reps["flagged"] = reps["flagged"] | reps["flag_block_start"]
    su, su_summary = (standups_standing(ctx, blocks, reps, episodes, sts) if rep_def == "standing" else
                      standups(ctx, blocks, reps, episodes))
    plot_standups(ctx, blocks, reps, su, ranges, out_dir, show=show)
    rep_rows, table = block_metrics(ctx, blocks, affected, sts=sts)
    given = normals is not None
    normals = list(normals) if given else normal_blocks(blocks)
    pair = (normals[0], normals[-1]) if len(normals) >= 2 else None
    if pair is None and not given:
        print(f"{stem}: {len(normals)} normal block(s): no noise floor (needs a first and a last normal block)")
    noise = noise_floor(table, rep_rows, pair) if pair else pd.DataFrame()
    drift = hip_pose_drift(ctx)
    block_drift = hip_block_drift(drift, blocks, ctx["events"])
    plot_hip_drift(ctx, drift, out_dir, show=show)
    windows = rezero_windows(ctx, blocks, reps)
    hip_rz, applied = hip_rezero_heading(ctx, windows)
    table_rz = block_metrics({**ctx, "hip": hip_rz}, blocks, affected, sts=sts)[1]
    hip_cols = [f"hip_peak_deg {l} mean" for l in ("R", "L")] + ["hip_peak_deg SI %"] + \
               [f"hip_rom_deg {l} mean" for l in ("R", "L")]
    hip_cmp = pd.concat({"as is": table[hip_cols], "heading re-zeroed": table_rz[hip_cols]}, axis=1)
    res = dict(name=name, stem=stem, ctx=ctx, blocks=blocks, reps=reps, episodes=episodes, ranges=ranges, standups=su,
               standup_summary=su_summary, rep_rows=rep_rows, table=table, noise=noise, posture=pose_posture(ctx),
               pose_checks=pose_checks(ctx), hip_drift=drift, hip_block_drift=block_drift, hip_rezero=hip_cmp,
               hip_rezero_applied=applied, hip_rezero_noise=noise_floor(table_rz, rep_rows, pair) if pair else pd.DataFrame(),
               hip_quality=hip_quality_table(ctx), bias=pose_bias(ctx), hinge=hinge_on_reps(ctx, rep_rows), sts=sts)
    for k in ("blocks", "reps", "episodes", "ranges", "standups", "standup_summary", "table", "noise", "posture",
              "pose_checks", "hip_drift", "hip_block_drift", "hip_rezero", "hip_rezero_applied", "hip_rezero_noise",
              "hip_quality", "bias", "hinge"):
        res[k].to_csv(out_dir / f"{k}.csv")
    rep_rows.to_csv(out_dir / "repetition_metrics.csv", index=False)
    if knee_wrap:
        ctx["knee_wrap_events"].to_csv(out_dir / "knee_wrap_events.csv", index=False)
    if sync_points != "start_end":
        for k in ("block_jumps", "sync_fit", "sync_sets"):
            ctx[k].to_csv(out_dir / f"{k}.csv")
        (out_dir / "sync_note.txt").write_text(ctx["sync_note"] + "\n")
    if pose_window != "last":
        pose_windows(ctx).to_csv(out_dir / "pose_windows.csv")
    if hip_pairing != "auto":
        ctx["hip_pairing_report"].to_csv(out_dir / "hip_pairing.csv")
    return res


def precheck_values(data_dir, stem):
    """The recorder's pre-exercise check replayed on the data it saw (up to 1.5 s into ``check``): criterion and
    R / L values (``diag_hinge.load_real``)."""
    dh = importlib.import_module("diag_hinge")
    return dh.load_real(Path(data_dir), stem)[-1]


KNEE_FLOOR = [f"{c} {leg} mean" for c in ("knee_peak_deg", "knee_rom_deg", "knee_vel_peak_dps") for leg in ("R", "L")] \
    + ["knee_peak_deg SI %", "knee_rom_deg SI %", "knee_vel_peak_dps SI %", "knee curve index %",
       "knee mean abs diff deg"]
HIP_FLOOR = ["hip_peak_deg R mean", "hip_peak_deg L mean", "hip_peak_deg SI %"]


def compare_sessions(results, data_dirs):
    """One row per session: pre-check values, repetitions per block (flagged), knee and hip noise floor (normal block
    4 - normal block 1), hip noise floor after the heading re-zero, right-sensor tilt (same-posture poses)."""
    rows = []
    for name, r in results.items():
        pc = precheck_values(data_dirs[name], r["stem"])
        row = {"session": f"{name} ({r['stem'][8:23]})", "label": r["ctx"]["label"] or "-"}
        for chk in ("knee excitation", "knee hinge fit rel_rms", "knee sign margin", "knee standing-pose drift",
                    "sensor tilt change"):
            row[f"pre-check {chk}"] = f"{pc.at[chk, 'R']} / {pc.at[chk, 'L']} ({pc.at[chk, 'status']})"
        row["repetitions per block"] = " / ".join(str(int((r["reps"]["block"] == b).sum())) for b in r["blocks"].index)
        row["flagged repetitions"] = int(r["reps"]["flagged"].sum())
        row["stand-ups per block"] = " / ".join(str(int(v)) for v in r["standup_summary"]["standups"])
        row["stand-ups not in a repetition"] = int((r["standup_summary"]["final_not_a_rep"]
                                                    + r["standup_summary"]["partial_not_a_rep"]).sum())
        for q in KNEE_FLOOR + HIP_FLOOR:
            row[f"noise floor {q}"] = r["noise"].at[q, "noise floor (normal B - A)"]
        for q in HIP_FLOOR:
            row[f"noise floor re-zeroed {q}"] = r["hip_rezero_noise"].at[q, "noise floor (normal B - A)"]
        pcs = r["pose_checks"]
        row["max tilt femur_R / tibia_R, same posture (deg)"] = \
            f"{pcs['tilt femur_R'].max():.1f} / {pcs['tilt tibia_R'].max():.1f}"
        row["seated poses"] = ", ".join(pcs.index[pcs["posture"] == "seated"]) or "-"
        rows.append(row)
    return pd.DataFrame(rows).set_index("session").T


def fault_directions(results, metrics=KNEE_FLOOR + HIP_FLOOR):
    """Per fault block and metric: difference to the mean of the normal blocks in each session, whether it is above
    that session's noise floor, and whether the sessions move in the same direction. Plus the normal blocks of the
    sessions against each other (mean of the two normal blocks)."""
    names = list(results)
    rows = []
    for q in metrics:
        row = {"quantity": q}
        for n in names:
            t = results[n]["table"]
            row[f"{n} normal mean"] = 0.5 * (t.at[1, q] + t.at[4, q])
        row["normal: difference between sessions"] = row[f"{names[-1]} normal mean"] - row[f"{names[0]} normal mean"]
        for fault in ("shift_R", "valgus_R"):
            signs = []
            for n in names:
                nf = results[n]["noise"]
                d, above = nf.at[q, f"{fault}: diff"], nf.at[q, f"{fault}: above noise"]
                row[f"{fault} {n} diff"], row[f"{fault} {n} above noise"] = d, above
                signs.append(np.sign(d))
            row[f"{fault} same direction"] = bool(len(set(signs)) == 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("quantity")
