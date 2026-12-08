"""
diag_hinge.py
=============
Diagnostics of the knee hinge-fit check (``rel_rms``) and the knee sign margin of the pre-exercise check in
``02_knee_symmetry_analysis.py``. Read-only with respect to the analysis: the module is imported and its functions
are called unchanged; nothing in it is modified.

    python src/diag_hinge.py                       # all parts, PNGs to data/diag_hinge/
    python src/diag_hinge.py --out some/folder

Part 2: synthetic hinge (known axes, known sign) through the real functions ``estimate_knee_axis`` and
        ``knee_quality``: clean, gyro noise + bias, shank time offset, tibial rotation, soft tissue, sign margin.
Part 3: real data: pre-check replay of the latest calibration, residual vs time / shank speed, time-shift sweep,
        fast samples only, sit-to-stand segment of the 2026-10-08 session.

Synthetic accelerometers contain gravity only (no linear acceleration): enough for the sign test, whose
accelerometer part is the low-frequency gravity angle.
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
m = importlib.import_module("02_knee_symmetry_analysis")

FS = 104.0
LATEST = (ROOT / "data/raw", "session_20261104_142825_subject01")
STS_SESSION = (ROOT / "data/raw/old", "session_20261008_151612_subject01")   # phase "exercise" = sit-to-stand


# =============================================================================
# Hinge residual: the same steps as estimate_knee_axis, plus a Seel-style refinement of both axes
# =============================================================================

def hinge_terms(g_femur, g_tibia, fs=FS, min_rate=0.5):
    """Filtered gyros and the moving mask exactly as in ``estimate_knee_axis`` (15 Hz low-pass, either > min_rate)."""
    g1, g2 = m.lowpass(g_femur, fs, 15), m.lowpass(g_tibia, fs, 15)
    moving = (np.linalg.norm(g1, axis=1) > min_rate) | (np.linalg.norm(g2, axis=1) > min_rate)
    if moving.sum() < 50:
        moving[:] = True
    return g1, g2, moving


def residual(g1, g2, j1, j2):
    """Per-sample hinge residual e = ||g1 x j1|| - ||g2 x j2|| and the excitation term 0.5 (||g1 x j1|| + ||g2 x j2||)."""
    p1, p2 = np.linalg.norm(np.cross(g1, j1), axis=1), np.linalg.norm(np.cross(g2, j2), axis=1)
    return p1 - p2, 0.5 * (p1 + p2)


def rel_rms(g1, g2, j1, j2):
    e, x = residual(g1, g2, j1, j2)
    return np.sqrt(np.mean(e ** 2)) / np.mean(x)


def _unit(p):
    phi, th = p
    return np.array([np.cos(phi) * np.cos(th), np.cos(phi) * np.sin(th), np.sin(phi)])


def _angles(j):
    return np.arcsin(np.clip(j[2], -1, 1)), np.arctan2(j[1], j[0])


def seel_refine(g1, g2, j1, j2, n_starts=8, seed=0):
    """Both axes by non-linear least squares on e (Seel et al. 2014, Eq. 3.3), from the closed form and random
    starts. Returns (j1, j2) with the lowest cost; signs are not identifiable (and do not change e)."""
    rng = np.random.default_rng(seed)
    fun = lambda x: residual(g1, g2, _unit(x[:2]), _unit(x[2:]))[0]
    starts = [np.r_[_angles(j1), _angles(j2)]] + [rng.uniform(-np.pi, np.pi, 4) for _ in range(n_starts)]
    best = min((least_squares(fun, x0, method="lm") for x0 in starts), key=lambda r: r.cost)
    return _unit(best.x[:2]), _unit(best.x[2:])


def fit(g_femur, g_tibia, fs=FS, refine=True):
    """Closed form (the real function) and, optionally, the refined fit. Dict of rel_rms and axes."""
    j1, j2, q = m.estimate_knee_axis(g_femur, g_tibia, fs)
    g1, g2, mv = hinge_terms(g_femur, g_tibia, fs)
    out = dict(rel_rms=q["rel_rms"], excitation=q["excitation_rad_s"], j1=j1, j2=j2,
               rel_rms_check=rel_rms(g1[mv], g2[mv], j1, j2))
    if refine:
        r1, r2 = seel_refine(g1[mv], g2[mv], j1, j2)
        out.update(rel_rms_refined=rel_rms(g1[mv], g2[mv], r1, r2), j1_ref=r1, j2_ref=r2)
    return out


def axis_err(j, true):
    return np.degrees(np.arccos(min(1.0, abs(j @ true))))


def shift(x, t, d):
    """x(t + d): positive d moves the signal earlier (undoes a delay of d)."""
    return np.column_stack([np.interp(t + d, t, x[:, k]) for k in range(x.shape[1])])


# =============================================================================
# Part 2: synthetic hinge
# =============================================================================

def _smooth_noise(rng, n, fs, f_lo, f_hi, n_sin=4):
    """Sum of sinusoids with random frequencies in [f_lo, f_hi] Hz, unit RMS."""
    t = np.arange(n) / fs
    x = sum(np.sin(2 * np.pi * rng.uniform(f_lo, f_hi) * t + rng.uniform(0, 2 * np.pi)) for _ in range(n_sin))
    return x / x.std()


def _envelope(t, a, b, ramp=1.0):
    return np.clip(np.minimum(t - a, b - t) / ramp, 0, 1)


def synth_leg(t, a, b, rng, whole_deg=(30, 15, 15), knee_deg=(60, 80), half_cycle_s=1.0, tibial_rot_deg=0.0,
              screw_home_deg=0.0, soft_tissue_deg=0.0, swing=None, swing_deg=30.0, swing_period_s=2.0):
    """Thigh and shank sensor orientations (scipy Rotations) of one leg that moves inside [a, b] and stands still
    otherwise, plus the true knee axis in both sensor frames.

    World: x medio-lateral (knee axis when standing), y forward, z up. Thigh = whole-leg rotation (hip flexion about
    x, abduction about y, rotation about z: smooth random, ``whole_deg`` RMS amplitudes); shank = thigh * Rx(-knee).
    Knee: 0 -> A -> 0 in 2 * ``half_cycle_s``, A uniform in ``knee_deg``. Tibial rotation about the shank long axis:
    coupled to flexion (``screw_home_deg`` at full flexion) and independent (``tibial_rot_deg`` RMS). Soft tissue:
    random 2-8 Hz rotation of each sensor on its segment (``soft_tissue_deg`` RMS) during the movement.
    ``swing`` (start, end): straight-leg swings in that window, hip flexion +-``swing_deg``, knee straight.
    """
    n, env = len(t), _envelope(t, a, b)
    hip = np.column_stack([np.radians(d) * _smooth_noise(rng, n, FS, 0.2, 0.8) for d in whole_deg]) * env[:, None]
    if swing is not None:
        hip[:, 0] += np.radians(swing_deg) * np.sin(2 * np.pi * t / swing_period_s) * _envelope(t, *swing)
    phase = ((t - a) % (2 * half_cycle_s)) / half_cycle_s                        # 0..2 per knee cycle
    amp = np.radians(rng.uniform(*knee_deg, size=int((b - a) / (2 * half_cycle_s)) + 2))
    cycle = np.clip(((t - a) // (2 * half_cycle_s)).astype(int), 0, len(amp) - 1)
    knee = amp[cycle] / 2 * (1 - np.cos(np.pi * phase)) * ((t >= a + 1) & (t <= b - 1))
    knee = m.lowpass(knee, FS, 3)                                                  # no corners at the cycle ends
    tib = np.radians(screw_home_deg) * knee / max(knee.max(), 1e-9) \
        + np.radians(tibial_rot_deg) * _smooth_noise(rng, n, FS, 0.3, 1.0) * env
    R_thigh = Rotation.from_euler("zyx", hip[:, ::-1])                            # rot, abd, flex
    R_shank = R_thigh * Rotation.from_euler("x", -knee[:, None]) * Rotation.from_euler("z", tib[:, None])
    S1, S2 = Rotation.random(random_state=rng.integers(1 << 31)), Rotation.random(random_state=rng.integers(1 << 31))
    if soft_tissue_deg:
        wob = lambda: Rotation.from_rotvec(np.column_stack(
            [np.radians(soft_tissue_deg) * _smooth_noise(rng, n, FS, 2, 8) for _ in range(3)]) / np.sqrt(3)
            * env[:, None])
        Q1, Q2 = R_thigh * wob() * S1, R_shank * wob() * S2
    else:
        Q1, Q2 = R_thigh * S1, R_shank * S2
    jx = np.array([1.0, 0, 0])
    return Q1, Q2, S1.inv().apply(jx), S2.inv().apply(jx), np.degrees(knee)


def imu(Q, fs=FS):
    """Body-frame gyro (rad/s, central differences) and gravity-only specific force (m/s^2) of orientations Q."""
    rv = (Q[:-1].inv() * Q[1:]).as_rotvec() * fs
    g = np.vstack([rv[:1], 0.5 * (rv[1:] + rv[:-1]), rv[-1:]])
    return g, Q.inv().apply(np.tile([0, 0, m.G], (len(Q), 1)))


SYN_PHASES = [("static_pose", 5), ("calib_right", 40), ("static_pose_2", 5), ("calib_left", 40),
              ("static_pose_3", 5), ("check", 3)]
SYN_PHASES_SWING = [("static_pose", 5), ("calib_right", 40), ("swing_right", 22), ("static_pose_2", 5),
                    ("calib_left", 40), ("swing_left", 22), ("static_pose_3", 5), ("check", 3)]


def synth_session(seed=0, noise_dps=0.0, bias_dps=0.0, offset_ms=0.0, with_swing=False, **leg_kw):
    """Synthetic pre-check recording (both legs, protocol phases of notebook 01) as gyro/acc dicts + events.
    ``with_swing``: a straight-leg swing phase after each calibration (``SYN_PHASES_SWING``)."""
    rng = np.random.default_rng(seed)
    phases = SYN_PHASES_SWING if with_swing else SYN_PHASES
    ends = np.cumsum([d for _, d in phases])
    events = pd.DataFrame(dict(phase=[p for p, _ in phases], start_s=ends - [d for _, d in phases], end_s=ends))
    t = np.arange(0, ends[-1], 1 / FS)
    gyro, acc, truth = {}, {}, {}
    for leg, (femur, tibia, calib) in m.LEGS.items():
        a, b = m.phase_window(events, calib)
        swing = m.phase_window(events, calib.replace("calib", "swing")) if with_swing else None
        Q1, Q2, j1, j2, knee = synth_leg(t, a, b, rng, swing=swing, **leg_kw)
        for role, Q in ((femur, Q1), (tibia, Q2)):
            g, f = imu(Q)
            g = g + np.radians(noise_dps) * rng.standard_normal(g.shape) + np.radians(bias_dps) * rng.standard_normal(3) / np.sqrt(3)
            if role == tibia and offset_ms:                                      # shank sampled late by offset
                g, f = shift(g, t, -offset_ms / 1000), shift(f, t, -offset_ms / 1000)
            gyro[role], acc[role] = g, f
        truth[leg] = (j1, j2, knee)
    gyro["pelvis"], acc["pelvis"] = np.zeros((len(t), 3)), np.tile([0, 0, m.G], (len(t), 1))
    return t, gyro, acc, np.ones(len(t), bool), events, truth


def run_synthetic(label, **kw):
    """Real ``knee_quality`` (the pre-check path) + refined fit on one synthetic session; one row per leg."""
    t, gyro, acc, valid, events, truth = synth_session(**kw)
    axes, knee, q, w = m.knee_quality(t, gyro, acc, valid, events, FS, min_other=m.GATE["min_hyperext_other"])
    rows = []
    for leg, (femur, tibia, calib) in m.LEGS.items():
        msk = m.phase_mask(events, t, calib, 1.0)
        f = fit(gyro[femur][msk], gyro[tibia][msk])
        j1t, j2t, _ = truth[leg]
        j1, j2 = axes[leg]
        correct = np.sign(j1 @ j1t) == np.sign(j2 @ j2t)                          # same relative sign as the truth
        rows.append(dict(case=label, leg=leg, rel_rms=q[leg]["rel_rms"], rel_rms_refined=f["rel_rms_refined"],
                         excitation=q[leg]["excitation_rad_s"],
                         j1_err=axis_err(j1, j1t), j2_err=axis_err(j2, j2t),
                         j1_err_ref=axis_err(f["j1_ref"], j1t), j2_err_ref=axis_err(f["j2_ref"], j2t),
                         hyper_chosen=q[leg]["hyperext_chosen"], hyper_other=q[leg]["hyperext_other"],
                         sign_window=q[leg]["sign_window"], sign_ok=bool(correct)))
    return rows


def part2():
    cases = [("a clean", {})]
    cases += [(f"b noise {s} dps + bias 2 dps", dict(noise_dps=s, bias_dps=2.0)) for s in (0.5, 1, 3, 10)]
    cases += [(f"c offset {o} ms", dict(offset_ms=o)) for o in (20, 40, 60, 90)]
    cases += [(f"c offset 60 ms, whole leg x{k}", dict(offset_ms=60, whole_deg=(30 * k, 15 * k, 15 * k)))
              for k in (0.5, 2)]
    cases += [("c whole leg x0.5 (no offset)", dict(whole_deg=(15, 7.5, 7.5)))]
    cases += [("d screw-home 10 deg", dict(screw_home_deg=10)),
              ("d tibial rotation 10 deg rms", dict(tibial_rot_deg=10)),
              *[(f"d soft tissue {s} deg rms", dict(soft_tissue_deg=s)) for s in (1, 2, 4)],
              ("d realistic: 1 dps, 2 deg tissue, 5 deg tib.rot", dict(noise_dps=1, bias_dps=2, soft_tissue_deg=2,
                                                                    tibial_rot_deg=5))]
    rows = [r for label, kw in cases for seed in (0, 1) for r in run_synthetic(label, seed=seed, **kw)]
    df = pd.DataFrame(rows)
    return df.groupby("case", sort=False).agg(
        rel_rms=("rel_rms", "mean"), rel_rms_refined=("rel_rms_refined", "mean"), excitation=("excitation", "mean"),
        j2_err=("j2_err", "mean"), j1_err=("j1_err", "mean"), j2_err_ref=("j2_err_ref", "mean"),
        hyper_chosen=("hyper_chosen", "mean"), hyper_other=("hyper_other", "mean"), sign_ok=("sign_ok", "mean"))


# =============================================================================
# Part 3: real data
# =============================================================================

def load_real(data_dir, stem, until_check=True):
    """Synchronised session. ``until_check``: only the data the recorder's pre-check saw (up to 1.5 s into 'check')."""
    raw = pd.read_csv(data_dir / f"{stem}.csv")
    events = pd.read_csv(data_dir / f"{stem}_events.csv")
    if until_check and "check" in set(events["phase"]):
        stop = pd.to_datetime(events.loc[events.phase == "check", "start"].iloc[0]) + pd.Timedelta(seconds=1.5)
        raw = raw[pd.to_datetime(raw["pc_timestamp"]) <= stop]
        events = events.iloc[:list(events.phase).index("check") + 1]
    table, _ = m.pre_exercise_check(raw, events, FS)
    raw_p, events_p = m.prepare_session(raw, events)
    clean, _ = m.check_integrity(raw_p, FS)
    t, gyro, acc, valid, sync = m.synchronise(clean, events_p, FS)
    return t, gyro, acc, valid, events_p, sync, table


def knee_rate(g1, g2, j1, j2, fs=FS):
    return np.abs(m.lowpass(m.lowpass(g1, fs, 15) @ j1 - m.lowpass(g2, fs, 15) @ j2, fs, 4))


def segment_report(name, t, g_f, g_t, out_dir, j_fixed=None):
    """rel_rms closed form / refined, residual plots, time-shift sweep, fast-samples-only. ``j_fixed``: also
    evaluate these (calibration) axes on the segment."""
    import matplotlib.pyplot as plt
    f = fit(g_f, g_t)
    g1, g2, mv = hinge_terms(g_f, g_t)
    res = dict(segment=name, n=int(mv.sum()), excitation=f["excitation"], rel_rms=f["rel_rms"],
               rel_rms_refined=f["rel_rms_refined"],
               j2_closed_vs_refined_deg=axis_err(f["j2"], f["j2_ref"]),
               j1_closed_vs_refined_deg=axis_err(f["j1"], f["j1_ref"]))
    if j_fixed is not None:
        res["rel_rms_calib_axes"] = rel_rms(g1[mv], g2[mv], *j_fixed)

    # where the residual comes from: sign, frequency, and off-axis high-frequency rotation of each sensor
    e, _ = residual(g1, g2, f["j1_ref"], f["j2_ref"])
    hp = lambda x: m.highpass(x, FS, 4.0, order=4)
    res["e_mean_over_rms"] = e[mv].mean() / np.sqrt(np.mean(e[mv] ** 2))
    res["e_power_above_4hz"] = np.mean(hp(e)[mv] ** 2) / np.mean(e[mv] ** 2)
    for k, (g, j) in (("femur", (g1, f["j1_ref"])), ("tibia", (g2, f["j2_ref"]))):
        res[f"offaxis_above_4hz_{k}_rad_s"] = np.sqrt(np.mean(hp(np.cross(g, j))[mv] ** 2) * 3)

    # fast samples: knee speed above 30 % of its peak (axes: refined, sign by the larger knee-rate range)
    j1, j2 = f["j1_ref"], f["j2_ref"]
    rates = {s: knee_rate(g_f, g_t, j1, s * j2) for s in (1, -1)}
    s = max(rates, key=lambda k: np.percentile(rates[k], 99))
    kr = rates[s]
    fast = mv & (kr > 0.3 * kr.max())
    res["n_fast"] = int(fast.sum())
    res["rel_rms_fast_closed"] = rel_rms(g1[fast], g2[fast], f["j1"], f["j2"])
    res["rel_rms_fast_refined"] = rel_rms(g1[fast], g2[fast], j1, j2)

    # time-shift sweep of the shank: closed form refitted, refined refitted (started from the unshifted solution)
    sweep = []
    for d in np.arange(-100, 101, 10):
        gt = shift(g_t, t, d / 1000)
        c1, c2, q = m.estimate_knee_axis(g_f, gt, FS)
        h1, h2, hm = hinge_terms(g_f, gt)
        r1, r2 = seel_refine(h1[hm], h2[hm], j1, j2, n_starts=2)
        sweep.append(dict(shift_ms=d, rel_rms=q["rel_rms"], rel_rms_refined=rel_rms(h1[hm], h2[hm], r1, r2)))
    sweep = pd.DataFrame(sweep)
    for col in ("rel_rms", "rel_rms_refined"):
        i = sweep[col].idxmin()
        res[f"sweep_min_{col}"], res[f"sweep_argmin_{col}_ms"] = sweep[col][i], sweep["shift_ms"][i]

    e, _ = residual(g1, g2, f["j1"], f["j2"])
    er, _ = residual(g1, g2, j1, j2)
    speed = np.linalg.norm(g2, axis=1)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
    tt = t - t[0]
    ax[0].plot(tt, np.where(mv, e, np.nan), lw=0.7, label="closed form (the check)")
    ax[0].plot(tt, np.where(mv, er, np.nan), lw=0.7, alpha=0.8, label="both axes refined")
    ax[0].plot(tt, kr, lw=0.8, color="0.3", label="|knee rate| (refined axes)")
    ax[0].set(xlabel="time in segment (s)", ylabel="rad/s", title=f"{name}: residual e(t)")
    ax[0].legend(fontsize=7)
    ax[1].scatter(speed[mv], e[mv], s=2, alpha=0.4, label="closed form")
    ax[1].scatter(speed[mv], er[mv], s=2, alpha=0.4, label="refined")
    ax[1].set(xlabel="|shank gyro| (rad/s)", ylabel="residual e (rad/s)", title="residual vs shank speed")
    ax[1].legend(fontsize=7, markerscale=4)
    ax[2].plot(sweep.shift_ms, sweep.rel_rms, "o-", label="closed form (refitted)")
    ax[2].plot(sweep.shift_ms, sweep.rel_rms_refined, "s-", label="refined (refitted)")
    ax[2].axhline(m.GATE["max_rel_rms"], color="r", ls="--", lw=0.8, label="gate")
    ax[2].set(xlabel="shank shift (ms, + = shank moved earlier)", ylabel="rel_rms", title="time-shift sweep")
    ax[2].legend(fontsize=7)
    fig.savefig(out_dir / f"{name}.png", dpi=110)
    plt.close(fig)
    return res, sweep, (f["j1"], f["j2"])


def sign_detail(t, gyro, acc, events, valid):
    """Knee angle with both signs on the calibration window (the pre-check's 'calibration + exercise' window):
    share below -10 deg and the 1st percentile, per leg."""
    axes, knee, q, w = m.knee_quality(t, gyro, acc, valid, events, FS, min_other=m.GATE["min_hyperext_other"])
    rows = []
    for leg, (femur, tibia, calib) in m.LEGS.items():
        j1, j2 = axes[leg]
        win, tw = w["win"], w["tw"]
        own = m.phase_mask(events, tw, calib, 1.0) | w["after_calib"]
        args = (gyro[femur][win], gyro[tibia][win], acc[femur][win], acc[tibia][win], j1)
        for s, label in ((1, "chosen"), (-1, "other")):
            a = m.knee_angle(*args, s * j2, w["ref"], FS)
            lo, hi = np.percentile(a[own], [1, 99])
            a = a if hi >= -lo else -a
            rows.append(dict(leg=leg, sign=label, window=q[leg]["sign_window"], share_below_m10=np.mean(a[own] < -10),
                             p1_deg=np.percentile(a[own], 1), p99_deg=np.percentile(a[own], 99)))
    return pd.DataFrame(rows)


def part3(out_dir):
    out = {}
    t, gyro, acc, valid, events, sync, table = load_real(*LATEST)
    out["latest_check"] = table
    out["latest_sync"] = sync
    rows, sweeps, calib_axes = [], {}, {}
    for leg, (femur, tibia, calib) in m.LEGS.items():
        msk = m.phase_mask(events, t, calib, 1.0) & valid
        r, sw, ax = segment_report(f"latest_{calib}", t[msk], gyro[femur][msk], gyro[tibia][msk], out_dir)
        rows.append(r)
        sweeps[r["segment"]] = sw
    out["latest_sign"] = sign_detail(t, gyro, acc, events, valid)

    t, gyro, acc, valid, events, sync, _ = load_real(*STS_SESSION, until_check=False)
    out["sts_sync"] = sync
    for leg, (femur, tibia, calib) in m.LEGS.items():
        msk = m.phase_mask(events, t, calib, 1.0) & valid
        r, sw, ax = segment_report(f"20261008_{calib}", t[msk], gyro[femur][msk], gyro[tibia][msk], out_dir)
        rows.append(r)
        sweeps[r["segment"]] = sw
        msk = m.phase_mask(events, t, "exercise", 1.0) & valid
        r, sw, _ = segment_report(f"20261008_sit_to_stand_{leg}", t[msk], gyro[femur][msk], gyro[tibia][msk],
                                  out_dir, j_fixed=ax)
        rows.append(r)
        sweeps[r["segment"]] = sw
    out["segments"] = pd.DataFrame(rows).set_index("segment")
    out["sweeps"] = pd.concat(sweeps, names=["segment"]).reset_index(level=1, drop=True)
    return out


# =============================================================================
# Follow-up step 2: shank synchronisation methods on every recording with jumps
# =============================================================================

def sessions_with_jumps():
    out = []
    for ev in sorted((ROOT / "data").rglob("*_events.csv")):
        if "sync_start" in set(pd.read_csv(ev)["phase"]):
            out.append((ev.parent, ev.name[: -len("_events.csv")]))
    return out


def _jump_corr(t, acc, events, ref_role="pelvis", margin_s=1.5):
    """Normalised zero-lag correlation of every sensor's jump signal with the reference, after synchronisation."""
    a, b = m.phase_window(events, "sync_start")
    grid = np.arange(max(a - margin_s, t[0]), min(b + margin_s, t[-1]), 1 / FS)
    sig = {r: m.jump_signal(t, np.linalg.norm(x, axis=1), grid) for r, x in acc.items()}
    z = lambda x: (x - x.mean()) / x.std()
    return {r: float(np.mean(z(sig[ref_role]) * z(s))) for r, s in sig.items()}


def _delay_vs_thigh(t, x_f, x_t, events, fs=FS, smooth=4.0, margin_s=1.5):
    """Shank delay behind the thigh (ms) from the sync_start jumps, thigh as the reference: positive = shank late."""
    from scipy.ndimage import gaussian_filter1d
    a, b = m.phase_window(events, "sync_start")
    s = (t >= a - margin_s) & (t <= b + margin_s)
    f = lambda x: gaussian_filter1d(np.abs(x[s] - np.median(x[s])), smooth) if smooth else np.abs(x[s] - np.median(x[s]))
    return 1000 * m.xcorr_delay(f(x_f), f(x_t), fs)[0]


def sync_methods():
    """Per recording and method: applied shank delay (vs pelvis and vs thigh), rel_rms R/L, shank jump correlation.
    Plus, on the "thigh"-synchronised data, the shank-vs-thigh delay that different jump signals would give."""
    rows, causes = [], []
    for data_dir, stem in sessions_with_jumps():
        raw, events, meta = m.load_session(data_dir, stem)
        clean, _ = m.check_integrity(raw, FS)
        n_range = clean.groupby("role").size().sub(raw.groupby("role").size()).abs()
        for method in ("jump", "thigh", "hinge"):
            t, gyro, acc, valid, sync = m.synchronise(clean, events, FS, shank_sync=method)
            q = m.knee_quality(t, gyro, acc, valid, events, FS)[2]
            corr = _jump_corr(t, acc, events)
            delay = sync["applied_delay_ms"] if "applied_delay_ms" in sync else sync["sync_start_delay_ms"]
            row = dict(session=stem[8:23], method=method)
            for leg, (femur, tibia, _) in m.LEGS.items():
                row[f"shank_vs_pelvis_ms_{leg}"] = delay[tibia]
                row[f"shank_vs_thigh_ms_{leg}"] = delay[tibia] - delay[femur]
                row[f"rel_rms_{leg}"] = q[leg]["rel_rms"]
                row[f"jump_corr_shank_{leg}"] = corr[tibia]
            rows.append(row)
            if method != "thigh":
                continue
            # cause: shank delay behind the thigh (positive = late) from other jump signals, on thigh-synced data
            a, b = m.phase_window(events, "sync_start")
            jw = (t >= a - 1.5) & (t <= b + 1.5)
            for leg, (femur, tibia, _) in m.LEGS.items():
                na = {r: np.linalg.norm(acc[r], axis=1) for r in (femur, tibia)}
                ng = {r: np.linalg.norm(gyro[r], axis=1) for r in (femur, tibia)}
                causes.append(dict(
                    session=stem[8:23], leg=leg,
                    acc_smoothed_ms=_delay_vs_thigh(t, na[femur], na[tibia], events),
                    acc_raw_ms=_delay_vs_thigh(t, na[femur], na[tibia], events, smooth=0),
                    acc_smoothed_x3_ms=_delay_vs_thigh(t, na[femur], na[tibia], events, smooth=12),
                    gyro_norm_ms=_delay_vs_thigh(t, ng[femur], ng[tibia], events),
                    max_acc_g_thigh=na[femur][jw].max() / m.G, max_acc_g_shank=na[tibia][jw].max() / m.G,
                    dropped_frames_shank=int(n_range.get(tibia, 0))))
    rows = pd.DataFrame(rows).set_index(["session", "method"])
    return rows, pd.DataFrame(causes).set_index(["session", "leg"])


def plot_jumps(out_dir):
    """|acc| of pelvis, thigh and shank around the landings of sync_start ("thigh" sync): the signal shapes."""
    import matplotlib.pyplot as plt
    data_dir, stem = LATEST
    raw, events, _ = m.load_session(data_dir, stem)
    clean, _ = m.check_integrity(raw, FS)
    t, gyro, acc, valid, _ = m.synchronise(clean, events, FS, shank_sync="thigh")
    a, b = m.phase_window(events, "sync_start")
    s = (t >= a) & (t <= b)
    fig, ax = plt.subplots(2, 1, figsize=(14, 6), constrained_layout=True)
    for r in ("pelvis", "femur_R", "tibia_R"):
        x = np.linalg.norm(acc[r], axis=1) / m.G
        ax[0].plot(t[s], x[s], lw=0.8, label=r)
        ax[1].plot(t[s], m.jump_signal(t, x * m.G, t)[s] / m.G, lw=0.8, label=r)
    ax[0].set(ylabel="|acc| (g)", title=f"{stem}: sync_start, shank with the thigh's delay (no shank shift)")
    ax[1].set(ylabel="jump signal (g)", xlabel="time (s)", title="jump signal used for the cross-correlation "
              "(|acc| - median, Gaussian sigma 4 samples)")
    for x in ax:
        x.legend(fontsize=8)
    fig.savefig(out_dir / "sync_jumps_latest.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data/diag_hinge")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--part", default="diagnosis", choices=["diagnosis", "sync", "sign", "sts", "joint"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    if args.part != "diagnosis":
        return FOLLOW_UP[args.part](args.out)
    if not args.skip_synthetic:
        syn = part2()
        print("PART 2: synthetic hinge (mean of 2 seeds x 2 legs)\n", syn.round(3).to_string(), "\n")
        syn.to_csv(args.out / "synthetic.csv")
    real = part3(args.out)
    print("PART 3: pre-check replay of the latest calibration\n", real["latest_check"].to_string(), "\n")
    print("sync (latest)\n", real["latest_sync"].round(2).to_string(), "\n")
    print("sync (20261008)\n", real["sts_sync"].round(2).to_string(), "\n")
    print("sign margin detail (latest)\n", real["latest_sign"].round(3).to_string(), "\n")
    print("segments\n", real["segments"].round(3).T.to_string(), "\n")
    real["segments"].to_csv(args.out / "segments.csv")
    real["sweeps"].to_csv(args.out / "shift_sweep.csv")
    print(f"PNGs and CSVs in {args.out}")



def _run_sync(out_dir):
    rows, causes = sync_methods()
    plot_jumps(out_dir)
    print("STEP 2: shank sync methods (delays in ms; shank_vs_thigh positive = shank shifted later than its thigh)\n",
          rows.round(3).to_string(), "\n")
    print("shank delay behind the thigh (ms) from different jump signals, on thigh-synchronised data\n",
          causes.round(2).to_string())
    rows.to_csv(out_dir / "sync_methods.csv")
    causes.to_csv(out_dir / "sync_causes.csv")


def sign_with_swing():
    """Sign margin of the pre-check on synthetic sessions with and without the straight-leg swing phase, for a
    calibration with a nearly still thigh (knee bends, as in the real failures) and one with large leg swings."""
    noisy = dict(noise_dps=1, bias_dps=2, soft_tissue_deg=2, tibial_rot_deg=5)
    calibs = {"knee bends, still thigh": dict(whole_deg=(4, 3, 3)), "knee bends + leg swings": {}}
    rows = []
    for name, kw in calibs.items():
        for swing in (False, True):
            for clean_kw, noise in (({}, "clean"), (noisy, "realistic noise")):
                for seed in (0, 1, 2):
                    for r in run_synthetic(name, seed=seed, with_swing=swing, **kw, **clean_kw):
                        rows.append(dict(calibration=name, swing_phase=swing, data=noise, leg=r["leg"],
                                         hyper_chosen=r["hyper_chosen"], hyper_other=r["hyper_other"],
                                         window=r["sign_window"], sign_ok=r["sign_ok"]))
    df = pd.DataFrame(rows)
    gate = (df.hyper_chosen <= m.GATE["max_hyperext_chosen"]) & (df.hyper_other >= m.GATE["min_hyperext_other"])
    return df.assign(margin_pass=gate).groupby(["calibration", "swing_phase", "data"]).agg(
        hyper_chosen=("hyper_chosen", "mean"), hyper_other=("hyper_other", "mean"),
        other_min=("hyper_other", "min"), margin_pass=("margin_pass", "mean"), sign_ok=("sign_ok", "mean"),
        window=("window", "first"), n=("leg", "size"))


def _run_sign(out_dir):
    df = sign_with_swing()
    print("STEP 3: knee sign margin on synthetic pre-check sessions (3 seeds x 2 legs; gate: chosen <= "
          f"{m.GATE['max_hyperext_chosen']}, other >= {m.GATE['min_hyperext_other']})\n", df.round(3).to_string())
    df.to_csv(out_dir / "sign_swing.csv")


def sts_reps_fit(shank_sync="jump"):
    """Hinge fit of 20261008 on the detected sit-to-stand repetitions only (``find_sit_stand_reps`` on the mean knee
    angle of the ``exercise`` phase, as for BILATERAL exercises): calibration axes and axes fitted on the reps."""
    raw, events, _ = m.load_session(*STS_SESSION)
    clean, _ = m.check_integrity(raw, FS)
    t, gyro, acc, valid, _ = m.synchronise(clean, events, FS, shank_sync=shank_sync)
    axes, knee, q, w = m.knee_quality(t, gyro, acc, valid, events, FS)
    tw, win = w["tw"], w["win"]
    a, b = m.phase_window(events, "exercise", 1.0)
    lo, hi = np.searchsorted(tw, [a, b])
    reps = lo + m.find_sit_stand_reps(0.5 * (knee["R"] + knee["L"])[lo:hi], FS)
    in_rep = np.zeros(len(tw), bool)
    for r in reps:
        in_rep[r[0]:r[4] + 1] = True
    ex = np.zeros(len(tw), bool)
    ex[lo:hi] = True
    peak_g = {r: np.linalg.norm(acc[r][win], axis=1) / m.G for r in acc}
    rows = []
    for leg, (femur, tibia, calib) in m.LEGS.items():
        g_f, g_t = gyro[femur][win], gyro[tibia][win]
        j1c, j2c = axes[leg]
        for name, mask in (("whole exercise phase", ex), ("repetitions only", in_rep), ("exercise outside reps", ex & ~in_rep)):
            g1, g2, mv = hinge_terms(g_f, g_t)
            mv &= mask
            j1, j2, qq = m.estimate_knee_axis(g_f[mask], g_t[mask], FS)
            rows.append(dict(leg=leg, window=name, seconds=mask.sum() / FS, calib_rel_rms=q[leg]["rel_rms"],
                             rel_rms_calib_axes=rel_rms(g1[mv], g2[mv], j1c, j2c),
                             rel_rms_own_axes=qq["rel_rms"], excitation_own=qq["excitation_rad_s"],
                             own_vs_calib_j1_deg=axis_err(j1, j1c), own_vs_calib_j2_deg=axis_err(j2, j2c),
                             max_acc_g_shank=peak_g[tibia][mask].max()))
    info = dict(n_reps=len(reps), rep_s=np.round((reps[:, 4] - reps[:, 0]) / FS, 1).tolist(),
                exercise_s=round(b - a, 1), knee_rate_peak_dps=float(np.degrees(np.abs(np.gradient(
                    m.lowpass(0.5 * (knee["R"] + knee["L"]), FS, 4)) * FS)[ex].max())))
    return pd.DataFrame(rows).set_index(["leg", "window"]), info


def _run_sts(out_dir):
    for method in ("jump", "thigh"):
        df, info = sts_reps_fit(method)
        print(f"STEP 4: 20261008 sit-to-stand, shank_sync={method!r}: {info}\n", df.round(3).to_string(), "\n")
        df.to_csv(out_dir / f"sts_reps_{method}.csv")


def joint_synthetic():
    """Closed form vs joint optimisation through ``knee_quality`` on synthetic sessions: rel_rms, axis errors and the
    knee angle error against the true knee angle in the calibration phases."""
    cases = {"clean": {}, "realistic noise": dict(noise_dps=1, bias_dps=2, soft_tissue_deg=2, tibial_rot_deg=5),
             "shank 60 ms late": dict(offset_ms=60),
             "still thigh + realistic noise": dict(whole_deg=(4, 3, 3), noise_dps=1, bias_dps=2, soft_tissue_deg=2,
                                                   tibial_rot_deg=5)}
    rows = []
    for name, kw in cases.items():
        for seed in (0, 1):
            t, gyro, acc, valid, events, truth = synth_session(seed=seed, **kw)
            for method in ("closed", "joint"):
                axes, knee, q, w = m.knee_quality(t, gyro, acc, valid, events, FS, axis_method=method)
                for leg, (femur, tibia, calib) in m.LEGS.items():
                    j1t, j2t, true_knee = truth[leg]
                    c = m.phase_mask(events, w["tw"], calib, 1.0)
                    err = knee[leg][c] - true_knee[w["win"]][c]
                    rows.append(dict(case=name, method=method, rel_rms=q[leg]["rel_rms"],
                                     j1_err_deg=axis_err(axes[leg][0], j1t), j2_err_deg=axis_err(axes[leg][1], j2t),
                                     knee_rms_err_deg=np.sqrt(np.mean((err - err.mean()) ** 2))))
    return pd.DataFrame(rows).groupby(["case", "method"], sort=False).mean()


def joint_real():
    """Closed form vs joint optimisation on real sessions: rel_rms, axis difference, and the knee angle RMS difference
    curve by curve (every flexion peak >= 30 deg outside the sync and standing phases, windows from ``rep_cycles``)."""
    sessions = [STS_SESSION, LATEST, (ROOT / "data/raw", "session_20261011_155249_subject01")]
    summary, curves = [], []
    for data_dir, stem in sessions:
        raw, events, _ = m.load_session(data_dir, stem)
        clean, _ = m.check_integrity(raw, FS)
        t, gyro, acc, valid, _ = m.synchronise(clean, events, FS)
        res = {meth: m.knee_quality(t, gyro, acc, valid, events, FS, axis_method=meth) for meth in ("closed", "joint")}
        tw = res["closed"][3]["tw"]
        for leg in m.LEGS:
            (c1, c2), (o1, o2) = res["closed"][0][leg], res["joint"][0][leg]
            kc, kj = res["closed"][1][leg], res["joint"][1][leg]
            summary.append(dict(session=stem[8:23], leg=leg, rel_rms_closed=res["closed"][2][leg]["rel_rms"],
                                rel_rms_joint=res["joint"][2][leg]["rel_rms"], j1_diff_deg=axis_err(c1, o1),
                                j2_diff_deg=axis_err(c2, o2),
                                same_sign=bool(np.sign(c1 @ o1) == np.sign(c2 @ o2)),
                                knee_rms_diff_all_deg=np.sqrt(np.mean((kc - kj) ** 2))))
            for phase in events["phase"]:
                if phase.startswith(("sync", "static_pose", "check")):
                    continue
                lo, hi = np.searchsorted(tw, m.phase_window(events, phase, 1.0))
                if hi - lo < 2 * FS:
                    continue
                peaks = lo + m.find_peaks_deg(kc[lo:hi], FS)
                for a, pk, b in m.rep_cycles(kc, peaks, lo, hi - 1):
                    d = kc[a:b + 1] - kj[a:b + 1]
                    curves.append(dict(session=stem[8:23], leg=leg, phase=phase, rms_diff_deg=np.sqrt(np.mean(d ** 2)),
                                       peak_diff_deg=kc[a:b + 1].max() - kj[a:b + 1].max()))
    curves = pd.DataFrame(curves)
    per_phase = curves.groupby(["session", "leg", "phase"]).agg(
        curves=("rms_diff_deg", "size"), rms_diff_median=("rms_diff_deg", "median"),
        rms_diff_max=("rms_diff_deg", "max"), peak_diff_median=("peak_diff_deg", "median"))
    return pd.DataFrame(summary).set_index(["session", "leg"]), per_phase, curves


def _run_joint(out_dir):
    syn = joint_synthetic()
    print("STEP 5: synthetic (mean of 2 seeds x 2 legs)\n", syn.round(3).to_string(), "\n")
    summary, per_phase, curves = joint_real()
    print("real sessions\n", summary.round(3).to_string(), "\n")
    print("knee angle difference closed - joint, curve by curve (deg)\n", per_phase.round(2).to_string())
    syn.to_csv(out_dir / "joint_synthetic.csv")
    summary.to_csv(out_dir / "joint_real.csv")
    curves.to_csv(out_dir / "joint_curves.csv", index=False)


FOLLOW_UP = {"sync": _run_sync, "sign": _run_sign, "sts": _run_sts, "joint": _run_joint}


if __name__ == "__main__":
    main()
