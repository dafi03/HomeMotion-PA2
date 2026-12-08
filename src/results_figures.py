"""
results_figures.py
==================
Read-only summary of the measurement-day results for notebook 03_Results: every table and figure is built from the
CSV files that notebook 02c saved in ``data/analysis/`` (no analysis, no recomputation beyond counting, means and
medians of saved values). Figures are shown and saved as thesis PDFs (15 cm wide, DejaVu Sans, >= 8 pt, fonts
embedded) with a suggested caption.

Colours, the same in every figure: right = blue, left = orange; IMU = solid line / filled marker, Vicon = dashed line /
open marker; normal blocks = grey, fault blocks = red; subject 1 = circle, subject 2 = square; marked data = x.
"""
from pathlib import Path

import numpy as np
import pandas as pd

R_COL, L_COL = "#2a78d6", "#eb6834"
LEG_COL = {"R": R_COL, "L": L_COL}
NORMAL_COL, FAULT_COL = "0.55", "#d62728"
SUBJ_MARK = {"subject01": "o", "subject02": "s"}
SUBJ_NAME = {"subject01": "subject 1", "subject02": "subject 2"}
SUBJ_SHORT = {"subject01": "P1", "subject02": "P2"}   # names used in the thesis text
MARKED_MARK = "x"
CM = 1 / 2.54
WIDTH_IN = 15 * CM
PT = 8


def style():
    """matplotlib settings for the thesis PDFs."""
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": PT, "axes.titlesize": PT, "axes.labelsize": PT,
                         "xtick.labelsize": PT, "ytick.labelsize": PT, "legend.fontsize": PT, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 110})


def subject_of(stem):
    return "subject0" + stem.rsplit("subject0", 1)[-1]


# ----------------------------------------------------------------------------- loading

def load(analysis_dir, stems):
    """All CSVs used, per subject: {subject: {name: DataFrame}} and the pooled tables."""
    a = Path(analysis_dir)
    out = {}
    for stem in stems:
        d, v = a / stem, a / stem / "vicon"
        read = lambda p, **kw: pd.read_csv(p, **kw) if Path(p).exists() else pd.DataFrame()
        out[subject_of(stem)] = dict(
            stem=stem,
            blocks=read(d / "blocks.csv", index_col=0),
            table=read(d / "table_hip_rezeroed.csv", index_col=0) if (d / "table_hip_rezeroed.csv").exists()
            else read(d / "table.csv", index_col=0),
            deviations=read(d / "deviations_per_block.csv", index_col=0),
            samples=read(d / "samples_per_sensor.csv", index_col=0),
            calibration=read(d / "calibration.csv"),
            settings=read(d / "settings.csv"),
            sync_sets=read(d / "sync_sets.csv", index_col=0),
            sync_note=(d / "sync_note.txt").read_text().strip() if (d / "sync_note.txt").exists() else "",
            hip_validity=read(d / "hip_validity.csv"),
            pose_windows=read(d / "pose_windows.csv", index_col=0),
            comparison=read(d / "comparison.csv"),
            alignment=read(v / "alignment.csv", index_col=0),
            curves=read(v / "curves.csv", index_col=0),
            rep_pairs=read(v / "rep_pairs.csv", keep_default_na=False, na_values=[""]),
            curves_zeroed=read(v / "curves_zeroed.csv"),
            symmetry=read(v / "symmetry.csv", index_col=0),
            si_change=read(v / "si_change.csv"),
            fault=read(v / "fault.csv", keep_default_na=False, na_values=[""]),
            valgus=read(v / "valgus.csv", index_col=0),
            valgus_reps=read(v / "valgus_reps.csv"),
            pelvis=read(v / "pelvis_frontal_sign.csv", index_col=0),
        )
    pooled = a / "across_recordings" / "vicon_pooled_bland_altman_as_analysed.csv"
    out["_pooled"] = pd.read_csv(pooled, index_col=[0, 1]) if pooled.exists() else pd.DataFrame()
    return out


def subjects(D):
    return [s for s in D if not s.startswith("_")]


def flagged_hips(D, s):
    """{(block, leg)} of the hip blocks flagged as not valid (hip_validity.csv)."""
    hv = D[s]["hip_validity"]
    return set(map(tuple, hv.loc[~hv["valid"].astype(bool), ["block", "leg"]].itertuples(index=False))) if len(hv) else set()


# ----------------------------------------------------------------------------- section 0

def sessions_table(D):
    """One row per subject: recording, blocks, reps per block, data quality."""
    rows = []
    for s in subjects(D):
        d = D[s]
        dev, smp, cal = d["deviations"], d["samples"], d["calibration"].set_index("check")
        reps = d["table"]["n_reps_R"].astype(int).tolist()
        sw = dev[["knee_swing_R", "knee_swing_L"]]
        rel = cal.loc["knee hinge fit rel_rms", ["R", "L"]].tolist() if "knee hinge fit rel_rms" in cal.index else ["", ""]
        rows.append({"subject": SUBJ_NAME[s], "recording": d["stem"][8:23], "blocks": len(d["blocks"]),
                     "reps per block": " ".join(map(str, reps)),
                     "sampling rate (Hz)": f"{smp['eff_rate_hz'].min():.1f}-{smp['eff_rate_hz'].max():.1f}",
                     "gaps": int(smp["gaps"].sum()), "max gap (ms)": smp["max_gap_ms"].max(),
                     "knee hinge rel_rms R / L": f"{rel[0]} / {rel[1]}",
                     "knee swing R": f"{sw['knee_swing_R'].min():.2f}-{sw['knee_swing_R'].max():.2f}",
                     "knee swing L": f"{sw['knee_swing_L'].min():.2f}-{sw['knee_swing_L'].max():.2f}",
                     "sync": d["sync_note"]})
    return pd.DataFrame(rows).set_index("subject").T


def settings_table(D):
    """Settings that differ from the 02c defaults (settings.csv of each recording)."""
    cols = {}
    for s in subjects(D):
        st = D[s]["settings"]
        if len(st):
            st = st.set_index("setting")
            cols[SUBJ_NAME[s]] = st["value"]
            default = st["default"]
    if not cols:
        return pd.DataFrame()
    t = pd.DataFrame(cols)
    none = {"HIP_REZERO": "None (hub: True)"}
    t.insert(0, "default (144421)", [d if isinstance(d, str) and d else none.get(k, "None (off)")
                                     for k, d in default.items()])
    return t


# ----------------------------------------------------------------------------- section 1

def _ba(p):
    d = (p["imu"] - p["vicon"]).dropna()
    return len(d), d.mean(), d.std(), d.mean() - 1.96 * d.std(), d.mean() + 1.96 * d.std()


def accuracy_table(D):
    """Per subject, joint (knee / hip flexion) and leg: curve agreement (median over the valid blocks of r and RMSE with
    the offset removed, curves.csv) and Bland-Altman of peak and ROM per rep (rep_pairs.csv, without the flagged hip
    blocks; marked cells shown and noted)."""
    rows = []
    for s in subjects(D):
        d = D[s]
        bad = flagged_hips(D, s)
        c = d["curves"][d["curves"]["hips"] == "as analysed"]
        p = d["rep_pairs"]
        for joint, (cj, mpeak, mrom) in {"knee flexion": ("knee_flex", "knee_peak_deg", "knee_rom_deg"),
                                         "hip flexion": ("hip_flex", "hip_peak_deg", "hip_rom_deg")}.items():
            for leg in ("R", "L"):
                cc = c[(c["joint"] == cj) & (c["leg"] == leg)]
                if joint.startswith("hip"):
                    cc = cc[[(b, leg) not in bad for b in cc["block"]]]
                pp = p[(p["leg"] == leg) & p["hip_valid"].astype(bool)]
                n, bp, _, lp, hp = _ba(pp[pp["metric"] == mpeak])
                _, br, _, lr, hr = _ba(pp[pp["metric"] == mrom])
                marked = p[(p["leg"] == leg) & (p["metric"] == mpeak)]["marked"].fillna("").iloc[0] if len(p) else ""
                rows.append({"subject": SUBJ_NAME[s], "joint": joint, "leg": leg, "reps": n,
                             "curve r": cc["r"].median(), "curve RMSE (deg)": cc["rmse_no_offset_deg"].median(),
                             "peak bias (deg)": bp, "peak LoA": f"{lp:.1f} to {hp:.1f}",
                             "ROM bias (deg)": br, "ROM LoA": f"{lr:.1f} to {hr:.1f}",
                             "note": "marked: " + marked if marked else
                             (f"{len([b for b in bad if b[1] == leg])} flagged block(s) left out" if joint.startswith("hip")
                              and any(b[1] == leg for b in bad) else "")})
    return pd.DataFrame(rows).set_index(["subject", "joint", "leg"])


def figure_bland_altman(D, out_dir):
    """Bland-Altman of knee ROM and hip ROM per rep, one row per subject (2x2): bias and limits per subject and leg,
    as in ``accuracy_table`` (flagged hip blocks left out and drawn as x; subject 1's right knee is marked in the
    table footnote but kept, as in the table). The bias of each leg (deg) is written in the panel title."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    S = subjects(D)
    fig, axes = plt.subplots(len(S), 2, figsize=(WIDTH_IN, 5.6 * CM * len(S)), constrained_layout=True,
                             sharex="col", sharey="col", squeeze=False)
    for i, s in enumerate(S):
        for k, (metric, joint) in enumerate((("knee_rom_deg", "knee ROM"), ("hip_rom_deg", "hip ROM"))):
            ax = axes[i, k]
            p = D[s]["rep_pairs"]
            p = p[p["metric"] == metric]
            text = []
            for leg in ("R", "L"):
                q = p[p["leg"] == leg]
                bad = ~q["hip_valid"].astype(bool)
                m, dif = (q["imu"] + q["vicon"]) / 2, q["imu"] - q["vicon"]
                ax.scatter(m[~bad], dif[~bad], s=10, marker=SUBJ_MARK[s], color=LEG_COL[leg], alpha=0.7, lw=0)
                if bad.any():
                    ax.scatter(m[bad], dif[bad], s=14, marker=MARKED_MARK, color=LEG_COL[leg], lw=0.8)
                v = dif[~bad].dropna()
                bias, sd = v.mean(), v.std()
                for y, ls in ((bias, "-"), (bias - 1.96 * sd, "--"), (bias + 1.96 * sd, "--")):
                    ax.axhline(y, color=LEG_COL[leg], ls=ls, lw=0.9)
                text.append(f"{leg} {bias:+.1f}")
            ax.axhline(0, color="0.6", lw=0.6)
            ax.set(title=f"{SUBJ_SHORT[s]}, {joint} (bias {', '.join(text)})", ylabel="IMU - Vicon (deg)" if k == 0 else None,
                   xlabel="mean of IMU and Vicon (deg)" if i == len(S) - 1 else None)
    h = [Line2D([], [], marker="o", ls="", color=R_COL, label="right"),
         Line2D([], [], marker="o", ls="", color=L_COL, label="left"),
         Line2D([], [], ls="-", color="0.3", label="bias"), Line2D([], [], ls="--", color="0.3", label="95 % limits"),
         Line2D([], [], marker=MARKED_MARK, ls="", color="0.2", label="hip block flagged (left out)")]
    fig.legend(handles=h, frameon=False, loc="outside lower center", ncol=len(h), fontsize=PT - 1)
    return _finish(fig, out_dir, "fig1_bland_altman")


def figure_example_curves(D, s, block, out_dir):
    """IMU vs Vicon curves of one block: knee and hip flexion, R and L (2x2)."""
    import matplotlib.pyplot as plt
    c = D[s]["curves_zeroed"]
    c = c[c["block"] == block]
    bad = flagged_hips(D, s)
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 9 * CM), sharex=True, sharey=True,
                             constrained_layout=True)
    for i, (joint, name) in enumerate((("knee_flex", "knee flexion"), ("hip_flex", "hip flexion"))):
        for k, leg in enumerate(("R", "L")):
            ax = axes[i, k]
            ax.plot(c["t_s"] - c["t_s"].iloc[0], c[f"imu_{joint}_{leg}"], color=LEG_COL[leg], lw=1.2, label="IMU")
            ax.plot(c["t_s"] - c["t_s"].iloc[0], c[f"vicon_{joint}_{leg}"], color=LEG_COL[leg], lw=1.2, ls="--",
                    label="Vicon")
            note = " (flagged)" if joint == "hip_flex" and (block, leg) in bad else ""
            ax.set(title=f"{name} {leg}{note}", ylabel="deg" if k == 0 else None,
                   xlabel="time in the block (s)" if i == 1 else None)
    axes[0, 0].legend(frameon=False)
    return _finish(fig, out_dir, "fig2_example_curves")


# ----------------------------------------------------------------------------- section 2

def figure_symmetry(D, out_dir):
    """SI per block from IMU and Vicon: rows = subjects, columns = knee ROM SI / hip ROM SI."""
    import matplotlib.pyplot as plt
    subs = subjects(D)
    fig, axes = plt.subplots(len(subs), 2, figsize=(WIDTH_IN, 4.5 * CM * len(subs) + 1.5 * CM), sharex=True,
                             constrained_layout=True)
    for i, s in enumerate(subs):
        sy = D[s]["symmetry"]
        bad = {b for b, _ in flagged_hips(D, s)}
        for k, (metric, name) in enumerate((("knee_rom_deg", "knee ROM SI"), ("hip_rom_deg", "hip ROM SI"))):
            ax = axes[i, k]
            g = sy[sy["metric"] == metric].sort_values("block")
            x = g["block"].to_numpy()
            col = [NORMAL_COL if lab == "normal" else FAULT_COL for lab in g["label"]]
            ax.plot(x, g["SI_imu"], color="0.3", lw=0.6, zorder=1)
            ax.plot(x, g["SI_vicon"], color="0.3", lw=0.6, ls="--", zorder=1)
            ax.scatter(x, g["SI_imu"], c=col, marker=SUBJ_MARK[s], s=22, zorder=2, label="IMU")
            ax.scatter(x, g["SI_vicon"], facecolors="none", edgecolors=col, marker=SUBJ_MARK[s], s=22, zorder=2,
                       label="Vicon")
            if metric.startswith("hip"):                 # flagged hip blocks: hip SI left out, marked on the zero line
                for b in bad:
                    ax.scatter([b], [0], marker=MARKED_MARK, color="k", s=30, zorder=3)
            ax.axhline(0, color="0.6", lw=0.6)
            nv = metric.startswith("hip") and "validated" in sy and (sy.loc[sy["metric"] == metric, "validated"]
                                                                     .fillna("") != "").any()
            ax.set(title=f"{SUBJ_NAME[s]}: {name}" + (" (not validated)" if nv else ""),
                   ylabel="SI (%)" if k == 0 else None)
            ax.set_xticks(x, [f"{b}" for b in x])
    for ax in axes[-1]:
        ax.set_xlabel("block")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="-", color="0.3", label="IMU (filled)"),
         Line2D([], [], marker="o", ls="--", color="0.3", mfc="none", label="Vicon (open)"),
         Line2D([], [], marker="o", ls="", color=NORMAL_COL, label="normal block"),
         Line2D([], [], marker="o", ls="", color=FAULT_COL, label="fault block"),
         Line2D([], [], marker=MARKED_MARK, ls="", color="k", label="hip SI left out (flagged block)")]
    fig.legend(handles=h, loc="outside lower center", ncol=5, frameon=False)
    return _finish(fig, out_dir, "fig3_symmetry")


def hip_si_worst(D, s, metric="hip_rom_deg", n=3):
    """Hip SI of IMU and Vicon over the blocks whose hips are not flagged: ranges and the n blocks with the largest
    |IMU - Vicon| (block, SI IMU, SI Vicon)."""
    sy = D[s]["symmetry"]
    g = sy[sy["metric"] == metric].dropna(subset=["SI_imu", "SI_vicon"])
    worst = g.reindex(g["difference_pp"].abs().sort_values(ascending=False).index).head(n)
    return dict(imu=(g["SI_imu"].min(), g["SI_imu"].max()), vicon=(g["SI_vicon"].min(), g["SI_vicon"].max()),
                n=len(g), same_sign=int((np.sign(g["SI_imu"]) == np.sign(g["SI_vicon"])).sum()),
                worst=list(worst[["block", "SI_imu", "SI_vicon"]].itertuples(index=False, name=None)))


def si_change_table(D):
    """Per subject and SI metric: fault SI - normal SI from IMU and Vicon, same direction (n of 7), median |difference|."""
    rows = []
    for s in subjects(D):
        si = D[s]["si_change"]
        for m, name in (("SI knee_peak_deg", "knee peak SI"), ("SI knee_rom_deg", "knee ROM SI"),
                        ("SI hip_peak_deg", "hip peak SI"), ("SI hip_rom_deg", "hip ROM SI")):
            g0 = si[si["quantity"] == m]
            g = g0.dropna(subset=["change_imu", "change_vicon"])
            left = int((g0.get("excluded", pd.Series("", index=g0.index)).fillna("") != "").sum())
            rows.append({"subject": SUBJ_NAME[s], "metric": name, "fault blocks": len(g),
                         "same direction": int(g["same_direction"].astype(bool).sum()) if len(g) else "n/a",
                         "median |IMU - Vicon| (points)": fmt(g["difference_pp"].abs().median()) if len(g) else "n/a",
                         "left out": f"{left} of {len(g0)} (normal block with a flagged hip)" if left else ""})
    return pd.DataFrame(rows).set_index(["subject", "metric"])


# ----------------------------------------------------------------------------- section 3

def fault_table(D):
    """Fault x expected site (validated rows only): IMU and Vicon difference per subject, same direction, beyond noise
    in both; the not-validated hip adduction / rotation rows are counted in a footnote."""
    parts, notval = {}, {}
    for s in subjects(D):
        f = D[s]["fault"]
        v = f[f["verdict"].fillna("") == ""] if "verdict" in f else f
        notval[s] = len(f) - len(v)
        t = v.set_index(["fault", "quantity"])
        parts[SUBJ_NAME[s]] = pd.DataFrame({"IMU": t["diff_imu"], "Vicon": t["diff_vicon"],
                                            "same dir.": t["same_direction"].map({True: "yes", False: "no"}),
                                            "both beyond noise": t["both_beyond_noise"].map({True: "yes", False: "no"})})
    return pd.concat(parts, axis=1), notval


def figure_faults(D, out_dir):
    """IMU difference vs Vicon difference (fault - normal) per validated expected site and subject."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 7.5 * CM), constrained_layout=True)
    lim = 0
    for s in subjects(D):
        f = D[s]["fault"]
        v = f[f["verdict"].fillna("") == ""] if "verdict" in f else f
        both = v["both_beyond_noise"].astype(bool)
        ax.scatter(v.loc[both, "diff_vicon"], v.loc[both, "diff_imu"], marker=SUBJ_MARK[s], color=FAULT_COL, s=28,
                   label=f"{SUBJ_NAME[s]}, beyond noise in both")
        ax.scatter(v.loc[~both, "diff_vicon"], v.loc[~both, "diff_imu"], marker=SUBJ_MARK[s], facecolors="none",
                   edgecolors=FAULT_COL, s=28, label=f"{SUBJ_NAME[s]}, not in both")
        lim = max(lim, np.nanmax(np.abs(v[["diff_vicon", "diff_imu"]].to_numpy(float))))
    lim *= 1.1
    ax.plot([-lim, lim], [-lim, lim], color="0.6", lw=0.6)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.axvline(0, color="0.6", lw=0.6)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="Vicon: fault - normal (deg)", ylabel="IMU: fault - normal (deg)",
           aspect="equal")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    return _finish(fig, out_dir, "fig4_faults")


# ----------------------------------------------------------------------------- section 4

def figure_valgus(D, out_dir):
    """Vicon knee valgus extreme vs IMU hip adduction peak per rep, R and L panels; normal grey, valgus block red."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 6.5 * CM), constrained_layout=True, sharey=True)
    for ax, leg in zip(axes, ("R", "L")):
        for s in subjects(D):
            v = D[s]["valgus_reps"]
            v = v[v["leg"] == leg]
            for lab, col in (("normal", NORMAL_COL), (f"valgus_{leg}", FAULT_COL)):
                g = v[v["label"] == lab]
                bad = ~g["hip_valid"].astype(bool)
                ax.scatter(g.loc[~bad, "imu_hip_add_peak_deg"], g.loc[~bad, "vicon_valgus_deg"], marker=SUBJ_MARK[s],
                           color=col, s=12, alpha=0.8, lw=0, label=f"{SUBJ_NAME[s]}, {'normal' if lab == 'normal' else 'valgus (same leg)'}")
                if bad.any():
                    ax.scatter(g.loc[bad, "imu_hip_add_peak_deg"], g.loc[bad, "vicon_valgus_deg"],
                               marker=MARKED_MARK, color=col, s=14, lw=0.8)
        ax.set(title=f"{leg} leg", xlabel="IMU hip adduction peak (deg)",
               ylabel="Vicon knee valgus extreme (deg, valgus -)" if leg == "R" else None)
    axes[1].legend(frameon=False, fontsize=PT - 1, loc="lower right")
    return _finish(fig, out_dir, "fig5_valgus")


def valgus_table(D):
    rows = []
    for s in subjects(D):
        v = D[s]["valgus"]
        v = v[v["hips"] == "as analysed"] if "hips" in v else v
        for _, r in v.iterrows():
            rows.append({"subject": SUBJ_NAME[s], "leg": r["leg"], "reps": int(r["n_reps"]),
                         "r (Vicon valgus vs IMU hip adduction)": r["r_valgus_vs_hip_add"],
                         "Vicon valgus change in valgus block (deg)": r["vicon_valgus_change_deg"],
                         "IMU hip adduction change (deg)": r["imu_hip_add_change_deg"]})
    return pd.DataFrame(rows).set_index(["subject", "leg"])


# ----------------------------------------------------------------------------- section 5

def timing_table(D):
    rows = []
    for s in subjects(D):
        al, ss = D[s]["alignment"], D[s]["sync_sets"]
        res_cols = [c for c in ss.columns if "residual" in c]
        used = ss[ss["used"].astype(bool)]
        rows.append({"subject": SUBJ_NAME[s], "knee lag median (ms)": al["median_knee_lag_ms"].iloc[0],
                     "knee lag range (ms)": f"{al['knee_lag_ms'].min():.0f}-{al['knee_lag_ms'].max():.0f}",
                     "jump alignment residual max (ms)": al["max_jump_residual_ms"].max(),
                     "sync sets used": f"{len(used)} of {len(ss)}",
                     "sync residual max (ms)": used[res_cols].abs().max().max(),
                     "dropped": ", ".join(ss.index[~ss["used"].astype(bool)]) or "none"})
    return pd.DataFrame(rows).set_index("subject")


# ----------------------------------------------------------------------------- helpers

def _legend(fig, marked=False):
    """Legend below the panels: legs, subjects, bias / limits lines, marked data."""
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=R_COL, label="right"),
         Line2D([], [], marker="o", ls="", color=L_COL, label="left"),
         Line2D([], [], marker="o", ls="", color="0.4", mfc="none", label="subject 1"),
         Line2D([], [], marker="s", ls="", color="0.4", mfc="none", label="subject 2"),
         Line2D([], [], ls="-", color="0.3", label="bias"), Line2D([], [], ls="--", color="0.3", label="95 % limits")]
    if marked:
        h.append(Line2D([], [], marker=MARKED_MARK, ls="", color="0.2", label="marked / flagged"))
    fig.legend(handles=h, frameon=False, loc="outside lower center", ncol=len(h), fontsize=PT - 1)


def _finish(fig, out_dir, name):
    """Save as PDF (15 cm wide) and return (fig, path)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.pdf"
    fig.savefig(path, format="pdf")
    return fig, path


def fmt(x, nd=1):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def fmt_range(lo, hi, nd=1):
    """'a-b', or one value if both round to the same."""
    a, b = fmt(lo, nd), fmt(hi, nd)
    return a if a == b else f"{a}-{b}"
