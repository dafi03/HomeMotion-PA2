"""Plain-assert tests of the symmetry core and the two notebooks. Run from the repository root:

    .venv/bin/python tests/test_symmetry.py
"""
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ks = importlib.import_module("02_knee_symmetry_analysis")
FS = 104.0


def synthetic(exercise, peak=90.0, noise_deg=0.3, n_reps=5, seed=0):
    """Two identical legs (+ independent noise): sit-to-stand (seated -> standing -> seated) or squat bumps."""
    ramp = lambda a, b, s: a + (b - a) * 0.5 * (1 - np.cos(np.pi * np.arange(int(s * FS)) / (s * FS)))
    hold = lambda v, s: np.full(int(s * FS), v)
    if exercise == "sit_to_stand":
        one = [ramp(peak, 0, 1.2), hold(0, 2.0), ramp(0, peak, 1.5), hold(peak, 2.0)]
        base = np.concatenate([hold(peak, 2.0)] + one * n_reps)
    else:
        base = np.concatenate([hold(0, 1.5)] + [ramp(0, peak, 1.0), ramp(peak, 0, 1.2), hold(0, 1.5)] * n_reps)
    rng = np.random.default_rng(seed)
    knee = {leg: base + rng.normal(0, noise_deg, base.size) for leg in ks.LEGS}
    hip = {leg: np.c_[0.8 * base, np.zeros_like(base)] + rng.normal(0, noise_deg, (base.size, 2)) for leg in ks.LEGS}
    back = np.c_[0.3 * base, np.zeros_like(base)] + rng.normal(0, noise_deg, (base.size, 2))
    tw = np.arange(base.size) / FS
    trials = pd.DataFrame({"exercise": [exercise], "start_s": [0.0], "end_s": [tw[-1]]}, index=[f"{exercise}_1"])
    return tw, knee, hip, back, trials


def test_identical_legs():
    for exercise in ks.BILATERAL:
        tw, knee, hip, back, trials = synthetic(exercise)
        reps, summary, curve_index = ks.exercise_metrics(tw, trials, knee, hip, back, FS)
        n = reps.groupby("leg").size()
        assert n["R"] == n["L"] == 5, n
        si, si_rep = summary["SI %"].dropna(), summary["SI rep mean %"].dropna()
        assert len(si) == len(si_rep) == len(ks.SI_METRICS) and (si.abs() <= 2).all() and (si_rep.abs() <= 2).all()
        print(f"identical legs, {exercise}: reps {dict(n)}, max |SI| {si.abs().max():.3f} %, "
              f"curve index knee {curve_index.loc[(exercise, 'knee'), 'curve index %']:.3f} %")


def test_fake_reference():
    tw, knee, hip, back, trials = synthetic("sit_to_stand")
    reps, summary, _ = ks.exercise_metrics(tw, trials, knee, hip, back, FS)
    imu = ks.angle_table(tw, knee, hip, back)
    for noise in (0.0, 0.3):
        ref = ks.fake_reference(imu, offset_deg=3.0, lag_s=0.05, noise_deg=noise)
        t, imu_c, ref_c, lag = ks.align(imu["time_s"], imu, ref["time_s"], ref, fs=FS)
        assert abs(lag - 0.05) < 0.005, lag
        print(f"fake reference, noise {noise}: lag {lag:.4f} s (true 0.05)")
    far = ks.fake_reference(imu, offset_deg=3.0, lag_s=3.05, noise_deg=0.3)
    lag = ks.align(imu["time_s"], imu, far["time_s"], far, fs=FS, t_offset=3.0)[3]
    assert abs(lag - 3.05) < 0.005, lag
    print(f"fake reference 3.05 s later, t_offset 3.0: lag {lag:.4f} s")
    ref = ks.fake_reference(imu, offset_deg=3.0, lag_s=0.05, noise_deg=0.0)
    t, imu_c, ref_c, lag = ks.align(imu["time_s"], imu, ref["time_s"], ref, fs=FS)
    _, knee_r, hip_r, back_r = ks.angle_arrays(ref_c.assign(time_s=t))
    reps_ref, summary_ref, _ = ks.exercise_metrics(t, trials, knee_r, hip_r, back_r, FS)
    scalars, unmatched = ks.compare_scalars(reps, reps_ref)
    assert unmatched == {"imu": 0, "reference": 0} and ks.compare_scalars(reps, reps_ref.iloc[1:])[1]["imu"] == 1
    for metric in ("knee_peak_deg", "hip_peak_deg", "hip_add_peak_deg", "back_sag_peak_deg"):
        assert abs(scalars.at[metric, "bias"] + 3.0) < 0.05, scalars.loc[metric]
    assert abs(scalars.at["knee_rom_deg", "bias"]) < 0.05 and scalars.at["knee_peak_deg", "n"] == 10
    curves = ks.compare_curves(imu_c, ref_c)
    assert (curves["rmse_no_offset_deg"] < 0.05).all() and np.allclose(curves["bias_deg"], -3.0, atol=0.01), curves
    agree = ks.symmetry_agreement(summary["SI %"], summary_ref["SI %"])
    assert len(agree) == len(ks.SI_METRICS)
    print(f"fake reference: knee_peak bias {scalars.at['knee_peak_deg', 'bias']:.3f} deg (offset +3, IMU - ref), "
          f"max offset-removed RMSE {curves['rmse_no_offset_deg'].max():.4f} deg")


def test_still_frac():
    tw, knee, hip, back, trials = synthetic("sit_to_stand")
    rise = {f: ks.exercise_metrics(tw, trials, knee, hip, back, FS, rep_by_exercise={
        "sit_to_stand": {**ks.STS, "still_frac": f}})[0]["rise_s"].mean() for f in (0.05, 0.10, 0.15)}
    assert rise[0.05] > rise[0.10] > rise[0.15], rise
    print("still_frac -> mean rise_s:", {f: round(r, 3) for f, r in rise.items()})


def raw_snapshot():
    """Name, size and modification time of every file under data/: the notebook tests must not write there."""
    return {str(f): (f.stat().st_size, f.stat().st_mtime_ns) for f in (ROOT / "data").rglob("*") if f.is_file()}


def run_notebook(name, **overrides):
    """Execute the code cells of a notebook (cwd = notebooks/), overriding config names after the config cell."""
    ns = {"display": lambda *a, **k: None}
    cwd = os.getcwd()
    os.chdir(ROOT / "notebooks")
    try:
        for cell in json.loads((ROOT / "notebooks" / name).read_text())["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(line for line in cell["source"] if not line.startswith("%"))
            exec(src, ns)
            if "STEM: str" in src:
                ns.update(overrides)
            ns["display"] = lambda *a, **k: None
    finally:
        os.chdir(cwd)
    return ns


def test_pilot_real_session():
    before = raw_snapshot()
    with tempfile.TemporaryDirectory() as out:      # 02a writes to OUT_DIR (= DATA_DIR in its cells): redirected here
        ns = run_notebook("02a_Pilot.ipynb", STEM="session_20261008_151612_subject01",
                          DATA_DIR=ROOT / "data/raw/old", OUT_DIR=Path(out), SELECTED_EXERCISE="all")
    assert raw_snapshot() == before, "02a wrote into data/"
    summary, curve_index, reps = ns["summary"], ns["curve_index"], ns["reps"]
    assert not reps.empty
    print("02a on session_20261008_151612_subject01:")
    print(summary.loc[(slice(None), ["reps", "knee_peak_deg"]), ["R mean", "L mean", "SI %", "SI rep mean %",
                                                                  "SI rep sd %"]].round(3).to_string())
    print(curve_index.round(3).to_string())


def test_results_notebook():
    """03_Results runs on the saved 02c outputs in seconds, writes its five PDFs (here into a temp folder) and nothing
    into data/; every PDF is 15 cm wide. Needs the saved 02c outputs (with the Vicon CSVs)."""
    import time
    if not all((ANALYSIS / s / "vicon" / "rep_pairs.csv").exists() for s in DAY.values()):
        print("SKIP: 02c outputs with rep_pairs.csv not in data/analysis")
        return
    import matplotlib.pyplot as plt
    before = raw_snapshot()
    ns, t0 = {"display": lambda *a, **k: None}, time.time()
    cwd = os.getcwd()
    os.chdir(ROOT / "notebooks")
    try:
        with tempfile.TemporaryDirectory() as out:
            for cell in json.loads((ROOT / "notebooks" / "03_Results.ipynb").read_text())["cells"]:
                if cell["cell_type"] != "code":
                    continue
                exec("".join(cell["source"]), ns)
                if "FIGURES = Path" in "".join(cell["source"]):
                    ns["FIGURES"] = Path(out)
                ns["display"] = lambda *a, **k: None
            pdfs = sorted(Path(out).glob("*.pdf"))
            widths = [float(__import__("re").search(rb"MediaBox \[ 0 0 ([0-9.]+)", p.read_bytes()).group(1)) * 2.54 / 72
                      for p in pdfs]
    finally:
        os.chdir(cwd)
        plt.close("all")
    assert raw_snapshot() == before, "03_Results wrote into data/"
    assert len(pdfs) == 5 and all(abs(w - 15.0) < 0.05 for w in widths), (pdfs, widths)
    assert time.time() - t0 < 60
    print(f"03_Results: {len(pdfs)} PDFs (15 cm), {time.time() - t0:.1f} s, nothing written into data/")


# ------------------------------------------------------------------ sit-to-stand notebooks (02b / 02c)

sys.path.insert(0, str(ROOT / "tests"))
STS_STEM = "session_20261106_144421_subject01"
STS_RAW = ROOT / "data" / "raw"
STS_GOLDEN = ROOT / "tests" / "golden" / f"sts_{STS_STEM}"


# the FAULT_SITES of the snapshot: it is compared with these, whatever the hub lists today
STS_GOLDEN_SITES = importlib.import_module("make_golden").STS_GOLDEN_SITES
STS_ADDED = set()      # tables added after the snapshot (none since it was regenerated on 2026-11-27)


def _sts_available():
    if not (STS_RAW / f"{STS_STEM}.csv").exists():
        print(f"SKIP: {STS_STEM}.csv not in data/raw")
        return False
    return True


def test_sts_golden():
    """02c on the 4-block recording 144421 writes exactly the CSV files of the snapshot (tests/make_golden.py --sts,
    regenerated once on 2026-11-27 for the standing repetition cycle): same files, same text."""
    if not _sts_available():
        return
    mg = importlib.import_module("make_golden")
    before = raw_snapshot()
    with tempfile.TemporaryDirectory() as out:
        mg.run_sts_notebook(STS_RAW, [STS_STEM], out, FAULT_SITES=STS_GOLDEN_SITES)
        new = {p.name: p.read_text() for p in (Path(out) / STS_STEM).glob("*.csv")}
    assert raw_snapshot() == before, "02c wrote into data/"
    old = {p.name: p.read_text() for p in STS_GOLDEN.glob("*.csv")}
    assert sorted(set(new) - STS_ADDED) == sorted(old) and STS_ADDED <= set(new), (sorted(set(new) ^ set(old)))
    differ = [k for k in old if new[k] != old[k]]
    assert not differ, f"differ from the snapshot: {differ}"
    print(f"02c on {STS_STEM}: {len(old)} CSV files identical to the snapshot; new files (not in the snapshot): "
          f"{sorted(STS_ADDED)}")


def _halves(ev, phase, second_name):
    """Split the block ``phase`` of an events table in two at its middle; the second half is named ``second_name``."""
    i = ev.index[ev["phase"] == phase][0]
    a, b = pd.to_datetime(ev.at[i, "start"]), pd.to_datetime(ev.at[i, "end"])
    mid = (a + (b - a) / 2).isoformat()
    second = ev.loc[[i]].assign(phase=second_name, start=mid)
    ev.at[i, "end"] = mid
    return pd.concat([ev.loc[:i], second, ev.loc[i + 1:]], ignore_index=True)


PROTOCOLS = {   # case -> (edit of the events table, block labels expected, normal pair of the noise floor or None)
    "three_blocks": (lambda ev: ev[ev["phase"] != "sit_to_stand_normal_2"],
                     ["normal", "shift_R", "valgus_R"], None),
    "one_normal": (lambda ev: ev.replace({"phase": {"sit_to_stand_normal_2": "sit_to_stand_shift_R_2"}}),
                   ["normal", "shift_R", "valgus_R", "shift_R"], None),
    "normal_fault_normal": (lambda ev: ev[ev["phase"] != "sit_to_stand_valgus_R"],
                            ["normal", "shift_R", "normal"], (1, 3)),
    "six_blocks": (lambda ev: _halves(_halves(ev.replace({"phase": {"sit_to_stand_normal_2": "sit_to_stand_normal_3"}}),
                                              "sit_to_stand", "sit_to_stand_normal_2"),
                                      "sit_to_stand_valgus_R", "sit_to_stand_valgus_R_2"),
                   ["normal", "normal", "shift_R", "valgus_R", "valgus_R", "normal"], (1, 6)),
    "unknown_label": (lambda ev: ev.replace({"phase": {"sit_to_stand_valgus_R": "sit_to_stand_kneein_R"}}),
                      ["normal", "shift_R", "kneein_R", "normal"], (1, 4)),
    "missing_pose": (lambda ev: ev[ev["phase"] != "static_pose_5"],
                     ["normal", "shift_R", "valgus_R", "normal"], (1, 4)),
}


def protocol_copy(folder, edit):
    """A recording folder with 144421's data file (symlink, read only) and EDITED COPIES of its events and meta: the
    meta phases are rebuilt from the edited events, so both describe the same protocol."""
    folder.mkdir()
    (folder / f"{STS_STEM}.csv").symlink_to(STS_RAW / f"{STS_STEM}.csv")
    ev = edit(pd.read_csv(STS_RAW / f"{STS_STEM}_events.csv")).reset_index(drop=True)
    ev.to_csv(folder / f"{STS_STEM}_events.csv", index=False)
    meta = json.loads((STS_RAW / f"{STS_STEM}_meta.json").read_text())
    meta["phases"] = [[r.phase, r.planned_s, r.instruction] for r in ev.itertuples()
                      if r.phase not in ("pre_roll", "check")]
    (folder / f"{STS_STEM}_meta.json").write_text(json.dumps(meta, indent=2))


def test_sts_protocols():
    """02c runs top to bottom on six protocol variants (copies of 144421's events / meta in a temp folder):
    noise floor by label or skipped, missing pose before a block, unknown fault label, more and fewer blocks."""
    if not _sts_available():
        return
    mg = importlib.import_module("make_golden")
    before = raw_snapshot()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for case, (edit, labels, pair) in PROTOCOLS.items():
            protocol_copy(tmp / case, edit)
            ns, text = mg.run_sts_notebook(tmp / case, [STS_STEM], tmp / f"{case}_out")
            res = ns["results"][STS_STEM]
            out = tmp / f"{case}_out" / STS_STEM
            assert list(res["blocks"]["label"]) == labels, (case, list(res["blocks"]["label"]))
            noise = pd.read_csv(out / "noise.csv") if (out / "noise.csv").stat().st_size > 2 else pd.DataFrame()
            cmp = pd.read_csv(out / "comparison.csv", index_col=[0, 1])
            empty = ["noise_floor", "beyond_noise", "normal_interp", "difference_interp", "p_interp"]
            if pair is None:
                assert "no noise floor" in text and noise.empty, case
                assert cmp[empty].isna().all().all(), (case, cmp[empty].notna().sum())
            else:
                assert [c for c in noise.columns if c[6:].isdigit() and c.startswith("normal")] == \
                       [f"normal{pair[0]}", f"normal{pair[1]}"], (case, list(noise.columns))
                assert cmp["noise_floor"].notna().all() and cmp["normal_interp"].notna().all(), case
            n_faults = sum(lab != "normal" for lab in labels)
            assert cmp.index.get_level_values("fault").nunique() == n_faults, case
            if case == "unknown_label":
                assert "WARNING" in text and "'kneein_R' is not in FAULT_SITES" in text
                assert (out / "compare_block3_kneein_R_others.png").exists()
                assert not (out / "compare_block3_kneein_R_sites.png").exists()
            if case == "missing_pose":
                assert "block 3 (valgus_R) has no standing static_pose before it" in text
                hip = pd.read_csv(out / "hip_adduction_as_is_vs_rezeroed.csv", index_col=[0, 1])
                assert hip.loc[3, "heading removed R (deg)"].isna().all() and hip.loc[2].notna().all().all()
            if case == "six_blocks":
                assert "block 2 (normal) has no standing static_pose" in text
                assert "block 5 (valgus_R) has no standing static_pose" in text
            print(f"{case}: labels {labels}, noise floor {pair or 'skipped'}, {n_faults} fault block(s), "
                  f"{len(list(out.iterdir()))} files")
    assert raw_snapshot() == before, "the protocol tests wrote into data/"


def _shorten(ev, phase, keep_s):
    """Cut the block ``phase`` of an events table to its first ``keep_s`` seconds."""
    i = ev.index[ev["phase"] == phase][0]
    ev.at[i, "end"] = (pd.to_datetime(ev.at[i, "start"]) + pd.Timedelta(seconds=keep_s)).isoformat()
    return ev


def test_sts_empty_block():
    """02c runs top to bottom when a block has no repetition (valgus_R of 144421 cut to its first 2 s): that block
    gets 0 reps and NaN values in the block table, its numbers table is NaN, the other blocks keep their values."""
    if not _sts_available():
        return
    mg = importlib.import_module("make_golden")
    before = raw_snapshot()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        protocol_copy(tmp / "empty", lambda ev: _shorten(ev, "sit_to_stand_valgus_R", 2.0))
        ns, _ = mg.run_sts_notebook(tmp / "empty", [STS_STEM], tmp / "out")
        full, _ = mg.run_sts_notebook(STS_RAW, [STS_STEM], tmp / "full")
        t, t_full = ns["results"][STS_STEM]["table"], full["results"][STS_STEM]["table"]
        numbers = pd.read_csv(tmp / "out" / STS_STEM / "block3_sit_to_stand_valgus_R_numbers.csv", index_col=0)
    assert raw_snapshot() == before, "the empty-block test wrote into data/"
    assert t.loc[3, ["n_reps_R", "n_reps_L"]].tolist() == [0, 0], t.loc[3, ["n_reps_R", "n_reps_L"]]
    assert t.loc[3].drop(["phase", "n_reps_R", "n_reps_L"]).isna().all()
    assert list(t.columns) == list(t_full.columns)
    pd.testing.assert_frame_equal(t.drop(index=3), t_full.drop(index=3))
    assert numbers.loc["repetitions", ["R mean", "L mean"]].tolist() == [0, 0]
    assert numbers.drop(index="repetitions").isna().all().all()
    print(f"empty block: block 3 (valgus_R, 2 s) 0 reps, NaN row; blocks 1, 2, 4 equal to the full recording "
          f"(reps {t_full['n_reps_R'].tolist()} -> {t['n_reps_R'].tolist()})")


def test_knee_swing():
    """Knee swing check of 02c (display only): 144421 (good calibration) full swing in every block, no warning;
    151556 (rel_rms R 1.21 at the recorder, 0-2 reps found per block) warns for the right knee in every block."""
    if not _sts_available():
        return
    sr = importlib.import_module("sts_report")
    pb = sr.pb
    out = {}
    for stem in (STS_STEM, "session_20261125_151556_subject01"):
        if not (STS_RAW / f"{stem}.csv").exists():
            print(f"SKIP knee swing: {stem}.csv not in data/raw")
            continue
        ctx = pb.load_pilot(STS_RAW, stem, shank_sync=sr.SHANK_SYNC)
        blocks = pb.block_table(ctx["events"])
        out[stem] = sr.knee_swing(ctx, blocks), blocks
    swing, blocks = out[STS_STEM]
    assert swing.notna().all().all() and ((swing > 0.9) & (swing < 1.1)).all().all(), swing
    assert sr.knee_swing_lines(swing, blocks["phase"]) == []
    msg = f"knee swing 144421: {swing.min().round(2).to_dict()} (min per leg), no warning"
    if "session_20261125_151556_subject01" in out:
        swing, blocks = out["session_20261125_151556_subject01"]
        assert (swing["R"] < 0.9).all(), swing
        assert len(sr.knee_swing_lines(swing, blocks["phase"])) == len(blocks)
        msg += f"; 151556: R {swing['R'].min():.2f}-{swing['R'].max():.2f}, warning in all {len(blocks)} blocks"
    print(msg)


def hub_fault_sites(name="02c_MeasurementDay.ipynb"):
    """FAULT_SITES as the hub cell of the notebook defines them."""
    cells = json.loads((ROOT / "notebooks" / name).read_text())["cells"]
    ns = {}
    exec(next("".join(c["source"]) for c in cells if c["cell_type"] == "code" and "FAULT_SITES = {" in "".join(c["source"])), ns)
    return ns["FAULT_SITES"]


def test_sts_left_right():
    """Nothing in the comparison assumes the fault is on the right: 144421 mirrored (legs swapped, lower-back frontal
    tilt negated, shift_R / valgus_R relabelled shift_L / valgus_L) gives the mirrored comparison: the same
    differences, noise floors and p-values at the mirrored quantities and sites, and the SI (always right vs left)
    with the opposite sign. Also checks the fault sites of the 02c hub."""
    if not _sts_available():
        return
    import contextlib
    import io
    sr, pb = importlib.import_module("sts_report"), importlib.import_module("pilot_blocks")
    sites = hub_fault_sites()
    assert sites == {"shift_L": ["back_front", "knee_flex_R", "knee_flex_L", "hip_abd_R"],
                     "shift_R": ["back_front", "knee_flex_R", "knee_flex_L", "hip_abd_L"],
                     "pelvic_drop": ["back_front", "hip_add_R", "hip_add_L"],
                     "reduced_flex_L": ["knee_flex_L"], "reduced_flex_R": ["knee_flex_R"],
                     "valgus_L": ["hip_add_L", "hip_rot_L"], "valgus_R": ["hip_add_R", "hip_rot_R"]}, sites
    assert all(q in sr.ALL_QUANTITIES for qs in sites.values() for q in qs)
    with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()):
        res = sr.analyse(STS_RAW, STS_STEM, out)
    other = {"R": "L", "L": "R"}
    flip = lambda name: "_".join(other.get(part, part) for part in name.split("_"))        # hip_add_R -> hip_add_L
    ctx = res["ctx"]
    ctx_m = {**ctx, "knee": {leg: ctx["knee"][other[leg]] for leg in "RL"},
             "hip": {leg: ctx["hip"][other[leg]] for leg in "RL"}, "back": ctx["back"] * [1, -1]}
    blocks_m = res["blocks"].assign(label=[flip(lab) for lab in res["blocks"]["label"]])
    rep_rows, table = pb.block_metrics(ctx_m, blocks_m, res["affected"], sts=res["sts"])   # same repetition definition
    res_m = sr.add_midrise({**res, "ctx": ctx_m, "blocks": blocks_m, "rep_rows": rep_rows, "table": table,
                            "curves": sr.rep_curves(ctx_m, rep_rows)})
    a, m = sr.comparison_table(res, sites), sr.comparison_table(res_m, sites)
    assert len(a) == len(m) and set(m.index.get_level_values("fault")) == {"2 shift_L", "3 valgus_L"}
    numbers = ["normal_mean", "fault_mean", "difference", "noise_floor", "normal_interp", "difference_interp"]
    n_sites = 0
    for (fault, q), row in a.iterrows():
        mirror = m.loc[(flip(fault), flip(q))]
        sign = -1.0 if q == "back_front" or q.startswith("SI ") else 1.0        # right + / right vs left: sign flips
        assert np.allclose(row[numbers].astype(float), sign * mirror[numbers].astype(float), atol=1e-9, equal_nan=True), (fault, q)
        assert np.allclose(float(row["p_value"]), float(mirror["p_value"]), equal_nan=True) and \
            row["beyond_noise"] == mirror["beyond_noise"] and row["site"] == mirror["site"], (fault, q)
        n_sites += row["site"] == "yes"
    sa, sm = sr.signed_tables(res, sites)[1], sr.signed_tables(res_m, sites)[1]
    swap_value = {"back_front_max_deg": "back_front_min_deg", "back_front_min_deg": "back_front_max_deg"}
    for (fault, q, value), row in sa.iterrows():
        mirror = sm.loc[(flip(fault), flip(q), swap_value.get(value, value))]
        sign = -1.0 if q == "back_front" else 1.0
        assert np.allclose(row[numbers].astype(float), sign * mirror[numbers].astype(float), atol=1e-9, equal_nan=True), (fault, q, value)
        assert row["beyond_noise"] == mirror["beyond_noise"], (fault, q, value)
    print(f"left = right: {len(a)} comparison rows ({n_sites} at expected sites) and {len(sa)} signed rows of the mirrored "
          "recording equal the mirrored rows of 144421 (SI and lower-back frontal tilt with the opposite sign)")


# ----------------------------------------------------------------------------- 26 Nov: deviations from the protocol

DAY = {"subject01": "session_20261126_090004_subject01", "subject02": "session_20261126_100340_subject02"}
_LOADED = {}


def _day_available():
    missing = [s for s in DAY.values() if not (STS_RAW / f"{s}.csv").exists()]
    if missing:
        print(f"SKIP: {missing} not in data/raw")
    return not missing


def _load(stem, **kw):
    """pb.load_pilot, cached per (stem, settings) for the tests below."""
    key = (stem, tuple(sorted(kw.items())))
    if key not in _LOADED:
        pb = importlib.import_module("pilot_blocks")
        _LOADED[key] = pb.load_pilot(STS_RAW, stem, **kw)
    return _LOADED[key]


def test_knee_wrap():
    """KNEE_WRAP: 144421 bit-identical (its only +-180 deg crossing comes back, net 0); 100340: exactly one slip that
    changes the angle, left knee -1 turn in the gap before static_pose_4 (the jumps), none inside a block or pose."""
    if not (_sts_available() and _day_available()):
        return
    a, b = _load(STS_STEM), _load(STS_STEM, knee_wrap=True)
    for leg in ("R", "L"):
        assert np.array_equal(a["knee"][leg], b["knee"][leg]), leg
    assert not b["knee_wrap_events"]["changed"].any()
    ev = _load(DAY["subject02"], knee_wrap=True)["knee_wrap_events"]
    ch = ev[ev["changed"]]
    assert len(ch) == 1 and ch.iloc[0]["leg"] == "L" and ch.iloc[0]["net_turns"] == -1, ch
    assert ch.iloc[0]["inside"] == "gap" and "static_pose_4" in ch.iloc[0]["where"] and not ev["flag"].any(), ch
    ev1 = _load(DAY["subject01"], knee_wrap=True, sync_points="all_jumps", pose_window="stillest")["knee_wrap_events"]
    assert not ev1["flag"].any(), ev1[ev1["flag"]]
    print(f"knee wrap: 144421 identical; 100340 one slip (L -1 turn, {ch.iloc[0]['where']}); 090004 "
          f"{int(ev1['changed'].sum())} slips, none inside a block or pose")


def test_block_jumps():
    """SYNC_POINTS='all_jumps': 3 jumps found before all 9 blocks of both sessions, landings before the pose ends,
    about 1 s apart; the all-jumps line applied, every used set < 10 ms off it, the fits within 5 ms; 100340 drops
    block9_jumps (femur_R 17.7 ms off), 090004 drops none."""
    if not _day_available():
        return
    for subject, stem in DAY.items():
        c = _load(stem, knee_wrap=True, sync_points="all_jumps", pose_window="stillest")
        j, sets, fit = c["block_jumps"], c["sync_sets"], c["sync_fit"]
        assert len(j) == 9 and (j["status"] == "ok").all(), j["status"]
        ev = c["events"].set_index("phase")
        for b, r in j.iterrows():
            land = [r[f"landing_{k}_s"] for k in (1, 2, 3)]
            assert all(0.6 < y - x < 2.0 for x, y in zip(land, land[1:])), (stem, b, land)
            assert land[-1] < ev.at[r.pose, "end_s"], (stem, b)
        res = sets[[c_ for c_ in sets.columns if "residual" in c_]].abs().max(axis=1)
        assert (res[sets["used"]] < 10).all() and c["sync_note"].startswith("applied"), (stem, c["sync_note"])
        assert (fit["max |difference| of the fits (ms)"] <= 5).all() and (fit["applied"] == "all jumps").all()
        dropped = list(sets.index[~sets["used"]])
        assert dropped == (["block9_jumps"] if subject == "subject02" else []), (stem, dropped)
        print(f"block jumps {stem}: 9/9 sets of 3, {int(sets['used'].sum())} sync sets used, dropped {dropped}, "
              f"max residual {res[sets['used']].max():.1f} ms, fits differ <= "
              f"{fit['max |difference| of the fits (ms)'].max():.1f} ms")


def test_pose_window():
    """POSE_WINDOW: 'last' = exactly the last 2 s of every pose; 'stillest' = a window of 1-2 s inside its pose,
    still in every pose of 100340 but static_pose_3 (max 11.7 deg/s), every pose standing."""
    if not _day_available():
        return
    pb = importlib.import_module("pilot_blocks")
    c = _load(DAY["subject02"], knee_wrap=True, pose_window="stillest")
    last = pb.pose_windows({**c, "pose_window": "last"})
    assert ((last["end_s"] == last["pose_end_s"]) & (last["start_s"] == last["pose_end_s"] - 2.0)).all()
    pw = pb.pose_windows(c)
    dt = 1 / c["fs"]
    assert ((pw["start_s"] >= pw["pose_start_s"] - dt) & (pw["end_s"] <= pw["pose_end_s"] + dt)).all()
    assert ((pw["length_s"] >= 1.0 - 2 * dt) & (pw["length_s"] <= 2.0)).all(), pw["length_s"]
    assert list(pw.index[~pw["still"]]) == ["static_pose_3"], pw["still"]
    assert (pb.pose_posture(c)["posture"] == "standing").all()
    print(f"pose window 100340: stillest windows {pw['from_pose_start_s'].min():.2f}-{pw['to_pose_start_s'].max():.2f} s "
          f"into the poses, length {pw['length_s'].min():.2f}-{pw['length_s'].max():.2f} s, not still: static_pose_3")


def test_rep_search():
    """REP_SEARCH='pose': the window starts at the pose before each block; every repetition found in the block phase
    is found again (start within 0.1 s or inside the pose), 5 per block in 100340, some started in the pose."""
    if not _day_available():
        return
    pb = importlib.import_module("pilot_blocks")
    c = _load(DAY["subject02"], knee_wrap=True, pose_window="stillest")
    blocks = pb.block_table(c["events"])
    wide = pb.search_from_pose(c["events"], blocks)
    ev = c["events"].set_index("phase")
    names = list(c["events"]["phase"])
    for b, blk in blocks.iterrows():
        assert wide.at[b, "start_s"] == ev.at[names[names.index(blk.phase) - 1], "start_s"]
    narrow, _, _ = pb.block_reps(c, blocks)
    reps, _, _ = pb.block_reps(c, wide)
    assert (reps.groupby("block").size() == 5).all(), reps.groupby("block").size()
    for _, r in narrow.iterrows():
        same = reps[reps["block"] == r.block]
        assert (np.abs(same["start_s"] - r.start_s) < 0.1).any() or (np.abs(same["end_s"] - r.end_s) < 0.1).any(), r
    in_pose = int((reps["start_s"] < reps["block"].map(wide["phase_start_s"])).sum())
    assert in_pose >= 1
    print(f"rep search 100340: {len(narrow)} reps from the block phase, {len(reps)} from the pose on "
          f"({in_pose} started in the pose)")



def test_rep_def_standing():
    """The standing cycle of 02c (REP_DEF "standing", MIN_REP_S 1.2 s) on 26 Nov (6 sit-to-stands per block, starting
    and ending standing, searched from the pose): 6 repetitions in every block of 100340; 090004 6 except block 2
    (after the first sit-down the knee stays above the standing zone: a partial stand-up, the first repetition spans
    two sit-downs) and block 9 (block ended during the last stand-up): 5."""
    if not _day_available():
        return
    pb = importlib.import_module("pilot_blocks")
    sr = importlib.import_module("sts_report")
    st = sr.SETTINGS_DEFAULT
    assert st["REP_DEF"] == "standing" and st["MIN_REP_S"] == 1.2, st
    sts = {**pb.ks.STS, "rep_def": "standing", "min_duration_s": st["MIN_REP_S"]}
    expected = {"subject01": [6, 5, 6, 6, 6, 6, 6, 6, 5], "subject02": [6] * 9}
    for subject, stem in DAY.items():
        c = _load(stem, knee_wrap=True, sync_points="all_jumps", pose_window="stillest")
        blocks = pb.search_from_pose(c["events"], pb.block_table(c["events"]))
        reps, _, _ = pb.block_reps(c, blocks, sts=sts)
        n = reps.groupby("block").size().reindex(blocks.index, fill_value=0).tolist()
        assert n == expected[subject], (stem, n)
        assert reps["starts_standing"].all() and {"seated_s", "sit_s", "seat_off_s"} <= set(reps.columns)
        print(f"standing cycle {stem}: reps per block {n}")


def test_hip_pairing_tiebreak():
    """HIP_PAIRING "tiebreak" (no reference data): 144421 passes the pairing-ratio gate, so its hips and lower back are
    bit-identical to "auto"; on 26 Nov all four hips are below the gate and the tie-breaker (seated hip flexion peak
    > 40 deg, positive correlation with the knee) picks the other pairing for each, which then has a seated peak above
    40 deg and a positive knee correlation."""
    if not (_sts_available() and _day_available()):
        return
    a, b = _load(STS_STEM), _load(STS_STEM, hip_pairing="tiebreak")
    for leg in ("R", "L"):
        assert np.array_equal(a["hip"][leg], b["hip"][leg]), leg
    assert np.array_equal(a["back"], b["back"]) and (b["hip_pairing_report"]["chosen"] == "as gravity").all()
    for subject, stem in DAY.items():
        rep = _load(stem, knee_wrap=True, sync_points="all_jumps", pose_window="stillest",
                    hip_pairing="tiebreak")["hip_pairing_report"]
        assert (rep["pairing_ratio"] < rep["gate"]).all() and (rep["chosen"] == "other than gravity").all(), rep
        assert rep["decided_by"].str.startswith("tie-breaker").all(), rep["decided_by"]
        assert (rep["other seated_peak_deg"] > 40).all() and (rep["other knee_r"] > 0).all(), rep
        print(f"hip pairing {stem}: {dict(rep['decided_by'])}")


VICON_DIR = ROOT / "data" / "vicon"
VICON_FOLDERS = {"subject01": "sub1", "subject02": "sub2"}


def vicon_snapshot():
    """(name, size, mtime) of every file under data/vicon: the Vicon part must only read them."""
    return sorted((str(p.relative_to(VICON_DIR)), p.stat().st_size, p.stat().st_mtime_ns)
                  for p in VICON_DIR.rglob("*") if p.is_file())


def test_vicon_reference():
    """Vicon loader and alignment on 26 Nov: the 10 files of each subject parse (240 Hz, Plug-in Gait only) and match a
    block or the static trial, the highest attempt counted; every block trial has the 3 jumps before the block, the
    jump alignment is within 35 ms per jump, the knee lag after it is 20-40 ms (median per subject) with knee r > 0.95;
    a recording without a listed folder gets nothing; data/vicon and data/raw are unchanged."""
    if not (_day_available() and VICON_DIR.is_dir()):
        return
    vc, pb, sr = (importlib.import_module(m) for m in ("vicon", "pilot_blocks", "sts_report"))
    before, raw_before = vicon_snapshot(), raw_snapshot()
    assert not len(vc.list_files(None, {})) and not len(vc.list_files(VICON_DIR / "no_such_folder", {}))
    for subject, stem in DAY.items():
        c = _load(stem, knee_wrap=True, sync_points="all_jumps", pose_window="stillest")
        folder = VICON_DIR / VICON_FOLDERS[subject]
        files = vc.list_files(folder, c["meta"])
        assert len(files) == 10 and files["phase"].notna().all() and files["counted"].all(), files
        assert (files["rate_hz"] == 240).all() and files["plug_in_gait"].all() and not files["lab_model_sets"].any()
        blocks = pb.search_from_pose(c["events"], pb.block_table(c["events"]))
        blocks["label"] = sr.recorded_labels(STS_RAW, stem)
        table, lag, trials = vc.alignment({"ctx": c, "blocks": blocks, "stem": stem}, folder)
        assert len(table) == 9 and len(trials) == 9, table
        assert (table["max_jump_residual_ms"] < 35).all(), table["max_jump_residual_ms"]
        assert 0.020 < lag < 0.040 and (table["knee_r"] > 0.95).all(), (lag, table["knee_r"])
        print(f"vicon {stem}: 10 files matched, 9 blocks aligned, max jump residual "
              f"{table['max_jump_residual_ms'].max():.1f} ms, median knee lag {1000 * lag:.0f} ms")
    assert vicon_snapshot() == before and raw_snapshot() == raw_before, "data/vicon or data/raw changed"


ANALYSIS = ROOT / "data" / "analysis"


def test_vicon_csv_consistency():
    """The per-rep / per-sample CSVs of the Vicon section (read by 03_Results) agree with its summaries: bias, SD and n
    recomputed from rep_pairs.csv equal bland_altman.csv (hips as analysed) per subject, and, without the marked cells
    and the hip blocks flagged as not valid, the pooled table across_recordings/vicon_pooled_bland_altman_as_analysed.csv;
    valgus_reps.csv reproduces valgus.csv (n, r, normal / fault means and changes); symmetry.csv and si_change.csv leave
    out the hip SI of the blocks flagged in hip_validity.csv. Needs the saved 02c outputs."""
    stems = list(DAY.values())
    if not all((ANALYSIS / s / "vicon" / "rep_pairs.csv").exists() for s in stems):
        print("SKIP: 02c outputs with rep_pairs.csv not in data/analysis")
        return
    stats = lambda p: (lambda g: pd.DataFrame({"n": g.count(), "bias": g.mean(), "sd": g.std()}))(
        p.assign(d=p["imu"] - p["vicon"]).dropna(subset=["d"]).groupby(["leg", "metric"])["d"])
    pairs = []
    for stem in stems:
        v = ANALYSIS / stem / "vicon"
        p = pd.read_csv(v / "rep_pairs.csv", keep_default_na=False, na_values=[""])
        pairs.append(p)
        ba = pd.read_csv(v / "bland_altman.csv", index_col=0)
        ba = ba[ba["hips"] == "as analysed"].set_index(["leg", "metric"])
        j = stats(p).join(ba[["n", "bias", "sd", "loa_low", "loa_high"]], rsuffix="_ba", how="outer")
        assert (j["n"] == j["n_ba"]).all() and np.allclose(j["bias"], j["bias_ba"], atol=1e-9), (stem, j)
        assert np.allclose(j["sd"], j["sd_ba"], atol=1e-9)
        assert np.allclose(j["bias"] - 1.96 * j["sd"], j["loa_low"], atol=1e-9)
        assert np.allclose(j["bias"] + 1.96 * j["sd"], j["loa_high"], atol=1e-9)
        vr, vs = pd.read_csv(v / "valgus_reps.csv"), pd.read_csv(v / "valgus.csv", index_col=0)
        vs = vs[vs["hips"] == "as analysed"].set_index("leg")
        for leg in ("R", "L"):
            g = vr[vr["leg"] == leg]
            ok = g["vicon_valgus_deg"].notna() & g["imu_hip_add_peak_deg"].notna()
            r = np.corrcoef(g.loc[ok, "vicon_valgus_deg"], g.loc[ok, "imu_hip_add_peak_deg"])[0, 1]
            mean = lambda col, lab: g.loc[g["label"] == lab, col].mean()
            assert int(ok.sum()) == vs.at[leg, "n_reps"] and np.isclose(r, vs.at[leg, "r_valgus_vs_hip_add"])
            for col, out in (("vicon_valgus_deg", "vicon_valgus"), ("imu_hip_add_peak_deg", "imu_hip_add")):
                assert np.isclose(mean(col, "normal"), vs.at[leg, f"{out}_normal_deg"]), (stem, leg, col)
                assert np.isclose(mean(col, f"valgus_{leg}"), vs.at[leg, f"{out}_fault_deg"]), (stem, leg, col)
                assert np.isclose(mean(col, f"valgus_{leg}") - mean(col, "normal"), vs.at[leg, f"{out}_change_deg"])
        # the Vicon SI tables leave out the hip SI of flagged blocks, as 02c (hip_validity.csv)
        hv = pd.read_csv(ANALYSIS / stem / "hip_validity.csv")
        bad = set(hv.loc[~hv["valid"].astype(bool), "block"].astype(int))
        sy = pd.read_csv(v / "symmetry.csv", index_col=0, keep_default_na=False, na_values=[""])
        out = sy["metric"].str.startswith("hip") & sy["block"].isin(bad)
        assert (sy.loc[out, "excluded"].fillna("") != "").all() and sy.loc[out, ["SI_imu", "SI_vicon"]].isna().all().all()
        assert (sy.loc[~out, "excluded"].fillna("") == "").all(), (stem, sy[~out & sy["excluded"].notna()])
        sc = pd.read_csv(v / "si_change.csv", index_col=0, keep_default_na=False, na_values=[""])
        ex = sc["excluded"].fillna("") != ""
        assert sc.loc[ex, ["change_imu", "change_vicon"]].isna().all().all() and sc.loc[ex, "same_direction"].isna().all()
        assert not (ex & ~sc["quantity"].str.contains("hip")).any(), (stem, sc[ex])
    P = pd.concat(pairs)
    P = P[(P["marked"].fillna("") == "") & P["hip_valid"]]
    pool = pd.read_csv(ANALYSIS / "across_recordings" / "vicon_pooled_bland_altman_as_analysed.csv", index_col=[0, 1])
    j = stats(P).join(pool[["n", "bias", "sd"]], rsuffix="_p", how="outer")
    assert (j["n"] == j["n_p"]).all() and np.allclose(j["bias"], j["bias_p"], atol=1e-9), j
    print(f"vicon CSVs: rep_pairs reproduces bland_altman ({len(stems)} subjects) and the pooled table ({len(j)} rows); "
          "valgus_reps reproduces valgus")


def test_day_consistency():
    """02c outputs of the measurement day agree with each other (no new analysis): the hip rows of comparison.csv count
    only the reps of normal blocks whose hip is not flagged (hip_validity.csv), a flagged fault block has no fault
    value; hip SI rows are "not validated" (NOT_VALIDATED "SI hip"); with POSE_WINDOW "stillest" the calibration
    table names the stillest window, not the last 2 s. Needs the saved 02c outputs."""
    sr = importlib.import_module("sts_report")
    stems = list(DAY.values())
    if not all((ANALYSIS / s / "hip_validity.csv").exists() for s in stems):
        print("SKIP: 02c outputs with hip_validity.csv not in data/analysis")
        return
    checked = 0
    for stem in stems:
        d = ANALYSIS / stem
        hv = pd.read_csv(d / "hip_validity.csv")
        bad = set(map(tuple, hv.loc[~hv["valid"].astype(bool), ["block", "leg"]].itertuples(index=False)))
        assert bad, stem
        t = pd.read_csv(d / "table_hip_rezeroed.csv", index_col=0)
        normals = sorted(hv.loc[hv["label"] == "normal", "block"].unique())
        c = pd.read_csv(d / "comparison.csv", keep_default_na=False, na_values=[""])
        for leg in "RL":
            for q in (f"hip_flex_{leg}", f"hip_add_{leg}"):
                rows = c[c["quantity"] == q]
                n = sum(int(t.at[b, f"n_reps_{leg}"]) for b in normals if (b, leg) not in bad)
                assert (rows["n_normal"] == n).all(), (stem, q, n, rows["n_normal"].tolist())
                fb = rows["fault"].str.split().str[0].astype(int)
                assert rows.loc[fb.map(lambda b: (b, leg) in bad).to_numpy(), "fault_mean"].isna().all(), (stem, q)
                checked += len(rows)
        si = c[c["quantity"].str.startswith("SI hip")]
        assert len(si) and si["verdict"].str.startswith(sr.NOT_VALIDATED_REASON).all(), (stem, si["verdict"].unique())
        assert not c.loc[c["quantity"].str.startswith("SI knee"), "verdict"].str.startswith("not valid").any()
        cal = pd.read_csv(d / "calibration.csv", index_col=0)
        assert not any("last 2 s" in str(i) for i in cal.index), (stem, list(cal.index))
        assert "stillest window" in cal.at["sensor tilt change", "criterion"]
    print(f"day consistency: {checked} hip comparison rows without the flagged blocks, hip SI not validated, "
          "calibration in the stillest window")


# Core reference functions: src/vicon.py uses ks.compare_scalars (Bland-Altman) and ks.xcorr_delay (knee lag); they are
# tested here. Not used by src/ (kept, not tested since 03_Validation was removed): ks.align, ks.compare_curves,
# ks.symmetry_agreement.
UNUSED_REFERENCE_FUNCTIONS = ("align", "compare_curves", "symmetry_agreement")


def test_core_reference():
    """xcorr_delay finds a known synthetic lag (whole and fractional samples) within 2.5 ms = a quarter sample at 100 Hz
    (its resolution: the error over lags of -100 to +100 ms is at most 2.2 ms; the knee lag measured on 26 Nov is
    10-50 ms); compare_scalars pairs
    repetitions one-to-one by start time within 0.5 s and gives the known bias, SD and limits; a reference rep without
    an IMU partner is counted as unmatched. Lists the reference functions that src/ does not use."""
    fs, rng = 100.0, np.random.default_rng(1)
    t = np.arange(0, 20, 1 / fs)
    base = ks.lowpass(rng.normal(size=t.size), fs, 2.0)
    for lag in (0.07, 0.034, -0.052):
        x = np.interp(t - lag, t, base)
        d, c = ks.xcorr_delay(base, x, fs, max_lag_s=0.5)
        assert abs(d - lag) < 0.0025 and c > 0.95, (lag, d, c)
    starts = np.arange(1.0, 13.0, 2.0)                                  # 6 repetitions per leg
    true = {"R": 2.0, "L": -1.5}
    rows_ref, rows_imu = [], []
    for leg, b in true.items():
        ref = 60 + rng.normal(0, 5, starts.size)
        noise = rng.normal(0, 0.8, starts.size)
        for k, t0 in enumerate(starts):
            rows_ref.append(dict(t_start_s=t0, leg=leg, knee_peak_deg=ref[k], knee_rom_deg=ref[k] - 5))
            rows_imu.append(dict(t_start_s=t0 + 0.12, leg=leg, knee_peak_deg=ref[k] + b + noise[k],
                                 knee_rom_deg=ref[k] - 5 + b + noise[k]))
    rows_ref.append(dict(t_start_s=30.0, leg="R", knee_peak_deg=50.0, knee_rom_deg=45.0))   # no IMU partner
    table, unmatched = ks.compare_scalars(pd.DataFrame(rows_imu), pd.DataFrame(rows_ref))
    assert unmatched == {"imu": 0, "reference": 1}, unmatched
    diffs = np.concatenate([np.full(starts.size, b) for b in true.values()]) + np.concatenate(
        [pd.DataFrame(rows_imu).query("leg == @leg")["knee_peak_deg"].to_numpy()
         - pd.DataFrame(rows_ref).query("leg == @leg and t_start_s < 20")["knee_peak_deg"].to_numpy()
         - b for leg, b in true.items()])
    row = table.loc["knee_peak_deg"]
    assert row["n"] == 2 * starts.size and np.isclose(row["bias"], diffs.mean()) and np.isclose(row["sd"], diffs.std(ddof=1))
    assert np.isclose(row["loa_low"], row["bias"] - 1.96 * row["sd"]) and np.isclose(row["loa_high"], row["bias"] + 1.96 * row["sd"])
    two = pd.DataFrame([dict(t_start_s=5.0, leg="R", knee_peak_deg=61.0, knee_rom_deg=1.0),
                        dict(t_start_s=5.3, leg="R", knee_peak_deg=70.0, knee_rom_deg=1.0)])      # both nearest to one ref
    one = pd.DataFrame([dict(t_start_s=5.05, leg="R", knee_peak_deg=60.0, knee_rom_deg=1.0)])
    t2, u2 = ks.compare_scalars(two, one)
    assert t2.at["knee_peak_deg", "n"] == 1 and np.isclose(t2.at["knee_peak_deg", "bias"], 1.0) and u2["imu"] == 1
    src = "".join(p.read_text() for p in (ROOT / "src").glob("*.py") if p.name != "02_knee_symmetry_analysis.py")
    for name in UNUSED_REFERENCE_FUNCTIONS:
        assert f"ks.{name}(" not in src, f"{name} is used in src/ now: test it"
    print(f"core reference: xcorr_delay within 2.5 ms for 3 lags; compare_scalars bias / SD / limits, one-to-one pairing; "
          f"not used by src/ (listed, not tested): {', '.join(UNUSED_REFERENCE_FUNCTIONS)}")

if __name__ == "__main__":
    for test in (test_identical_legs, test_fake_reference, test_still_frac, test_pilot_real_session,
                 test_sts_golden, test_sts_protocols, test_sts_empty_block, test_knee_swing,
                 test_sts_left_right, test_knee_wrap, test_block_jumps, test_pose_window, test_rep_search,
                 test_rep_def_standing, test_hip_pairing_tiebreak, test_vicon_reference, test_vicon_csv_consistency,
                 test_day_consistency, test_core_reference, test_results_notebook):
        test()
        print(f"PASS {test.__name__}\n")
