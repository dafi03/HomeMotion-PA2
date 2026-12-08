"""Golden snapshot of today's results, taken BEFORE the report restructure (2026-11-05). Run once from the repo root:

    .venv/bin/python tests/make_golden.py            # refuses to overwrite an existing snapshot
    .venv/bin/python tests/make_golden.py --force    # only if you really want a new snapshot

What it stores in tests/golden/ (all outputs go to a temp folder first; nothing in data/ is written):
  02a_<stem>/   every DataFrame/Series left by cells 0-22 of notebooks/02a_Pilot.ipynb (chapters 1-7) as CSV (the
                input copies raw/clean only as a content hash), and the sha256 of each file chapter 7 writes. Run on
                02a's own session and on the test session.
  pilot_<X>/    every CSV that pilot_blocks.analyse_session writes for the sit-to-stand pilots A, B, C, plus the
                recorder pre-check replay (precheck_values, jump sync).
  pilot_compare.csv, pilot_directions.csv   compare_sessions(A, B, C) and fault_directions(A, B), as in 02a cell 48.
  MANIFEST.json  date, sha256 of the source files, package versions, run times.

    .venv/bin/python tests/make_golden.py --sts      # sit-to-stand snapshot only (own folder, own guard)

  sts_<stem>/   every CSV that notebook 02c writes when run top to bottom on <stem> (default hub except DATA_DIR,
                RECORDINGS, OUT_ROOT; FAULT_SITES = STS_GOLDEN_SITES), taken 2026-11-07 before the protocol-robustness
                changes and regenerated once on 2026-11-27 for the standing repetition cycle (REP_DEF "standing",
                MIN_REP_S 1.2 s); MANIFEST.json.
"""
import hashlib
import importlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd
import scipy
import matplotlib

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
sys.path.insert(0, str(ROOT / "src"))
RAW = ROOT / "data" / "raw"
PILOTS = {"C": "session_20261104_152219_subject01", "A": "session_20261104_160221_subject01",
          "B": "session_20261104_160905_subject01"}
NB_02A_SESSIONS = [("session_20261011_155249_subject01", RAW, {}),                       # 02a's own session
                   ("session_20261008_151612_subject01", RAW / "old", {"SELECTED_EXERCISE": "all"})]  # test session
LAST_02A_CELL = 22          # cells 0-22 = chapters 1-7; cell 23 starts section 8
INPUT_FRAMES = ("raw", "clean")   # input data, not results


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_02a_chapters(stem, data_dir, out_dir, extra):
    """Execute code cells 0..LAST_02A_CELL of 02a (cwd notebooks/), overrides applied after the config cell."""
    ns = {"display": lambda *a, **k: None}
    overrides = dict(STEM=stem, DATA_DIR=Path(data_dir), OUT_DIR=Path(out_dir), **extra)
    cells = json.loads((ROOT / "notebooks" / "02a_Pilot.ipynb").read_text())["cells"][:LAST_02A_CELL + 1]
    cwd = os.getcwd()
    os.chdir(ROOT / "notebooks")
    try:
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            src = "".join(line for line in cell["source"] if not line.startswith("%"))
            exec(src, ns)
            if "STEM: str" in src:
                ns.update(overrides)
            ns["display"] = lambda *a, **k: None
    finally:
        os.chdir(cwd)
        import matplotlib.pyplot as plt
        plt.close("all")
    return ns


STS_STEM = "session_20261106_144421_subject01"
# FAULT_SITES of the snapshot (the 02c hub defaults of 2026-11-07); the snapshot is taken and compared with these
STS_GOLDEN_SITES = {"valgus_R": ["hip_add_R"], "shift_R": ["back_front", "knee_flex_R", "knee_flex_L"]}


def run_sts_notebook(data_dir, recordings, out_root, name="02c_MeasurementDay.ipynb", **extra):
    """Execute the code cells of notebook 02b / 02c top to bottom (cwd notebooks/, matplotlib Agg), with DATA_DIR,
    RECORDINGS, OUT_ROOT (and ``extra``) overridden right after the hub cell. Returns (namespace, printed text)."""
    import contextlib
    import io
    import warnings
    import matplotlib.pyplot as plt
    ns, buf = {}, io.StringIO()
    overrides = dict(DATA_DIR=Path(data_dir), RECORDINGS=list(recordings), OUT_ROOT=Path(out_root), **extra)
    cwd = os.getcwd()
    os.chdir(ROOT / "notebooks")
    try:
        with contextlib.redirect_stdout(buf), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)                  # Agg: "cannot be shown"
            plt.rcParams["figure.max_open_warning"] = 0                    # Agg does not close figures in show()
            for cell in json.loads((ROOT / "notebooks" / name).read_text())["cells"]:
                if cell["cell_type"] != "code":
                    continue
                src = "".join(line for line in cell["source"] if not line.startswith("%"))
                exec(src, ns)
                if "RECORDINGS = [" in src:
                    ns.update(overrides)
    finally:
        os.chdir(cwd)
        plt.close("all")
    return ns, buf.getvalue()


def main_sts(force=False):
    dst = GOLDEN / f"sts_{STS_STEM}"
    if dst.exists() and not force:
        sys.exit(f"{dst} already exists; not overwriting (use --sts --force).")
    if dst.exists():
        shutil.rmtree(dst)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        run_sts_notebook(RAW, [STS_STEM], tmp, FAULT_SITES=STS_GOLDEN_SITES)
        dst.mkdir(parents=True)
        files = sorted((Path(tmp) / STS_STEM).glob("*.csv"))
        for f in files:
            shutil.copy2(f, dst / f.name)
    sources = sorted([*(ROOT / "src").glob("*.py"), ROOT / "notebooks" / "02c_MeasurementDay.ipynb"])
    (dst / "MANIFEST.json").write_text(json.dumps(dict(
        taken="2026-11-27, regenerated once for the standing repetition cycle (REP_DEF 'standing', MIN_REP_S 1.2 s; "
              "first snapshot 2026-11-07, before the protocol-robustness changes)",
        stem=STS_STEM, files=len(files), source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in sources},
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__), run_s=round(time.time() - t0, 1)), indent=2))
    print(f"sit-to-stand snapshot: {len(files)} CSV files in {dst}")


def main(force=False):
    if GOLDEN.exists() and any(GOLDEN.iterdir()) and not force:
        sys.exit(f"{GOLDEN} already exists; not overwriting (use --force).")
    if GOLDEN.exists():
        shutil.rmtree(GOLDEN)
    GOLDEN.mkdir(parents=True)
    times = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for stem, data_dir, extra in NB_02A_SESSIONS:
            t0 = time.time()
            out = tmp / f"02a_{stem}"
            out.mkdir()
            ns = run_02a_chapters(stem, data_dir, out, extra)
            dst = GOLDEN / f"02a_{stem}"
            dst.mkdir()
            frames = sorted(k for k, v in ns.items() if isinstance(v, (pd.DataFrame, pd.Series)) and not k.startswith("_"))
            inputs = {}
            for k in frames:
                if k in INPUT_FRAMES:      # copies of the raw input (25 MB each): store a content hash only
                    inputs[k] = hashlib.sha256(ns[k].to_csv().encode()).hexdigest()
                else:
                    ns[k].to_csv(dst / f"{k}.csv")
            (dst / "input_frames_sha256.json").write_text(json.dumps(inputs, indent=2))
            (dst / "written_files_sha256.json").write_text(json.dumps(
                {p.name: sha256(p) for p in sorted(out.iterdir())}, indent=2))
            times[f"02a {stem}"] = round(time.time() - t0, 1)
            print(f"02a {stem}: {len(frames)} tables, {len(list(out.iterdir()))} written files, {times[f'02a {stem}']} s")

        pb = importlib.import_module("pilot_blocks")
        results = {}
        for name, stem in PILOTS.items():
            t0 = time.time()
            out = tmp / f"pilot_{name}"
            results[name] = pb.analyse_session(RAW, stem, out, name=name)
            dst = GOLDEN / f"pilot_{name}"
            dst.mkdir()
            for p in sorted(out.glob("*.csv")):
                shutil.copy2(p, dst / p.name)
            pb.precheck_values(RAW, stem).to_csv(dst / "precheck_values_jump.csv")
            times[f"pilot {name}"] = round(time.time() - t0, 1)
            print(f"pilot {name} ({stem}): {len(list(dst.iterdir()))} CSV files, {times[f'pilot {name}']} s")
        t0 = time.time()
        pb.compare_sessions({k: results[k] for k in ("A", "B", "C")}, {k: RAW for k in "ABC"}).to_csv(
            GOLDEN / "pilot_compare.csv")
        pb.fault_directions({k: results[k] for k in ("A", "B")}).to_csv(GOLDEN / "pilot_directions.csv")
        times["compare + directions"] = round(time.time() - t0, 1)

    sources = sorted([*(ROOT / "src").glob("*.py"), ROOT / "notebooks" / "02a_Pilot.ipynb", ROOT / "tests" / "make_golden.py"])
    (GOLDEN / "MANIFEST.json").write_text(json.dumps(dict(
        taken="2026-11-05, before the report restructure", pilots=PILOTS,
        sessions_02a=[s for s, _, _ in NB_02A_SESSIONS], cells_02a=f"0-{LAST_02A_CELL}",
        source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in sources},
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__, matplotlib=matplotlib.__version__),
        run_s=times), indent=2))
    print("golden snapshot written to", GOLDEN)


if __name__ == "__main__":
    if "--sts" in sys.argv:
        main_sts(force="--force" in sys.argv)
    else:
        main(force="--force" in sys.argv)
