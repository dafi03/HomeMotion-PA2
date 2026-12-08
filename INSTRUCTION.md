# HomeMotion (PA2): instructions for a new developer or coding agent

IMU-based knee and hip kinematics for movement-symmetry analysis. ZHAW project work PA2, 2026. The analysis is
**frozen** (thesis submitted): treat every default and setting as fixed unless a change is intended and evaluated.
All numbers below come from the code or from the saved 02c outputs in `data/analysis/` (verified 2026-12-06).

---

## 1. What the project is

Five Movesense IMUs (accelerometer + gyroscope, 104 Hz, BLE) are strapped to the lower back (`pelvis`, sacrum),
both thighs (`femur_R`, `femur_L`) and both shanks (`tibia_R`, `tibia_L`). A recorder (notebook 01) streams all five
in one continuous session with a protocol of sync jumps, a static standing pose, a functional knee calibration per
leg and sit-to-stand blocks (normal and deliberately faulty: weight shift, pelvic drop, reduced knee flexion, knee
valgus). The analysis synchronises the sensor clocks, finds each knee's hinge axis, computes knee flexion, 3-DOF hip
angles and lower-back tilt, detects the repetitions, and derives per-repetition metrics, a left/right Symmetry Index
(SI) and a fault-vs-normal comparison against a noise floor. On 26 Nov 2026 two subjects were recorded together with
a Vicon system (Plug-in Gait), which serves as the reference for the validation.

**What it found** (26 Nov, 2 subjects, `data/analysis/<stem>/vicon/`, `across_recordings/`):

- Knee flexion curves agree with Vicon: median r 0.98-0.99, RMSE (offset removed) 4.6-7.3 deg; hip flexion curves
  r 1.00, RMSE 3.7-6.3 deg (blocks whose hip is flagged as implausible left out).
- Per repetition the IMU knee is smaller than Vicon's on the left: pooled knee ROM L bias -10.4 deg (limits -22.4 to
  1.5), knee peak L -13.4 deg; hip ROM R bias +11.0 deg (2.0 to 20.0).
- Fault blocks: at the 9 validated expected sites per subject the IMU change is beyond its noise floor in 8 (subject
  1) and 6 (subject 2); the direction agrees with Vicon in 9 of 9 and 3 of 9 sites.
- Knee ROM SI has the same sign as Vicon's in 7 of 9 blocks (subject 1) but only 3 of 9 (subject 2).
- IMU-Vicon latency after the jump alignment: median knee lag 34.4 ms (subject 1) and 27.0 ms (subject 2).

**What does not work:**

- Hip adduction and rotation: no magnetometer data, so the relative heading (rotation about the vertical) of pelvis
  and thigh drifts (between -165 and +175 deg at the block starts for subject 1's right hip). Agreement with Vicon is
  poor (median r 0.01-0.89); marked "not validated", kept out of all verdicts. Hip adduction as a valgus proxy is not
  supported (per-rep r -0.35 to 0.56).
- Absolute angles: every angle is 0 in a standing pose; knee peaks depend on that zero (the knee is offset after the
  jumps), only ROM is robust.
- Symmetry when the two legs have different errors: an SI is a difference of two small numbers, so a leg-specific
  error (e.g. a compressed knee angle from a poor calibration, a hip turned over by heading drift) dominates it.
  Hip SI is marked "not validated"; subject 2's knee SI disagrees with Vicon's sign in most blocks.

---

## 2. Repository map

| Path | What it is |
|---|---|
| `README.md` | landing page |
| `INSTRUCTION.md` | this file |
| `requirements.txt` | unpinned package list (historical; `scikit-learn` is listed but not imported) |
| `requirements_pinned.txt` | the versions that produced the frozen results (Python 3.13.9) |
| `LICENSE` | currently contains the MIT licence text; the licence is still to be decided (README) |
| `src/00_sensor_connection.py` | BLE layer: scan, Movesense GATT SensorData protocol, packet decoding, CSV writer (notebook 00) |
| `src/01_session_recording.py` | recorder: one session of 5 sensors, timed or manual phases, pre-exercise check, `sanity_check`, `plot_overview`, `load_session` |
| `src/02_knee_symmetry_analysis.py` | analysis core ("ks"): loading, integrity, sync, knee axis + angle, hip angles, lower-back tilt, repetitions, metrics, SI, quality gate (`GATE`), reference comparison helpers |
| `src/pilot_blocks.py` | block analysis of sit-to-stand recordings ("pb"): block table, repetitions per block, block metrics, noise floor, pose windows, hip heading drift and re-zero, jump sync before every block |
| `src/sts_report.py` | 02b/02c report ("sr"): settings (`SETTINGS_DEFAULT`), calibration table, block tables, fault comparison, symmetry, hip plausibility, across recordings, Vicon section wrapper |
| `src/vicon.py` | Vicon Nexus CSV loader, jump alignment, resampling, curve / Bland-Altman / SI / fault / valgus comparison |
| `src/vicon_names.py` | matches Vicon file names (lab's naming, typos included) to protocol phases |
| `src/results_figures.py` | tables and the five thesis figures of notebook 03 (reads saved CSVs only) |
| `src/diag_hinge.py` | stand-alone diagnostics (synthetic hinge tests, sync methods); `load_real` is used by `pb.precheck_values` |
| `notebooks/00_Sensor_Connection.ipynb` | BLE connection / readiness test with real sensors |
| `notebooks/01_Session_Recording.ipynb` | records a session (needs the sensors) |
| `notebooks/02a_Pilot.ipynb` | development pilot: one squat / lunge session, quality gate |
| `notebooks/02b_SitToStand.ipynb` | 4-block sit-to-stand recording of 6 Nov (`session_20261106_144421_subject01`) |
| `notebooks/02c_MeasurementDay.ipynb` | the measurement day (26 Nov, 9 blocks, 2 subjects) incl. section 5 Vicon |
| `notebooks/03_Results.ipynb` | results summary; reads only the 02c CSVs; writes the thesis figures |
| `tests/test_symmetry.py`, `tests/test_recorder.py` | plain-assert tests (run as scripts) |
| `tests/make_golden.py`, `tests/golden/` | golden-snapshot generator and the snapshot |
| `Figures/results/` | `fig1_bland_altman.pdf` ... `fig5_valgus.pdf` (written by notebook 03) |
| `Figures/thesis/`, `Figures/homemotion_workflow_v3.pdf` | further thesis figures: two fault-comparison plots (`compare_block<n>_<label>_sites.png`, the plot type `sr` writes in 02b/02c) and the workflow diagram |
| `documentation/03_Measurement_Sessions_25_26_Nov.md` | factual record of the dress rehearsal (25 Nov) and the measurement day (26 Nov): sessions, deviations, settings, results tables, limitations |
| `data/` | inputs and outputs (section 3); in the repository only the two example sessions |

Module dependencies: `pilot_blocks` imports the core; `sts_report` imports `pilot_blocks` and, inside functions,
`01_session_recording` (which imports `00_sensor_connection` and therefore `bleak`) and `vicon`. Module names
starting with a digit are loaded with `importlib.import_module("02_knee_symmetry_analysis")`; the notebooks put
`../src` on `sys.path` and must run with `notebooks/` as the working directory.

**Order of the notebooks.** 00 (once per sensor set) -> 01 (record) -> 02c (analyse; 02a / 02b are earlier stages
of the same pipeline) -> 03 (summary). For the frozen results only 02c and 03 matter.

| Notebook | Inputs | Outputs |
|---|---|---|
| 00 | live sensors | `data/raw/imu_<YYYYmmdd_HHMMSS>_104Hz.csv` + `.png` |
| 01 | live sensors | `data/raw/<stem>.csv`, `<stem>_events.csv`, `<stem>_meta.json` |
| 02a | `data/raw/<stem>.*` | `<stem>_axes.json`, `_angles.csv`, `_hip_angles.csv`, `_metrics.csv` written into **`data/raw/`** (`OUT_DIR = DATA_DIR`) |
| 02b / 02c | `data/raw/<stem>.*`, 02c also `data/Vicon/sub1`, `sub2` | `data/analysis/<stem>/` (CSV, PNG), `<stem>/vicon/`, `data/analysis/across_recordings/` |
| 03 | `data/analysis/` (02c CSVs) | `Figures/results/fig1-fig5.pdf` |

`<stem>` = `session_<YYYYmmdd>_<HHMMSS>_<subject>`, e.g. `session_20261126_090004_subject01`.

---

## 3. Data

**Per session three files** in `data/raw/` (written by `hb.record_session`):

- `<stem>.csv`: one row per sample: `role` (pelvis, femur_R, tibia_R, femur_L, tibia_L), `sensor_name`
  (`Movesense <serial>`), `pc_timestamp` (ISO, PC clock at packet arrival), `sensor_timestamp_ms` (sensor clock; the
  8 samples of a BLE batch are interpolated), `acc_x/y/z` (m/s^2), `gyro_x/y/z` (deg/s).
- `<stem>_events.csv`: one row per phase: `phase`, `start`, `end` (ISO, PC clock), `planned_s`, `instruction`,
  `origin` (planned / auto_pose / check / ...), `vicon_file`. Phase names drive the analysis: `pre_roll` (dropped on
  loading), `sync_start` / `sync_end` (jumps), `static_pose` (zero reference), `calib_right` / `calib_left` (knee
  axes), `swing_right` / `swing_left` (knee sign), `static_pose_<n>`, `check`, `sit_to_stand*` (blocks; labels
  from the name: `sit_to_stand_normal_pre` -> normal, `sit_to_stand_shift_L` -> shift_L, ...), `squat` / `lunge`
  (02a). A repeated phase keeps its earlier attempt as `discarded_<name>`, which no analysis step uses.
- `<stem>_meta.json`: `subject`, `sampling_rate_hz`, `prep_s`, `sensor_map`, `sensor_addresses`,
  `skipped_messages`, `connection_lost`, `phases` (the plan), `aborted`, `pre_roll`, `pre_check` (status per
  check), `pre_check_failed`, `pre_check_rel_rms`, `connection_events`, `stream_stalls`, `manual`, `countdown_s`,
  `pose_s`, `vicon_files`, `vicon_attempts`, `recorded`, `actions` (older files have fewer keys).

**Vicon** (02c section 5): Nexus CSV exports, "Model Outputs" section, 240 Hz, Plug-in Gait angles, one file per
movement, in `data/Vicon/sub1/` and `data/Vicon/sub2/` (the hub says `../data/vicon`; this works only on a
case-insensitive file system such as macOS' default).

**What is in the repository.** Participant data are not public for privacy reasons. The only data in the
repository are two example sessions, the author's own pilot data, each with all its files:
`data/raw/session_20261011_155249_subject01*` (11 Oct; 02a's session, with its 02a outputs `_axes.json`,
`_angles.csv`, `_hip_angles.csv`, `_metrics.csv`) and `data/raw/old/session_20261008_151612_subject01*` (8 Oct; test
session of `test_pilot_real_session` and the golden snapshot). Not in the repository (`.gitignore`): every other
session in `data/raw/` (raw CSVs, events and `_meta.json` files), `data/analysis/` (all 02b/02c outputs, including
the `sync_note.txt` files) and `data/Vicon/` (reference data of the lab group). Place them at the paths above to
rerun 02b / 02c / 03.

---

## 4. The pipeline (02c), step by step

Entry point: `sr.analyse(DATA_DIR, stem, OUT_ROOT / stem, labels, AFFECTED, hip_rezero=HIP_REZERO,
settings=SETTINGS.get(stem))` -> `pb.analyse_session` -> `pb.load_pilot` -> core functions. Time is in s since the
first sample after the approval (`pre_roll` dropped by `ks.prepare_session`).

1. **Load and integrity** - `ks.load_session`, `ks.check_integrity(raw, fs, acc_limit=16 g, gyro_limit=2000 deg/s,
   max_gap_s=0.1)`: a frame is dropped if a value is missing / out of range or the sensor clock repeats or runs
   backwards. `pb.last_calibration` renames earlier calibration attempts to `discarded_*`.
2. **Synchronisation** - `ks.synchronise(clean, events, fs, ref_role="pelvis", margin_s=1.5, max_gap_s=0.1,
   shank_sync, extra_windows=(), fit="two_point")`. (a) Coarse: sensor clock -> PC clock with the 5th percentile
   of `t_pc - t_sensor` over the first sample of each batch. (b) Fine: delay of every sensor against the pelvis by
   cross-correlation (`ks.xcorr_delay`, max lag 0.6 s, parabolic sub-sample peak) of the jump signal
   (`ks.jump_signal`: |acc| deviation from its median, Gaussian smoothing sigma 4 samples) in `sync_start` and
   `sync_end` +- 1.5 s. (c) Clock drift: the line through the two delays (`drift_ppm`); every channel is resampled
   onto one uniform grid at `fs`; grid frames inside a gap > 0.1 s of any sensor are invalid. 02b/02c use
   `shank_sync="thigh"` (`sr.SHANK_SYNC`: each shank takes its thigh's delay); 02a uses the default `"jump"`.
   With `SYNC_POINTS="all_jumps"` (`pb.find_block_jumps` + `pb.block_jump_sync`) the 3 jumps before every block
   become extra sync windows and the drift is the least-squares line through all sets (`fit="line"`). Jumps: pelvis
   |acc| < 4 m/s^2 for >= 0.15 s, flights within 2.5 s form a set, 3 per set, window margin 1.5 s, at least 6 s
   (`pb.JUMPS`). Applied only if every set is < 10 ms off the line (at most 2 block sets dropped; sync_start /
   sync_end may not be dropped) and the two fits differ by <= 5 ms over the session (`pb.SYNC_GATE`); else the
   start/end result is kept and `sync_note.txt` says why.
3. **Knee axis** - `ks.estimate_knee_axis(g_femur, g_tibia, fs, min_rate=0.5)` on the leg's calibration phase
   (trimmed 1 s): gyros low-passed at 15 Hz; samples where neither segment turns faster than 0.5 rad/s are ignored
   (all used if fewer than 50 remain). Shank axis `j2` = dominant rotation axis (first singular vector); thigh axis
   `j1` = closed-form least-squares solution of the hinge constraint ||g1 x j1|| = ||g2 x j2|| (linear in j1 j1^T,
   `ks.axis_from_constraint`). No iterative Seel optimisation in the pipeline (`estimate_knee_axis_joint` exists as
   the option `axis_method="joint"`, not used). Quality: `rel_rms` = RMS of the constraint mismatch / mean
   perpendicular rotation (`excitation_rad_s`). `KNEE_AXES="blocks"` (axes from the normal blocks) was rejected.
4. **Knee angle** - `ks.knee_angle(..., tau_s=2.0)`: complementary filter. Gyro part = integral of g1.j1 - g2.j2
   (bias removed in `static_pose`); accelerometer part = angle of gravity in the joint plane (accelerations
   low-passed at 3 Hz); first-order zero-phase low-pass of the accelerometer angle plus high-pass of the gyro angle at
   fc = 1 / (2 pi tau) = 0.08 Hz. 0 deg in `static_pose`. Sign (`ks.signed_knee_angle`, `hyperext_deg=10`): both
   signs of j2 are tried; the one that hyper-extends beyond 10 deg least is kept, in the exercise part, else in the
   straight-leg swings `swing_*`. `KNEE_WRAP=True` removes whole-turn slips of the accelerometer angle (`ks.acc_turn_slips`,
   crossings closer than 2 s form one event; only net turns are removed).
5. **Hip angles** - `ks.hip_quality` / `ks.hip_angles`: hip flexion axes = dominant gyro axes of pelvis and thigh in
   the hip calibration phase (`sit_to_stand`, `squat` or `exercise`, else the first block). Anatomical frames from
   gravity in `static_pose` (y up, z = flexion axis). Relative orientation `ks.relative_orientation`: gyro
   integration of both sensors plus a gravity tilt correction with weight T / (tau + T), tau = 2 s, lowered when
   |acc| deviates from g (Gaussian, sigma 2 m/s^2). Rotation about the vertical is **not** corrected. Euler ZXY
   (ISB): flexion, adduction, internal rotation; left side mirrored. The relative sign of the two axes ("pairing"):
   the one with the smaller gravity tilt error (`"auto"`); with `HIP_PAIRING="tiebreak"`, below the gate
   `GATE["min_pairing_ratio"] = 1.3` the pairing that passes more of two rules in the blocks decides (hip flexion
   95th percentile > 40 deg; positive correlation with the knee; `ks.HIP_TIEBREAK`).
6. **Lower-back tilt** - `ks.lower_back_tilt`: same filter with a virtual upright sensor; sagittal (forward +) and
   frontal (right +) tilt of the sacrum sensor, 0 in `static_pose`. It is lower-back tilt, **not** pelvic obliquity.
7. **Hip heading re-zero** - `sr.rezeroed` -> `pb.hip_rezero_heading(ctx, windows, max_deg)`. Window per block: the
   pose window (`POSE_WINDOW`) of the last standing `static_pose*` before the block (`sr.rezero_windows`). There the
   mean hip rotation is compared with `static_pose` (identity), and its component about the pelvis vertical (y axis)
   is removed from the finished hip rotation H(t) from that window until the next window; angles re-extracted (ZXY),
   block metrics recomputed. The filter state is never reset, so the heading removed is the **total** drift since
   `static_pose`. `HIP_REZERO="per_block"`: a block whose |heading| >= `HIP_REZERO_MAX_DEG` (90 deg) is not
   re-zeroed (correction 0 for it). A block without a sample in its window keeps the previous correction.
8. **Pose windows** - `pb.pose_windows`: `"last"` = last 2 s of each pose; `"stillest"` = the longest window of
   1-2 s (steps 0.25 s) whose stillness (max over sensors of |gyro|, 0.25 s moving mean) stays < 10 deg/s, lowest
   mean wins; else the 1 s window with the lowest mean (`pb.POSE_STILL`).
9. **Repetitions** - `pb.block_reps` -> `ks.find_sit_stand_reps` on the mean of both knees in each block window
   (`REP_SEARCH="pose"`: the window starts at the pose before the block). Zones from the 2nd-98th percentile of the
   window: seated >= 85 %, standing <= 15 % of the range (`ks.STS`). `REP_DEF="standing"`: standing -> seated ->
   standing; ends moved to where the knee speed (4 Hz low-pass) falls below 10 % of the repetition's peak; shorter
   than `MIN_REP_S` = 1.2 s is not a repetition (core default 1.5 s). Flags (`pb.FLAGS`): short (< `MIN_REP_S`),
   long (> 8 s), within 2 s of the block end or start, not starting standing; flagged reps are still counted.
   02a (squat / lunge): flexion peaks >= 30 deg, prominence 20 deg, 1.5 s apart (`ks.REP`, `find_peaks_deg`).
10. **Metrics and symmetry** - `pb.block_metrics` -> `ks.exercise_metrics` per block (same windows for both legs):
    per rep `knee_peak_deg`, `knee_rom_deg`, `hip_peak_deg`, `hip_rom_deg`, `hip_add_peak_deg`,
    `back_sag_peak_deg`, `back_front_peak_deg` (signed extreme), `knee_vel_peak_dps` (6 Hz low-pass), `rise_s`,
    `duration_s`, `sparc` (fc 10 Hz, threshold 0.05). SI = 100 (A - B) / mean(A, B) with A = `AFFECTED` = "R"
    (Siebers et al. 2021, Eq. 1) for `SI_METRICS`; curve index = 100 mean|cA - cB| / (0.5 (range cA + range cB))
    of the mean 101-point knee / hip flexion curves.
11. **Hip plausibility** - `sr.hip_validity(res, HIP_ROM_MIN_FRAC, HIP_KNEE_MIN_R)`: a block's hip is "not valid"
    if its ROM < 0.6 x the same hip's median ROM over all blocks, or its hip-knee flexion correlation over the block
    < 0.5. Flagged blocks are left out of the hip SI, hip rows of the comparison, the across-recordings plot and the
    pooled Bland-Altman. 26 Nov: subject 1 R block 1 (knee r -0.99), subject 2 L block 9 (ROM ratio 0.54).
12. **Noise floor and fault comparison** - `sr.comparison_table(res, FAULT_SITES)`: each fault block against the
    pooled reps of the normal blocks; noise floor = last normal - first normal block; "beyond noise" = |difference|
    > |noise floor|; p = Welch's t-test on the per-rep values; extra columns with the normal value interpolated in
    time. `FAULT_SITES` (hub) lists the quantities where a fault is expected; `NOT_VALIDATED` quantities get the
    `verdict` "not validated (IMU-Vicon agreement poor)". Needs >= 2 normal blocks.
13. **Quality checks** - `ks.session_checks` with `ks.GATE` (rules of thumb, not validated limits): jump correlation
    >= 0.7; knee excitation >= 0.8 rad/s; knee `rel_rms` <= 0.5 and R-L difference <= 0.15; knee sign margin chosen
    <= 0.05, other >= 0.1; standing-pose |angle| <= 5 deg; sensor tilt change <= 5 deg (warning only); hip axis
    dominance >= 0.85; hip axis vs knee axis <= 15 deg; hip pairing ratio >= 1.3. 02c shows them in
    `calibration.csv` (`sr.calibration_table`). The recorder runs the same checks before the exercise
    (`ks.pre_exercise_check`, stage "pre"; it asks to act when knee `rel_rms` > 0.8, `REL_RMS_ACT`). The knee
    swing check (`sr.knee_swing`, display only, warning below 0.9) is the slope of the analysis knee angle against
    the accelerometer-only knee angle on still samples (< 30 deg/s).
14. **Vicon alignment and agreement** - `sr.show_vicon` -> `vicon.compare`. Files matched to blocks by name
    (`vicon_names`; the highest attempt counts). Vicon flights from the pelvis marker height (vertical acceleration
    < -0.7 g for >= 0.15 s; force-plate flights as a check); offset = mean difference of the mid-flight times of the
    3 jumps before the block (`vicon.align_trial`). Per subject the median knee lag (cross-correlation of the knee
    flexion velocities, 6 Hz, max 0.5 s) is subtracted. Vicon angles: gaps <= 0.1 s interpolated, 15 Hz low-pass,
    interpolated onto the analysis grid (`vicon.on_grid`). Both systems zeroed at the stillest window of the pose
    before each block. Mapping (`vicon.JOINTS`): knee / hip angles X, Y, Z; lower-back sagittal = RPelvisAngles X,
    frontal = **-RPelvisAngles Y** (by the Plug-in Gait definition). Outputs: curve r / RMSE, Bland-Altman per rep
    (reps paired by start time within 0.5 s, `ks.compare_scalars`, limits bias +- 1.96 SD), SI side by side, SI
    change, fault direction, valgus proxy, pooled tables in `across_recordings/`.

---

## 5. Settings

Per recording in the 02c hub cell (`SETTINGS`), merged with `sr.SETTINGS_DEFAULT`; an unknown key raises.

| Setting | Meaning | Default | 26 Nov (090004, 100340) |
|---|---|---|---|
| `KNEE_WRAP` | remove whole-turn slips of the knee accelerometer angle | False | True |
| `SYNC_POINTS` | `"start_end"` or `"all_jumps"` (step 2) | "start_end" | "all_jumps" |
| `POSE_WINDOW` | `"last"` 2 s or `"stillest"` window of each pose (pose checks, re-zero) | "last" | "stillest" |
| `REP_SEARCH` | `"block"` or `"pose"`: search reps from the pose before each block | "block" | "pose" |
| `REP_DEF` | `"standing"` or `"seated"` repetition cycle | "standing" | "standing" |
| `MIN_REP_S` | shortest repetition (s) and "too short" flag | 1.2 | 1.2 |
| `KNEE_AXES` | `"calibration"` or `"blocks"` | "calibration" | "calibration" |
| `HIP_PAIRING` | `"auto"` or `"tiebreak"` | "auto" | "tiebreak" |
| `HIP_REZERO` | None (= hub `HIP_REZERO`), False, True, `"per_block"` | None (hub: True) | "per_block" |
| `HIP_REZERO_MAX_DEG` | limit for `"per_block"` (deg) | 90.0 | 90.0 |
| `HIP_ROM_MIN_FRAC` | hip plausibility, ROM rule; None = off | None | 0.6 |
| `HIP_KNEE_MIN_R` | hip plausibility, knee rule; None = off | None | 0.5 |
| `NOT_VALIDATED` | quantity prefixes shown but kept out of verdicts | () | ("hip_add", "hip_abd", "hip_rot", "SI hip") |

Other hub values: `AFFECTED = "R"` (SI is right vs left for every block), `HIP_REZERO = True`, `VICON = True`,
`VICON_FOLDERS` (090004 -> `sub1`, 100340 -> `sub2`), `FAULT_SITES` (shift_L/R: back_front, both knee_flex,
hip_abd of the unloaded leg; pelvic_drop: back_front, both hip_add; reduced_flex_L/R: that knee_flex; valgus_L/R:
that hip_add and hip_rot). A recording with non-default settings gets `settings.csv` in its output folder.
02b uses the defaults for `session_20261106_144421_subject01`, which is also the golden-snapshot recording.

---

## 6. How to run

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements_pinned.txt
```

- Notebooks: open them with `notebooks/` as the working directory (Jupyter does this). Headless, without
  overwriting the notebook: `.venv/bin/jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=-1
  --output-dir /tmp/out notebooks/02c_MeasurementDay.ipynb`. Note that 02b/02c then still write their CSV/PNG into
  `data/analysis/` and 03 into `Figures/results/` (paths in the first code cell).
- Runtimes measured on the author's laptop (Apple Silicon): 02b 23 s, 02c 3 min 17 s, 03 4 s.
- 00 and 01 need the Movesense sensors and Bluetooth; audio cues are macOS only. Firmware must be >= 2.3.x (2.1.3
  does not offer the GATT SensorData service: connects, 0 samples); `00_sensor_connection.GSP_UUID_SETS` tries the
  documented `34802252-...` service first. One IMU message (8 samples) is split into BLE packets of type 0x02 +
  0x03 and decoded only when complete. `SENSOR_MAP` (notebook 01) maps roles to the last digits of the serials.
  Recording on the measurement day: `MANUAL = True` (Enter starts / ends each phase; `r` repeat, `s` skip,
  `c` recalibrate, `n <text>` note, `q` to the end jumps), see the docstring of `hb.record_session`.
- Tests (from the repository root; plain asserts, no pytest):

```bash
.venv/bin/python tests/test_symmetry.py        # core, 02a/02c on real data, golden snapshot, Vicon, 03 (≈ 5 min)
.venv/bin/python tests/test_recorder.py        # recorder with fake BLE streams + replays (≈ 4 min)
.venv/bin/python tests/test_recorder.py fast   # without the slow replays (about 20 s)
```

  Tests whose data are missing print `SKIP` and pass. On a fresh clone (only the two example sessions) both
  scripts pass: in `test_symmetry.py` 15 of the 20 tests skip their data part (6 Nov, 26 Nov, `data/analysis/`),
  in `test_recorder.py` 4 of the 14 (6 Nov). Both scripts check that nothing under `data/` was written
  (`raw_snapshot`).
- Golden snapshot: `test_sts_golden` reruns 02c on `session_20261106_144421_subject01` and compares every CSV with
  `tests/golden/sts_session_20261106_144421_subject01/` (same files, same text). The other folders of
  `tests/golden/` (02a chapters, pilots A/B/C) are not compared by a test; to check them, regenerate into a copy of
  the repository with `tests/make_golden.py --force` and diff (needs the 4 Nov raw files). Never run
  `make_golden.py --force` / `--sts --force` in the working repository unless a change of the snapshot is intended.

---

## 7. Design decisions and known limitations (read before changing anything)

- **The knee is a pure hinge**: one axis per leg, no varus/valgus or tibial rotation. A poor calibration compresses
  the knee angle (subject 1: knee swing 0.81-0.89 on the right, marked `vicon.MARKED`).
- **Angles are relative to a standing pose**, not anatomical zero; the knee carries an offset after the jumps
  (up to 14.3 deg in the poses). Prefer ROM to peaks.
- **The hip re-zero subtracts the heading from the finished angles** (H(t) rotated about the pelvis vertical); the
  filter state is not reset. The 90 deg limit therefore applies to the total drift since `static_pose`, and it does
  not protect every block: subject 1 R block 1 (-78 deg) was re-zeroed and turned over; the knee rule caught it.
- **The knee swing check is not independent of the calibration**: the "gravity" knee angle uses the same knee axes,
  so it detects compression of the fused angle relative to the accelerometer, not a wrong axis.
- **The plausibility rules are heuristics** chosen without reference data; a hip that is wrong in most of its blocks
  shifts its own median.
- **Thresholds in `GATE` are rules of thumb** from the first sessions, not validated limits.
- **Two subjects, one session each**: p-values are descriptive. The IMU-Vicon latency (~30 ms) is unexplained and
  removed per subject for the comparison only.
- **Lower-back frontal tilt is not pelvic obliquity** (sacrum sensor: lumbar side-bending and soft tissue included).
- **Recording**: timestamps within a batch of 8 are interpolated; lost batches are found only afterwards.
- Not used by the 02c pipeline but kept in the core: `ks.load_reference` (stub, raises `NotImplementedError`),
  `fake_reference`, `align`, `compare_curves`, `symmetry_agreement` (tested by `test_fake_reference`), and the
  options `estimate_knee_axis_joint` (`axis_method="joint"`) and `detect_trials` (sessions without exercise phases).
- `documentation/03_Measurement_Sessions_25_26_Nov.md` records the protocol deviations of 26 Nov (poses cut short,
  jumps before every block, recalibration of subject 1), the rejected options and every result table.

---

## 8. If you want to change something

1. Work on a branch. Run **both** test scripts before every commit that touches `src/` or a notebook's code cells
   (`test_recorder.py` also reruns 02c on the golden recording).
2. **The golden snapshot must stay identical** unless the change is meant to change results. If it is: show the
   before/after numbers (reps and block means), get a decision, then regenerate once with
   `.venv/bin/python tests/make_golden.py --sts --force` and say so in the commit.
3. Add new behaviour behind a parameter / setting whose default reproduces the old result; do not change defaults.
4. Tests and new code must not write into `data/raw/` (the tests check it; note that notebook 02a itself writes
   its four result files there, `OUT_DIR = DATA_DIR`). Do not commit files under `data/analysis/`.

What protects what:

| Area | Tests |
|---|---|
| core metrics, SI, curve index | `test_identical_legs`, `test_still_frac`, `test_fake_reference`, `test_core_reference` |
| 02a end to end | `test_pilot_real_session` (2026-10-08 session, tracked) |
| 02c on the golden recording | `test_sts_golden`, `test_two_calibrations_analysis`, `test_gap_marked_invalid` |
| 02c robustness | `test_sts_protocols`, `test_sts_empty_block`, `test_sts_left_right`, `test_knee_swing` |
| 26 Nov settings | `test_knee_wrap`, `test_block_jumps`, `test_pose_window`, `test_rep_search`, `test_rep_def_standing`, `test_hip_pairing_tiebreak` |
| Vicon and saved outputs | `test_vicon_reference`, `test_vicon_csv_consistency`, `test_day_consistency`, `test_results_notebook` |
| recorder (fake BLE) | `test_recorder.py`: manual / timed modes, pre-check prompt, reconnects, Vicon names, last calibration, replays of 144421 as the 9-block protocol |
