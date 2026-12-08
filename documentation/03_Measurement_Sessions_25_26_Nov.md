# Measurement sessions of 25 and 26 November 2026

A factual record of the dress rehearsal on 25 Nov (self-recordings) and the measurement day on 26 Nov (two subjects).
Every number comes from the raw files (`data/raw/`), the Vicon exports (`data/vicon/`), the 02c outputs
(`data/analysis/`, written by the 02c run of 28 Nov on branch `hip-per-block`) or the commit messages. Where a number is not in any
of these, the text says "not recorded". Statements that come from the operator and are not in the files are marked
"(operator)". Analysis results are those of the analysis freeze (commit `6c2f0d8`, 27 Nov) with the hip and pelvis
decisions of 28 Nov (`HIP_REZERO="per_block"`, the hip plausibility rules `HIP_ROM_MIN_FRAC=0.6` and
`HIP_KNEE_MIN_R=0.5`, pelvis frontal mapping; branches `hip-per-block` and `results-notebook`).

---

## 1. Overview

| Day | Purpose | Location | Operator | Subjects |
|---|---|---|---|---|
| 25 Nov 2026 | Dress rehearsal: test the manual recorder (notebook 01) and the 9-block protocol with real sensors | not recorded | the author, also the subject (self-recordings) | subject01 |
| 26 Nov 2026 | Measurement day: 9-block sit-to-stand protocol with IMU, Vicon and video | ZHAW lab, shared with the Vicon group and the video group (operator) | not recorded | subject01, subject02 |

No personal data are stored; subjects are only `subject01` and `subject02`. Whether `subject01` is the same person on
both days is not recorded.

All sessions of both days. Start = first event (for 142453: first sample); length = first event to last event,
pre-roll included (for 142453: sample span). "Calib." = calibration attempts right / left (a repeated calibration
leaves its first attempt as `discarded_*`).

| Stem | Subject | Start | Length | Mode | Complete / aborted | Calib. R / L | Blocks | End jumps | Used for |
|---|---|---|---|---|---|---|---|---|---|
| `session_20261125_142453_subject01` | not recorded (no meta) | 14:25:01 | 9.3 min (557.8 s) | not recorded | not recorded (CSV only, no events or meta file) | not recorded | not recorded | not recorded | evidence of the slow sensor (§2a) |
| `session_20261125_143707_subject01` | subject01 | 14:37:14 | 2.5 min | timed | aborted after `check` | 1 / 1 | 0 | no | evidence (§2a, §2b) |
| `session_20261125_144625_subject01` | subject01 | 14:46:28 | 3.6 min | timed | aborted after `check` | 1 / 1 | 0 | no | evidence (§2a, §2b) |
| `session_20261125_145506_subject01` | subject01 | 14:55:13 | 0.4 min | manual | aborted in the pre-roll | 0 / 0 | 0 | no | evidence (§2a) |
| `session_20261125_145732_subject01` | subject01 | 14:57:35 | 0.4 min | manual | aborted in the pre-roll | 0 / 0 | 0 | no | evidence (§2a) |
| `session_20261125_150014_subject01` | subject01 | 15:00:44 | 0.3 min | manual | aborted in the pre-roll | 0 / 0 | 0 | no | evidence (§2a) |
| `session_20261125_150501_subject01` | subject01 | 15:05:11 | 0.4 min | manual | aborted in the pre-roll | 0 / 0 | 0 | no | first session with all sensors at full rate (§2a) |
| `session_20261125_150901_subject01` | subject01 | 15:09:06 | 2.2 min | manual | aborted (`abort`) after `static_pose` | 0 / 0 | 0 | no | none |
| `session_20261125_151128_subject01` | subject01 | 15:11:31 | 4.2 min | manual | aborted (`abort`) in `swing_right` | 1 / 0 | 0 | no | none |
| `session_20261125_151556_subject01` | subject01 | 15:15:59 | 9.6 min | manual | complete | 2 / 2 (recalibrated) | 9 | yes | protocol run-through; development of 02c (§2c, §2d) |
| `session_20261126_082757_subject01` | subject01 | 08:28:07 | 0.1 min | manual | aborted (`abort`) in the pre-roll | 0 / 0 | 0 | no | none |
| `session_20261126_090004_subject01` | subject01 | 09:00:07 | 30.3 min (pre-roll 9.0 min) | manual | complete | 2 / 2 (recalibrated at 09:11:19) | 9 | yes | analysis, Vicon comparison |
| `session_20261126_100340_subject02` | subject02 | 10:03:46 | 16.9 min (pre-roll 3.0 min) | manual | complete | 1 / 1 | 9 | yes | analysis, Vicon comparison |

Mode: "manual" = `manual: true` in the meta file (phases started and ended with Enter); "timed" = no `manual` field,
fixed phase durations (§2b).

---

## 2. 25 Nov: dress rehearsal

Goal: test the manual recorder of notebook 01 and the 9-block protocol of the measurement day with the real sensors.

### a. One sensor at ~40 Hz with ~0.9 s gaps

**Symptom.** In six sessions one sensor delivered 36-45 samples per second instead of 104, with gaps of about 0.9 s.
The recorder's pre-check reported "data integrity: FAIL" (143707, 144625).

**Evidence** (sensor clock; connection order = order of the first sample of each sensor):

| Session | Slow sensor (role, unit) | Rate | Gaps > 0.5 s (median length) | Max gap | Connection order of the slow sensor |
|---|---|---|---|---|---|
| 142453 | unit 0564 (no role column) | 38.5 Hz | 396 (0.89 s) | 1050 ms | 5 of 5 |
| 143707 | tibia_R, 1084 | 41.3 Hz | 99 (0.90 s) | 1026 ms | 5 of 5 |
| 144625 | pelvis, 0564 | 44.7 Hz | 140 (0.89 s) | 1021 ms | 2 of 5 |
| 145506 | pelvis, 0564 | 42.6 Hz | 15 (0.91 s) | 936 ms | 5 of 5 |
| 145732 | femur_L, 1148 | 36.1 Hz | 15 (0.91 s) | 1021 ms | 5 of 5 |
| 150014 | femur_R, 2626 | 36.3 Hz | 11 (0.88 s) | 1045 ms | 5 of 5 |

- Four different units and four different positions were affected.
- The slow sensor was the last to deliver its first sample in 5 of 6 sessions; in 144625 it was the second.
- All other sensors in these sessions ran at 100.8-104.9 Hz with a max gap of 10.7-13.7 ms.

**Cause** (operator): a Bluetooth trackpad / mouse connected to the Mac. Not recorded in the files.

**Fix** (operator): the trackpad / mouse was disconnected between 150014 (15:00) and 150501 (15:05).

**After the fix:** in 150501 and every later session (both days), all five sensors ran at 100.8-104.9 Hz with no gap
> 0.5 s and a max gap of 10.7-13.7 ms. femur_R (unit 2626) runs at 100.8 Hz in every session, before and after; this is
its own clock, not lost data (02c "sample rate" check).

Between 145506 and 145732 the pelvis unit changed from 0564 to 0574; from 150014 the map is pelvis 1148, femur_L 0574,
femur_R 2626, tibia_R 1084, tibia_L 1071 (commit `c2c0494`, notebook 01 `SENSOR_MAP` of 25 Nov).

### b. Sessions in timed mode by mistake

**Symptom.** 143707 and 144625 ran in timed mode although the manual mode was intended.

**Evidence:**

- Their meta files have no `manual`, `countdown_s` or `pose_s` field; every later session has `manual: true`.
- Their events have fixed planned durations (`sync_start` 12 s, `static_pose` 5 s, `calib_*` 30 s, `swing_*` 10 s) and
  the phases follow each other without a pause (each start equals the previous end).
- Their events files have no `origin` and `vicon_file` columns (those of the manual mode).

**Cause** (operator): the kernel was not restarted after `MANUAL` was set. Not recorded in the files.

**Detection:** from the missing `manual` field in the meta file and the fixed `planned_s` values in the events.

### c. 151556: few repetitions detected

**Symptom.** 151556 is the only complete session of 25 Nov. Its blocks hold 2-5 stand-ups each, but the repetition
detector found 0-2 per block.

| Block | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Label | normal | shift_L | shift_R | pelvic_drop | reduced_flex_L | reduced_flex_R | valgus_L | valgus_R | normal |
| Stand-ups (stand-up table) | 5 | 3 | 4 | 3 | 3 | 2 | 4 | 3 | 3 |
| Repetitions, rule of 25 Nov (seated -> standing -> seated, min. 1.5 s) | 1 | 2 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| Repetitions, 02c default since 27 Nov (standing -> seated -> standing, min. 1.2 s) | 2 | 2 | 2 | 1 | 2 | 1 | 1 | 1 | 0 |
| Knee swing R | 0.81 | 0.74 | 0.74 | 0.75 | 0.68 | 0.72 | 0.77 | 0.73 | 0.77 |
| Knee swing L | 0.89 | 0.84 | 0.90 | 0.82 | 0.84 | 0.87 | 0.80 | 0.86 | 0.86 |

(Re-computed on 27 Nov with the code of `6c2f0d8` and the hub defaults; not stored in `data/analysis/`.)

**Cause.** The knee angle showed only 68-81 % (right) and 80-90 % (left) of the knee flexion seen by gravity (knee swing
check), so the seated and standing zones of the detector were often not reached. The knee calibration was poor: the
recorder's pre-check gave a hinge-fit rel_rms of R 1.27 / L 0.90 after two checks (meta `pre_check_rel_rms`; act above
0.8). The analysis, on the last calibration attempt, gives R 0.96 / L 0.78.

**Consequences in the code** (25 Nov):

- `f986784`: a block without a repetition no longer stops 02c (0 reps, NaN values).
- `f3bd717`: knee swing check in 02c (display only); for 151556 it warns in all 9 blocks for the right knee.

### d. Standing poses not fully upright

In 151556 the subject was also the operator. Knee flexion in the last 2 s of the poses was -1.4 to 2.4 deg in 10 of 12
poses, but 34.5 deg in `static_pose_5` and 31.6 deg in `static_pose_8`. The posture rule (seated above 45 deg) still
classes them as standing.

### Lessons for the measurement day

- The Bluetooth trackpad / mouse stayed disconnected (operator); no slow sensor occurred on 26 Nov (§3, data quality).
- Sensor map of 151556 kept for 26 Nov (`c2c0494`).
- Manual mode checked in the meta file (`manual: true` in all sessions of 26 Nov).
- Pre-check rel_rms above 0.8: repeat the calibration (checklist in notebook 02c, cell 1). Done in 090004 (one
  recalibration at 09:11:19).
- Knee swing check in 02c to see a compressed knee angle at once.
- Feet back on the floor marks before every standing pose (checklist).

---

## 3. 26 Nov: measurement day

### Protocol as performed

Manual mode: every phase started and ended with Enter. Recorded phases (090004 / 100340; durations in s):

| Phase | 090004 | 100340 | Note |
|---|---|---|---|
| `pre_roll` | 542.8 | 178.2 | sensors stream while mounted |
| `sync_start` | 8.2 | 6.2 | 3 jumps |
| first calibration (`discarded_*`) | static_pose 4.8, calib_right 19.0, swing_right 9.3, calib_left 19.2, swing_left 6.8, pose 5.0, check 29.6 | - | 090004: repeated after the check |
| `static_pose` | 4.8 | 6.9 | Vicon static |
| `calib_right` / `swing_right` | 20.7 / 9.4 | 21.8 / 9.5 | |
| `calib_left` / `swing_left` | 19.4 / 7.4 | 25.5 / 9.8 | |
| pose + `check` | 5.0 + 45.3 | 5.0 + 54.5 | pre-exercise check |
| 9 x (5 s pose + block) | blocks 10.0-15.6 | blocks 10.4-21.5 | see below |
| pose + `sync_end` | 5.0 + 4.9 | 5.0 + 5.0 | 3 jumps |

Blocks with their Vicon files (as counted by the recorder; `vicon_attempts` in the meta file):

| Block | Phase | Subject 1 Vicon file | Duration (s) | Subject 2 Vicon file | Duration (s) |
|---|---|---|---|---|---|
| 1 | `sit_to_stand_normal_pre` | Sub1_Squat_Normal_Pre_01 | 10.0 | Sub2_Squat_Normal_Pre_01 | 10.4 |
| 2 | `sit_to_stand_shift_L` | Sub1_WeightShift_Left_01 | 15.2 | Sub2_WeightShift_Left_01 | 12.5 |
| 3 | `sit_to_stand_shift_R` | Sub1_WeightShift_Right_01 | 14.6 | Sub2_WeightShift_Right_01 | 13.5 |
| 4 | `sit_to_stand_pelvic_drop` | Sub1_PelvicDrop_01 | 12.2 | Sub2_PelvicDrop_01 | 21.5 |
| 5 | `sit_to_stand_reduced_flex_L` | Sub1_ReducedKneeFlex_Left_01 | 14.1 | Sub2_ReducedKneeFlex_Left_01 | 14.2 |
| 6 | `sit_to_stand_reduced_flex_R` | Sub_ReducedKneeFlex_Right_01 | 12.1 | Sub2_ReducedKneeFlex_Right_01 | 13.4 |
| 7 | `sit_to_stand_valgus_L` | Sub1_KneeValgus_Left_01 | 15.4 | Sub2_KneeValgus_Left_01 | 12.8 |
| 8 | `sit_to_stand_valgus_R` | Sub1_KneeValgus_Right_01 | 15.6 | Sub2_KneeValgus_Right_01 | 12.9 |
| 9 | `sit_to_stand_normal_post` | Sub1_Squat_Normal_Post_01 | 10.6 | sub2_Squat_Normal_Post_01 | 11.4 |

Static trial: the recorder counted `sub1_Static_02` (subject 1, after the recalibration) and `Sub1_Static_01` (subject
2, a typo in the recorder's list). The Vicon folders hold `Sub1_Static_01.csv` and `sub2_Static_01.csv`; the operator
confirmed `Sub1_Static_01` as the valid static of subject 1. The 02c Vicon section matches every file by its movement
part (`vicon_names.vicon_block`); all 20 files matched, none unmatched.

Performed: 6 sit-to-stands per block, starting and ending standing, without the 2 s pauses (operator). The phase
instructions in the events still read "10 times ... pause 2 s". The stand-up table finds 6 stand-ups in every block of
both sessions.

### Deviations from the plan and how the analysis handles them

**a. 3 jumps before every block (video group).** Done between the phases, not marked in the events. Found from the
pelvis free fall (|acc| < 4 m/s^2 for at least 0.15 s; `find_block_jumps`): 3 jumps before all 9 blocks of both
sessions (`block_jumps.csv`). Subject 1 also jumped 2 more times about 45 s before block 1 (`other_jumps` = 2).
Used for:

- the clock drift: `SYNC_POINTS="all_jumps"`, a least-squares line through all jump sets, applied only if every set is
  less than 10 ms off the line and the two fits differ by at most 5 ms;
- the Vicon alignment (§5).

**b. Standing poses cut short.** The block often started while the 5 s pose was still running. Handled by:

- `POSE_WINDOW="stillest"`: pose checks and re-zero windows use the stillest 1-2 s of each pose (max |gyro| over the
  sensors below 10 deg/s);
- `REP_SEARCH="pose"`: repetitions are searched from the start of the pose before each block. 0-2 repetitions per block
  started in the pose (`deviations_per_block.csv`).

**c. 6 repetitions instead of 10.** A block that starts and ends standing holds only 5 seated -> standing -> seated cycles.
The 02c default was changed to the standing cycle (`REP_DEF="standing"`, standing -> seated -> standing) with a minimum
repetition length of 1.2 s (`MIN_REP_S`), because the subjects moved without pauses (about 1.9 s per cycle) and the
standing cycle lasts 1.45-1.9 s (commit `b8b5784`).

**d. Knee angle 360-degree slips.** The unwrapped accelerometer part of the knee angle slipped by whole turns at impacts.
`KNEE_WRAP=True` removes the net turns of each slip (`knee_wrap_events.csv`):

| Session | Slips that changed the angle | Where |
|---|---|---|
| 090004 | 6: L -1 turn at 191.6 s; L +2 at 679.6 s; R -1 and L +2 at 765.5 s; L +2 at 997.0 s; L +1 at 1088.8 s | `calib_left` (1), gaps before poses 5, 6, 9, 10 (jumps) |
| 100340 | 1: L -1 turn at 364.8-366.9 s | gap before `static_pose_4` (jumps) |

No slip lies inside a block or a pose. 144421 is bit-identical with the fix (test `test_knee_wrap`).

### Data quality per session

| | 090004 (subject 1) | 100340 (subject 2) |
|---|---|---|
| Sampling rate pelvis / femur_R / femur_L / tibia_R / tibia_L | 104.9 / 100.8 / 104.0 / 104.5 / 104.2 Hz | same |
| Max gap, gaps > 0.1 s | 13.7 ms, 0 | 13.7 ms, 0 |
| Recalibrations | 1 (`recalibrate` at 09:11:19) | 0 |
| Pre-check at recording: hinge rel_rms R / L | 0.81 / 0.71 (FAIL R, L) | 0.64 / 0.44 (FAIL R) |
| Pre-check at recording: other FAIL / WARN | knee sign margin FAIL (L); standing-pose drift WARN (R, L) | rel_rms R vs L FAIL |
| Analysis: synchronisation (jump correlation) | 0.64 (FAIL) | 0.74 (PASS) |
| Analysis: knee angle in the poses (max, stillest window) | 14.2 / 12.7 deg | 14.3 / 11.4 deg |
| Analysis: knee standing-pose drift R / L (stillest window; whole pose before 29 Nov) | 14.6 / 12.9 deg (FAIL; was 37.0 / 35.4) | 14.2 / 11.2 deg (FAIL; was 33.5 / 31.7) |
| Analysis: sensor tilt change R / L (stillest window; whole pose before 29 Nov) | 5.9 / 4.8 deg (WARN R; was 18.7 / 19.0) | 4.8 / 3.7 deg (PASS; was 20.9 / 15.3) |
| Analysis: hip sign margin R / L (gate 1.3) | 1.14 / 1.00 (FAIL) | 1.01 / 1.07 (FAIL) |
| Analysis: hip heading drift at the poses R / L | 174.8 / 65.1 deg | 32.6 / 95.8 deg |
| Knee swing per block R | 0.81-0.89 | 0.94-1.02 |
| Knee swing per block L | 0.85-0.92 | 0.93-1.02 |
| Sync fit | all 11 jump sets used; residual max 5.4 ms; fits differ <= 4.9 ms | 10 of 11 sets; `block9_jumps` dropped (femur_R 17.7 ms off); residual max 5.7 ms; fits differ <= 3.2 ms |
| Clock drift femur_R / femur_L (start/end -> all jumps) | -15.4 -> -14.9 / -14.7 -> -15.8 ppm | -20.3 -> -12.8 / -6.0 -> -7.1 ppm |
| Stillest pose window before the blocks | 0.99-1.99 s long, mean 3.8-5.6 deg/s, all still | 0.99-1.99 s; `static_pose_3` (before block 1) not still: max 11.7 deg/s |

The pose windows are used for the pose checks, the hip heading re-zero and the Vicon zero. Since 29 Nov the calibration
table's "knee standing-pose drift" and "sensor tilt change" use them too (before: the whole pose, which includes the
stand-up at its start), the same windows as the tilt plot; 144421 (`POSE_WINDOW="last"`) is unchanged. The hip
standing-pose drift (R / L: subject 1 22.3 / 32.4 deg, subject 2 34.4 / 28.3 deg) is still taken over the whole pose. The hip heading re-zero is
applied per block (§4).

---

## 4. Analysis settings

Per-recording settings in the 02c hub (`SETTINGS`), against the defaults that 144421 uses:

| Setting | 090004 / 100340 | Default (144421) | Reason |
|---|---|---|---|
| `KNEE_WRAP` | True | False | remove whole-turn slips of the knee accelerometer angle at the jumps (§3d) |
| `SYNC_POINTS` | "all_jumps" | "start_end" | jumps before every block give 9 more sync points (§3a) |
| `POSE_WINDOW` | "stillest" | "last" | poses cut short by the block start (§3b) |
| `REP_SEARCH` | "pose" | "block" | first repetition often starts in the pose (§3b) |
| `REP_DEF` | "standing" | "standing" | default for all recordings since 27 Nov (§3c); 144421 snapshot regenerated once |
| `MIN_REP_S` | 1.2 | 1.2 | default for all recordings since 27 Nov (§3c) |
| `KNEE_AXES` | "calibration" | "calibration" | "blocks" rejected (below) |
| `HIP_PAIRING` | "tiebreak" | "auto" | hip sign margin 1.00-1.14 < 1.3 on all four hips; tie-breaker decides without Vicon (§5) |
| `HIP_REZERO` | "per_block" | hub `HIP_REZERO = True` | re-zero a block's hip heading only if the heading it removes is below `HIP_REZERO_MAX_DEG`: a larger heading cannot be removed as a rotation about the pelvis vertical (it turns the hip flexion over) |
| `HIP_REZERO_MAX_DEG` | 90 | 90 (used only with "per_block") | limit of the per-block re-zero |
| `HIP_ROM_MIN_FRAC` | 0.6 | None (off) | plausibility, ROM rule: a block's hip is "not valid" if its ROM is below 60 % of the same hip's median ROM over all its blocks |
| `HIP_KNEE_MIN_R` | 0.5 | None (off) | plausibility, knee rule: a block's hip is "not valid" if its hip flexion correlates with the knee flexion of the same leg below 0.5 over the block (in a sit-to-stand both flex together; catches a turned-over hip). Flagged blocks (either rule) are kept out of the hip SI, the across-recordings plot / table and the pooled Bland-Altman, and marked (`hip_valid` columns, `verdict`) |
| `NOT_VALIDATED` | hip_add, hip_abd, hip_rot, SI hip | none | IMU-Vicon agreement poor (§5): hip adduction / rotation curves, and hip SI (also in blocks whose hips are not flagged; since 29 Nov); shown, marked, kept out of the fault verdict |
| `VICON_FOLDERS` | sub1 / sub2 | not listed | the Vicon folder must be named per recording: subject numbers and planned file names repeat across days |

Hub-wide: `VICON = True`, `VICON_DIR = ../data/vicon`, `AFFECTED = "R"`, `FAULT_SITES` as in the hub.

Joint mapping IMU -> Vicon (`src/vicon.py`, `JOINTS`, `JOINT_SIGN`): knee flexion = KneeAngles X, hip flexion /
adduction / rotation = HipAngles X / Y / Z, lower-back sagittal = RPelvisAngles X, lower-back frontal =
**-RPelvisAngles Y**. The sign follows from the definitions: Plug-in Gait pelvic obliquity is positive when the
respective side is raised ("A positive pelvic obliquity value (up) relates to the situation in which the same side of
the pelvis is higher", Vicon Nexus 2.16 help, "Plug-in Gait kinematic variables",
https://help.vicon.com/space/Nexus216/11611411/Plug-in+Gait+kinematic+variables); our lower-back frontal tilt is
positive for a rightward tilt (right side down). Pelvic tilt is positive when the PSIS is higher than the ASIS (anterior
tilt), the same as our forward tilt: no sign change.

Tried and rejected:

| Option | Result | Reason for rejecting |
|---|---|---|
| `KNEE_AXES="blocks"` (knee axes from the normal blocks), 090004 | thigh axis 85-88 deg off the calibration axis; rel_rms on the normal blocks R 1.78 / L 1.76 (calibration axes 1.38 / 1.18); knee peak ~20 deg and ROM ~30 deg lower; knee swing 0.66-1.02; blocks 2 and 9 with 1 repetition (commit `9ffe089`) | worse on every measure: in sit-to-stand thigh and shank turn about parallel axes, so the thigh axis is undetermined |
| Hip heading re-zero in every block (`HIP_REZERO=True`) | the heading at the block windows reaches -105 to +175 deg (subject 1 R, blocks 2-9) and 91.6 deg (subject 2 L, block 9); the re-zero removes it as a rotation about the pelvis vertical | rejected by rule (headings above 90 deg); afterwards, against Vicon: subject 1 R r -0.99 to -1.00, RMSE 46-61 deg in every block (`hip_rezero_validation.csv`) |
| No hip heading re-zero (`HIP_REZERO=False`, the freeze of 27 Nov) | hip flexion keeps the heading drift: subject 2's left hip ROM falls to 31.5 deg in block 9 | replaced by "per_block"; afterwards, against Vicon: RMSE 10.4-18.3 deg for subject 2 L in blocks 6-9 (per_block: 5.2-16.2 deg), 15.8 deg for subject 1 R in block 1 (per_block: 46.1 deg, see §6) |
| Excluding the first repetition of each block | validated expected sites (9 per subject): beyond noise 8 -> 8 (subject 1) and 6 -> 6 (subject 2, two rows swap: shift_L knee_flex_R in, shift_R back_front out); p < 0.05 8 -> 6 and 6 -> 6; knee SI per block changes <= 2.5 points (re-computed 27 Nov) | the first repetition stays in; the results do not depend on it |

---

## 5. Results summary

### Repetitions and values per block (02c, `table.csv`)

Subject 1 (090004). Knee and hip in deg, SI in %, A = right.

| Block | Label | Reps | Knee peak R / L | Knee ROM R / L | Hip peak R / L | SI knee peak | SI knee ROM | SI hip peak |
|---|---|---|---|---|---|---|---|---|
| 1 | normal | 6 | 88.2 / 84.9 | 77.1 / 75.1 | -2.3* / 80.8 | 3.9 | 2.7 | not valid* |
| 2 | shift_L | 5 | 71.6 / 81.6 | 62.4 / 72.3 | 66.9 / 76.4 | -13.1 | -14.7 | -13.3 |
| 3 | shift_R | 6 | 82.6 / 75.8 | 68.2 / 67.2 | 67.0 / 81.2 | 8.5 | 1.4 | -19.2 |
| 4 | pelvic_drop | 6 | 91.3 / 87.7 | 78.9 / 78.0 | 78.8 / 79.4 | 4.0 | 1.2 | -0.8 |
| 5 | reduced_flex_L | 6 | 86.3 / 79.8 | 76.9 / 72.3 | 87.4 / 92.5 | 7.9 | 6.2 | -5.8 |
| 6 | reduced_flex_R | 6 | 86.5 / 86.8 | 76.5 / 78.7 | 100.6 / 82.1 | -0.3 | -2.8 | 20.2 |
| 7 | valgus_L | 6 | 83.2 / 79.6 | 71.9 / 68.1 | 84.6 / 68.3 | 4.4 | 5.5 | 21.4 |
| 8 | valgus_R | 6 | 78.6 / 83.3 | 67.5 / 75.6 | 83.8 / 77.9 | -5.8 | -11.3 | 7.2 |
| 9 | normal | 5 | 89.3 / 87.1 | 80.8 / 79.2 | 83.1 / 77.3 | 2.5 | 2.0 | 7.2 |

Subject 2 (100340):

| Block | Label | Reps | Knee peak R / L | Knee ROM R / L | Hip peak R / L | SI knee peak | SI knee ROM | SI hip peak |
|---|---|---|---|---|---|---|---|---|
| 1 | normal | 6 | 72.4 / 66.9 | 71.8 / 67.3 | 77.2 / 66.6 | 8.0 | 6.5 | 14.8 |
| 2 | shift_L | 6 | 75.9 / 61.6 | 72.5 / 61.5 | 77.1 / 63.6 | 20.8 | 16.4 | 19.2 |
| 3 | shift_R | 6 | 70.4 / 70.6 | 70.2 / 71.3 | 73.2 / 64.5 | -0.3 | -1.6 | 12.6 |
| 4 | pelvic_drop | 6 | 77.0 / 70.2 | 76.3 / 72.1 | 66.9 / 54.2 | 9.2 | 5.6 | 20.9 |
| 5 | reduced_flex_L | 6 | 71.3 / 60.0 | 70.6 / 62.1 | 74.8 / 65.0 | 17.3 | 12.8 | 14.1 |
| 6 | reduced_flex_R | 6 | 71.2 / 64.5 | 71.2 / 65.4 | 86.9 / 58.7 | 9.8 | 8.5 | 38.8 |
| 7 | valgus_L | 6 | 74.7 / 61.9 | 72.6 / 59.9 | 72.3 / 42.0 | 18.7 | 19.1 | 53.1 |
| 8 | valgus_R | 6 | 80.9 / 61.7 | 80.5 / 60.3 | 77.8 / 55.0 | 26.9 | 28.7 | 34.3 |
| 9 | normal | 6 | 72.8 / 66.6 | 72.5 / 66.8 | 79.0 / 32.2† | 9.0 | 8.2 | not valid† |

Hip values with `HIP_REZERO="per_block"`, `HIP_ROM_MIN_FRAC=0.6` and `HIP_KNEE_MIN_R=0.5` (`table_hip_rezeroed.csv`,
columns `hip_valid R/L`; `hip_validity.csv`).

\* Subject 1 R, block 1: the heading at its window is -78 deg, below the 90 deg limit, so the block is re-zeroed; this
turns its hip flexion over (afterwards against Vicon: r -0.99, RMSE 46.1 deg). The block flipped under the 90 deg limit,
so the limit alone is not sufficient. The knee rule flags it (hip-knee r -0.99): "not valid", hip SI NaN, left out of the
pooled numbers. By the ROM rule alone it would pass (0.68 of the median ROM of 77.0 deg).

† Subject 2 L, block 9: heading 91.6 deg, not re-zeroed; hip ROM 31.5 deg = 0.54 of the hip's median ROM (58.5 deg):
flagged by the ROM rule (hip-knee r 0.98), hip SI NaN, left out of the pooled numbers.

No other block is flagged: hip-knee r 0.98-1.00 and ROM 0.71-1.13 of the median in all other blocks.

Noise floor (normal block 9 - block 1), knee peak R / L: subject 1 1.10 / 2.25 deg, subject 2 0.42 / -0.30 deg; knee ROM
R / L: subject 1 3.65 / 4.08 deg, subject 2 0.72 / -0.49 deg.

### Fault vs normal at the expected sites (`comparison.csv`, column `verdict`)

Difference = fault - pooled normal reps (deg); "yes" = beyond the noise floor. Hip adduction / abduction / rotation rows
are "not validated" and not counted. Since 29 Nov a block with a flagged hip is left out of every comparison row that
depends on that hip, in the normal reference and as a fault block, as in the hip SI: subject 1's `hip_flex_R` is
compared with block 9 alone (normal mean 83.1 deg, n 5; before: blocks 1 and 9, 36.5 deg, n 11, noise floor 85.4 deg),
subject 2's `hip_flex_L` with block 1 alone (66.6 deg, n 6; before 49.4 deg, n 12, noise floor -34.4 deg). With one
normal block there is no noise floor; these rows stay "not valid". Hip SI rows are "not validated (IMU-Vicon agreement
poor); not valid (hip plausibility ...)". No knee or lower-back row changed.

| Fault block | Quantity | Subject 1 difference / verdict | Subject 2 difference / verdict |
|---|---|---|---|
| shift_L | knee ROM R | -16.4 / yes | 0.3 / no |
| shift_L | knee ROM L | -4.6 / yes | -5.6 / yes |
| shift_L | lower-back frontal tilt peak | -10.2 / yes | 1.4 / no |
| shift_R | knee ROM R | -10.6 / yes | -2.0 / yes |
| shift_R | knee ROM L | -9.7 / yes | 4.3 / yes |
| shift_R | lower-back frontal tilt peak | -5.5 / yes | -3.0 / yes |
| pelvic_drop | lower-back frontal tilt peak | -1.1 / yes | -1.3 / no |
| reduced_flex_L | knee ROM L | -4.7 / yes | -4.9 / yes |
| reduced_flex_R | knee ROM R | -2.3 / no | -0.9 / yes |
| shift_L, shift_R, pelvic_drop, valgus_L, valgus_R | hip adduction / abduction / rotation (8 rows) | not validated | not validated |

Validated sites beyond noise: subject 1 8 of 9, subject 2 6 of 9.

### Vicon comparison (02c section 5, `vicon/`)

**Latency.** After the alignment by the jumps, Vicon's knee lags the IMU's in every file:

| Subject | Knee lag per block file (ms) | Median | Max jump residual per file |
|---|---|---|---|
| 1 | 35, 27, 25, 50, 47, 34, 30, 35, 23 | 34.4 ms | 0.9-12.3 ms |
| 2 | 41, 44, 18, 42, 27, 19, 10, 33, 21 | 27.0 ms | 2.3-31.0 ms (4 files > 20 ms) |

Applied: jump offset minus the subject's median lag. Effect of this correction on the knee RMSE (offset removed, median
over blocks): subject 1 5.85 -> 4.56 deg (L), 5.87 -> 4.62 deg (R); subject 2 7.28 -> 7.29 deg (L), 6.29 -> 5.94 deg (R);
hip flexion 0.5-0.9 deg lower; other joints within 0.07 deg (`lag_effect.csv`).

**Curve agreement** (median over blocks; both systems zeroed at the stillest window of the pose before each block):

| Joint | Subject 1 r / RMSE | Subject 2 r / RMSE |
|---|---|---|
| Knee flexion R | 0.99 / 4.6 deg (marked) | 0.98 / 5.9 deg |
| Knee flexion L | 0.99 / 4.6 deg | 0.98 / 7.3 deg |
| Hip flexion R | 1.00 / 6.3 deg (block 1 flagged: -0.99 / 46.1 deg) | 1.00 / 4.6 deg |
| Hip flexion L | 1.00 / 4.5 deg | 1.00 / 3.7 deg (block 9 flagged: 0.99 / 16.2 deg) |
| Hip adduction R / L | 0.26 / 0.89; 10.5 / 2.8 deg (not validated) | 0.82 / 0.82; 3.2 / 3.2 deg (not validated) |
| Hip rotation R / L | 0.04 / 0.85; 9.7 / 6.1 deg (not validated) | 0.75 / 0.50; 2.5 / 3.2 deg (not validated) |
| Pelvis sagittal | 0.93 / 8.0 deg | 0.98 / 5.3 deg |
| Pelvis frontal (mapped as -RPelvisAngles Y) | 0.60 / 1.4 deg | 0.35 / 0.9 deg |

**Bland-Altman per repetition** (IMU - Vicon; pooled over both subjects without the marked cells,
`vicon_pooled_bland_altman_as_analysed.csv`):

| Metric | n | Bias | 95 % limits |
|---|---|---|---|
| Knee peak L (2 subjects) | 105 | -13.4 deg | -31.0 to 4.3 |
| Knee ROM L (2 subjects) | 105 | -10.4 deg | -22.4 to 1.6 |
| Knee peak R (subject 2) | 54 | -3.9 deg | -13.0 to 5.1 |
| Knee ROM R (subject 2) | 54 | 4.6 deg | -3.7 to 12.8 |
| Hip peak R (2 subjects, flagged blocks left out) | 99 | 11.2 deg | -0.1 to 22.6 |
| Hip ROM R (2 subjects) | 99 | 11.0 deg | 2.0 to 20.0 |
| Hip peak L (2 subjects) | 99 | 1.3 deg | -21.8 to 24.5 |
| Hip ROM L (2 subjects) | 99 | 1.1 deg | -18.2 to 20.3 |
| Lower-back sagittal peak (2 subjects) | 105 | 15.8 deg | 6.8 to 24.8 |
| Lower-back frontal peak (2 subjects) | 105 | 2.0 deg | -6.3 to 10.2 |

Per subject, knee peak L: subject 1 -6.3 deg (-17.7 to 5.2), subject 2 -20.1 deg (-31.3 to -8.9). The per-subject
table `bland_altman.csv` keeps the flagged hip blocks (hip peak R of subject 1 there: 5.8 deg, -46.5 to 58.1, because of
block 1); the pooled table and 03_Results leave them out.

**Knee zero check.** With both systems zeroed at the first static pose of the session (Vicon: its static trial) instead
of the pose before each block, the knee peak bias becomes: subject 1 R -4.8 -> 1.9 deg, L -6.3 -> -0.2 deg; subject 2 R
-3.9 -> 4.8 deg, L -20.1 -> -14.3 deg (`knee_zero.csv`). The ROM bias does not depend on the zero.

**Symmetry agreement.** Absolute SI per block, IMU vs Vicon (median |difference|, same sign). As in 02c, the hip SI
of a block with a flagged hip is left out (`symmetry.csv`, column `excluded`): subject 1 block 1, subject 2 block 9.

| | Subject 1 | Subject 2 |
|---|---|---|
| Knee peak SI | 6.0 points, 6 of 9 | 24.5 points, 3 of 9 |
| Knee ROM SI | 8.4 points, 7 of 9 | 23.3 points, 3 of 9 |
| Hip peak SI | 9.3 points, 7 of 8 | 23.7 points, 2 of 8 |
| Hip ROM SI | 10.7 points, 5 of 8 | 22.8 points, 2 of 8 |

SI change per fault block (fault SI - normal SI; `si_change.csv`), same direction / median |difference|. The hip rows
follow the 02c verdict: the flagged block of each subject is a normal block (subject 1 block 1, subject 2 block 9), so
every hip SI change is "not valid" in 02c and left out here (column `excluded`); before this change (`9cbaff3`) the hip
peak SI change agreed in direction in 1 of 7 (subject 1) and 4 of 7 (subject 2).

| | Subject 1 | Subject 2 |
|---|---|---|
| Knee peak SI | 3 of 7 / 15.3 points | 6 of 7 / 9.9 points |
| Knee ROM SI | 4 of 7 / 9.7 points | 4 of 7 / 12.8 points |
| Hip peak SI | left out (flagged normal block) | left out (flagged normal block) |
| Hip ROM SI | left out (flagged normal block) | left out (flagged normal block) |

**Fault direction agreement** at the 9 validated expected sites (`fault.csv`): same direction 9 of 9 (subject 1) and 3
of 9 (subject 2); beyond noise in both systems 7 (subject 1) and 3 (subject 2). Reduced knee flexion is found by both
systems in both subjects (Vicon effect larger: -12.6 / -8.2 deg for subject 1, -13.2 / -6.1 deg for subject 2). The
lower-back frontal tilt (with the mapping of §4): subject 1 shift_L -8.7 / -10.2 deg and shift_R -4.4 / -2.8 deg (IMU /
Vicon), same direction and beyond noise in both; pelvic_drop -0.1 / -1.4 deg, same direction, beyond noise in neither.
Subject 2: opposite direction at all three sites (IMU 1.2, -2.9, 0.1 deg; Vicon -0.2, 0.1, -0.2 deg); Vicon sees no
frontal change beyond its noise floor there.

**Valgus proxy** (Vicon knee varus/valgus, Plug-in Gait knee Y, vs my hip adduction, per repetition; `valgus.csv`):
correlation r = -0.19 / -0.35 (subject 1 R / L) and 0.56 / 0.26 (subject 2 R / L). In the valgus blocks Vicon's knee
moved -0.73 / -1.57 deg (subject 1) and -3.17 / +0.54 deg (subject 2) towards valgus. The proxy is not supported per
repetition.

**Pelvis frontal sign** (`pelvis_frontal_sign.csv`). Plug-in Gait pelvic obliquity is positive when the respective side
is raised (Vicon Nexus 2.16 help, §4). In the exports LPelvisAngles Y = -RPelvisAngles Y exactly, and the tilt X is
identical on both sides, which confirms that definition. Our lower-back frontal tilt is positive for a rightward tilt
(right side down), so it corresponds to a negative right-side obliquity. The mapping therefore uses -RPelvisAngles Y.
The flip follows from the definition; the better agreement is a confirmation, not the reason. After the flip: r positive
in 9 of 9 blocks for subject 1 (median 0.60, RMSE median 1.51 deg; as exported 2.74 deg) and in 6 of 9 for subject 2
(median 0.35, RMSE median 1.45 deg; as exported 1.86 deg), 15 of 18 blocks in all. The frontal ranges are small
(2.3-15.1 deg).

The sacrum sensor measures the frontal tilt of the lower back, not pelvic obliquity: it includes lumbar side-bending
and movement of the sensor on the soft tissue, while Plug-in Gait obliquity comes from the pelvis markers. The ranges
differ most in subject 2's valgus_R block (IMU 15.1 deg, Vicon 4.1 deg) and subject 1's shift_R block (8.7 / 5.4 deg)
(`pelvis_frontal_sign.csv`, `imu_range_deg` / `vicon_range_deg`). 02c and `03_Results` say so next to the frontal
results.

### Marked data

| What | Why | Effect |
|---|---|---|
| Subject 1 right knee | knee swing 0.81-0.89 (knee angle compressed) | reported, kept out of the pooled Bland-Altman |
| Hip adduction, abduction, rotation of 090004 and 100340 | IMU-Vicon agreement poor (table above) | shown, column `verdict` = "not validated (IMU-Vicon agreement poor)", kept out of the fault verdicts |
| Hip SI of 090004 and 100340 (since 29 Nov) | IMU and Vicon hip SI disagree also in unflagged blocks: hip ROM SI subject 1 IMU -21.4 to 24.3 %, Vicon -10.2 to 1.3 %, same sign 5 of 8, largest differences blocks 7 (24.3 vs 0.2 %), 3 (-21.4 vs -5.7 %), 8 (9.0 vs -4.7 %); subject 2 IMU 10.3 to 52.3 %, Vicon -11.3 to 5.5 %, same sign 2 of 8, blocks 7 (52.3 vs 2.0 %), 8 (38.3 vs -1.6 %), 6 (29.2 vs -2.6 %) (`vicon/symmetry.csv`) | `NOT_VALIDATED` "SI hip": shown, marked "not validated" (02c symmetry plot and comparison, `vicon/symmetry.csv` and `si_change.csv` column `validated`, `03_Results`), kept out of the fault verdicts |
| Subject 1 R hip, block 1 | knee rule: hip-knee r -0.99 (turned over by the re-zero at -78 deg) | `hip_valid R` = False; hip SI NaN; hip SI rows of every fault block "not valid" (block 1 is a normal block); left out of the across-recordings plot / table and the pooled Bland-Altman |
| Subject 2 L hip, block 9 | ROM rule: ROM 31.5 deg = 0.54 of the hip's median ROM | as above (block 9 is a normal block) |

The earlier mark of subject 2's whole left hip ("pairing below the gate") was removed on 28 Nov: all four hips use the
tie-breaker, and that hip's blocks 1-8 agree with Vicon (r 0.99-1.00, RMSE 1.7-8.1 deg); only the per-block flags remain.

---

## 6. Known limitations and open points

| Point | Evidence | What it means |
|---|---|---|
| IMU-Vicon latency of about 30 ms, cause unverified | median knee lag 34.4 / 27.0 ms, same for both legs; ruled out: the shank sync (opposite shank delays, same lag) | event times from the IMU are ~30 ms early against Vicon; corrected per subject for the comparison only |
| Hip heading drift and the per-block re-zero | heading at the block windows: subject 1 R -78 to +175 deg, subject 1 L 21-63 deg, subject 2 R -11 to -30 deg, subject 2 L 17-92 deg (`hip_rezero_per_block.csv`); with "per_block", subject 1 R block 1 (-78 deg) is re-zeroed and turned over (Vicon r -0.99, RMSE 46.1 deg; hip peak R -2.3 deg, hip peak SI -211.8 %); all other blocks RMSE 1.7-16.2 deg | the 90 deg limit does not protect a heading of -78 deg; that block is caught by the knee rule (§5), so it no longer enters the hip SI or pooled numbers; its hip values stay in `table_hip_rezeroed.csv`, marked |
| Plausibility rules are heuristics | ROM below 60 % of the hip's median, hip-knee r below 0.5; chosen without reference data; on 26 Nov they flag exactly the two blocks that disagree with Vicon (RMSE 16.2 and 46.1 deg; all other blocks 1.7-8.1 deg) | not tested on other sessions; a hip that is wrong in most of its blocks would shift its own median |
| Knee offset after the jumps | knee angle in the poses up to 14.3 deg (analysis, calibration table); Vicon - IMU knee at the pose before each block -14.3 to -18.2 deg (median); zeroing at the first static pose moves the knee peak bias by 5.8-8.7 deg | zeroed knee peaks are biased by the pose zero; ROM is not; the first repetition after the jumps is included (sensitivity in §4) |
| Left knee smaller in the IMU than in Vicon | knee peak L bias -13.4 deg, ROM L -10.4 deg (pooled); subject 2 L peak -20.1 deg | subject 2's knee SI has the opposite sign to Vicon in 6 of 9 blocks |
| Small frontal pelvis range | lower-back frontal tilt ranges 2.3-15.1 deg per block; r with Vicon 0.60 (subject 1) and 0.35 (subject 2) | frontal pelvis results rest on few degrees of movement; subject 2's fault sites show no change beyond noise in Vicon |
| Lower-back tilt is not pelvic obliquity | sacrum sensor: lumbar side-bending and soft tissue included; subject 2 valgus_R range IMU 15.1 deg vs Vicon 4.1 deg | the IMU frontal values describe the lower back; compared with Vicon's obliquity as the closest reference |
| Hip SI not validated | see §5 Marked data (same sign 5 of 8 and 2 of 8 blocks) | the hip flexion curves agree (r 1.00), the left-right difference of the hip values does not; hip SI is not used for verdicts |
| Hip adduction and rotation | r -0.92 to 0.89 against Vicon | not usable for verdicts; the valgus proxy (hip adduction) is not supported |
| Jump alignment residuals of subject 2 | 4 of 9 files 21.8-31.0 ms | IMU flight detection is noisy for subject 2 (flights 0.23-0.33 s against 0.29-0.31 s in Vicon) |
| Synchronisation check of 090004 | jump correlation 0.64 in the analysis (PASS 0.7 at recording) | the multi-point sync fit passed its own checks (residual max 5.4 ms) |
| Static trial names | recorder counted `sub1_Static_02` (subject 1) and `Sub1_Static_01` (subject 2); exported `Sub1_Static_01` and `sub2_Static_01` | used as confirmed by the operator; the knee zero check depends on them |
| Two subjects, one session each | p-values are descriptive | no inference across subjects |

---

## 7. File index

| What | Where |
|---|---|
| Raw recordings (CSV, events, meta) | `data/raw/session_20261125_*` (10 sessions) and `data/raw/session_20261126_*` (3 sessions); 142453 has only the CSV |
| Vicon exports (Nexus CSV, Model Outputs, 240 Hz, Plug-in Gait) | `data/vicon/sub1/` and `data/vicon/sub2/`, 10 files each |
| 02c outputs per session | `data/analysis/<stem>/`: `blocks.csv`, `reps.csv`, `table.csv`, `comparison.csv`, `symmetry_per_block.csv`, `noise.csv`, `calibration.csv`, `deviations_per_block.csv`, `knee_wrap_events.csv`, `block_jumps.csv`, `sync_fit.csv`, `sync_sets.csv`, `sync_note.txt`, `pose_windows.csv`, `hip_pairing.csv`, block plots |
| Vicon comparison per session | `data/analysis/<stem>/vicon/`: `files.csv`, `alignment.csv`, `lag_effect.csv`, `curves.csv`, `bland_altman.csv`, `symmetry.csv`, `si_change.csv`, `fault.csv`, `valgus.csv`, `pelvis_frontal_sign.csv`, `knee_zero.csv`, `offsets.csv`, one plot per block |
| Pooled Vicon tables | `data/analysis/across_recordings/vicon_pooled_bland_altman_<hips>.csv` and `vicon_left_out_<hips>.csv` for `as_analysed` (tiebreak, re-zero per_block), `tiebreak,_re-zero_False`, `tiebreak,_re-zero_True`, `auto,_re-zero_False` |
| Hip settings per session | `data/analysis/<stem>/hip_rezero_per_block.csv` (heading, applied), `hip_validity.csv` (ROM ratio to the median, hip-knee r, flagged_by), `table_hip_rezeroed.csv` (`hip_valid R/L`), `vicon/hip_rezero_validation.csv` (r, RMSE per hip and block for re-zero False / True / per_block) |
| Settings per session | `data/analysis/<stem>/settings.csv` (the settings that differ from the defaults; written only for such recordings) |
| Per-rep and per-sample Vicon data | `data/analysis/<stem>/vicon/rep_pairs.csv` (IMU / Vicon per rep and metric, paired as `compare_scalars`), `curves_zeroed.csv` (zeroed curves per block), `valgus_reps.csv`; checked against the summaries by `test_vicon_csv_consistency` |
| Results summary | `notebooks/03_Results.ipynb` (reads the CSVs above only; `src/results_figures.py`); figures as thesis PDFs in `Figures/results/` (fig1-fig5, 15 cm wide) |
| 151556 outputs (25 Nov) | `data/analysis/session_20261125_151556_subject01/` (written before the 27 Nov changes) |

Notebook `notebooks/02c_MeasurementDay.ipynb` (outputs of the run of 28 Nov):

| Section | Shows |
|---|---|
| 0. Hub | `RECORDINGS`, `SETTINGS` per recording, `FAULT_SITES`, `VICON`, `VICON_FOLDERS` |
| 1. Calibration, and "Deviations from the protocol" | overview, sample rates, calibration checks; settings, knee wrap slips, jumps and sync fits, hip pairing, per block repetitions / knee swing / pose windows |
| 2. Blocks | knee swing check, stand-up plots, curves and numbers per block |
| 3. Comparison, Symmetry | fault vs normal with `verdict`, signed tables, SI per block |
| 4. Across recordings | mean curves of both sessions per block type |
| 5. Vicon reference | files, alignment and latency, curves, Bland-Altman, SI, SI change, fault agreement, valgus proxy, pelvis sign, knee zero, pooled tables |

Code: `src/02_knee_symmetry_analysis.py` (core: knee wrap, sync fit, rep definition, hip pairing), `src/pilot_blocks.py`
(block analysis: jumps, pose windows, rep search, stand-ups), `src/sts_report.py` (02c report, settings), `src/vicon.py`
(Vicon loader and comparison), `src/vicon_names.py` (file name matching). Tests: `tests/test_symmetry.py`,
`tests/test_recorder.py`; golden snapshot `tests/golden/sts_session_20261106_144421_subject01/` (regenerated once on
27 Nov for the standing cycle).

Commits (all on `main`):

| Commit | Content |
|---|---|
| `f986784`, `3837588`, `f3bd717`, `c2c0494` (25 Nov) | empty-block fix, 151556 in the hub, knee swing check, sensor map |
| `d91d733` (26 Nov) | "Final measurement": recordings' meta files, notebooks |
| `eee2b7e` .. `a7364e9` (branch `measurement-day-deviations`, 26-27 Nov) | knee wrap, block jumps as sync points, pose window, rep search, knee swing on the block phase, 02c run |
| `66d4a0a`, `b8b5784` | repetition definition; standing cycle as the default, 1.2 s, snapshot regenerated |
| `9ffe089` | `KNEE_AXES` (evaluation, rejected) |
| `3ea287b`, `0bcc541` | recorder test independent of `SUBJECT`; "too short" flag at 1.2 s |
| `a54fab4`, `29a6284`, `b7530c2`, `6c2f0d8` (branch `vicon-reference`) | Vicon loader and alignment; `HIP_PAIRING`; 02c Vicon section; analysis freeze |
| `a3a3bcd` (27 Nov) | this document |
| `90c1287`, `fe4295f`, `425862a` (branch `hip-per-block`, 28 Nov) | `HIP_REZERO="per_block"`; pelvis frontal mapping = -RPelvisAngles Y; `HIP_ROM_MIN_FRAC`, re-zero validation, 02c run, this document updated |
| `e39219b`, `ca6db3a` and the following commits (branch `results-notebook`, 28 Nov) | hip plausibility against the median ROM plus the knee rule; whole-hip mark of subject 2 removed; per-rep / per-sample CSVs; `03_Results.ipynb`; `03_Validation.ipynb` removed (in the history; renamed from `02b_Validation.ipynb` in `b1138b5`) |
| branch `vicon-si-flags` (28 Nov) | the Vicon section's SI tables (`symmetry.csv`, `si_change.csv`) leave out the hip SI of flagged blocks, as 02c; `03_Results` marks them |
| branch `consistency-02c` (29 Nov) | calibration checks in the stillest pose window; flagged hip blocks out of the comparison (normal reference, plots); hip SI `NOT_VALIDATED`; note lower-back tilt vs pelvic obliquity; `test_day_consistency` |

`main` (including branches `hip-per-block` and `results-notebook`) pushed to `origin` on 28 Nov.
