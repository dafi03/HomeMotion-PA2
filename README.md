# HomeMotion (PA2): IMU-based knee and hip kinematics for movement-symmetry analysis

ZHAW project work PA2, 2026. Author: Dario Filippone. Supervisor: Dr. Samuel Wehrli.

Movement symmetry between the legs is an important marker in rehabilitation after a knee or hip injury, but
measuring it usually requires a motion-capture lab. This project tested whether five low-cost inertial sensors
(IMUs), worn on the pelvis, thighs and shanks, can measure knee and hip angles well enough to assess symmetry and
detect movement faults outside the lab.

![HomeMotion workflow](Figures/homemotion_workflow_v3.png)

## What was done

- **Hardware:** five Movesense IMUs (pelvis, both thighs, both shanks), 104 Hz.
- **Recording pipeline:** connects the sensors and records a guided sit-to-stand protocol with normal and
  deliberately faulty blocks.
- **Analysis pipeline:** calibrates the joint axes from simple movements, synchronises the sensors with jumps,
  computes knee flexion and three hip angles, detects the repetitions, and reports per-repetition metrics, a
  left/right Symmetry Index and fault-vs-normal changes.
- **Validation:** two healthy participants performed sit-to-stand blocks, both normally and with deliberate faults
  (such as a weight shift, knee valgus or pelvic drop), recorded simultaneously with an optical reference system
  (Vicon).

## Results

- **Curve shape:** the IMU curves matched the reference closely (r = 0.98–1.00, RMSE 4–7° after removing the
  constant offset).
- **Range of motion:** differed on average by up to 13.5° at the knee and 11° at the hip.
- **Consistency:** within a block, the IMU values varied as little as Vicon's (SD 1–3°).
- **Compression:** the error changed with the movement. The more the knee bent, the more the IMU underestimated it,
  so changes appeared smaller, often only about half as large.
- **Fault detection:** for participant 1, all nine fault comparisons changed in the same direction as in the
  reference, and seven of them were confirmed beyond the measurement noise. For participant 2, only two were
  confirmed.
- **Symmetry:** the Symmetry Index had the same sign as the reference in 7 of 9 blocks for participant 1, but,
  because the error differed between the legs, the opposite sign in 6 of 9 blocks for participant 2.
- **Hip:** the sideways and rotational hip angles were unusable because of heading drift, which reached up to 175°.
  Rotation about the vertical cannot be corrected by gravity, and a magnetometer was not used.

**In summary:** the IMUs capture the knee's movement pattern and the direction of changes, but not yet absolute
angles or left–right symmetry. HomeMotion therefore remains worth pursuing for home use, although it is not yet
usable there. The next steps are a more robust calibration and, above all for the hip, a solution to heading drift.

## Using the repository

**Start here: [INSTRUCTION.md](INSTRUCTION.md)** (repository map, data, pipeline, settings, how to run, tests,
limitations).

**Data:** participant data are not public for privacy reasons. The repository contains the code, the tests with
their golden snapshot, the thesis figures and, as example data, two pilot sessions of the author (11 Oct and 8 Oct
2026, in `data/raw/`), with which the analysis can be run end to end.

## License

Code: [PolyForm Noncommercial License 1.0.0](LICENSE). Figures and report: CC BY-NC-ND 4.0.
