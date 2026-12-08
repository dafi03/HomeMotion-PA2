# HomeMotion (PA2): IMU-based knee and hip kinematics for movement-symmetry analysis

Five Movesense IMUs (pelvis, both thighs, both shanks; 104 Hz) record a sit-to-stand protocol with normal and
deliberately faulty blocks. The Python pipeline synchronises the sensors, calibrates each knee's hinge axis, computes
knee flexion, hip angles and lower-back tilt, detects the repetitions, and reports per-repetition metrics, a
left/right Symmetry Index and fault-vs-normal changes; on the measurement day (26 Nov 2026, two subjects) it was
validated against a Vicon motion-capture system. ZHAW project work PA2, 2026.

**Start here: [INSTRUCTION.md](INSTRUCTION.md)** (what the project does and found, repository map, data, pipeline,
settings, how to run, tests, limitations).

**Data:** participant data are not public for privacy reasons. The repository contains the code, the tests with
their golden snapshot, the thesis figures and, as example data, two pilot sessions of the author (11 Oct and 8 Oct
2026, in `data/raw/`); no other recordings, meta files or analysis outputs.

Code: PolyForm Noncommercial License 1.0.0 (see LICENSE). Figures and report: CC BY-NC-ND 4.0."