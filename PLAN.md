# Plan: aerial-tracking-runtime-tensorrt

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

### `aerial-tracking-runtime-tensorrt` (backlog)

**Key features:** C++ tracker with Kalman prediction and TensorRT FP16 on VisDrone, MOTA at a p95 latency budget, stereo pose replay on KITTI

**Resume names:** Aerial Perception Runtime, Stereo Failure Replay Lab

Levels follow `STANDARDS.md`:

1. **Works**: one command runs the smallest honest version end to end.
2. **Measured**: compared with the obvious existing tool, numbers in README.
3. **Hard part**: own design for the difficult piece, with tests.
4. **Proven**: failure and load tests, limits, write-up.

Before level 1, write here: the question this answers, the baseline, the hard problem, and what "done" means.

