# Plan: aerial-tracking-runtime-tensorrt

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features (roadmap):** C++ tracker with Kalman prediction and TensorRT FP16 on VisDrone, MOTA at a p95 latency budget, stereo pose replay on KITTI

**Resume names:** Aerial Perception Runtime, Stereo Failure Replay Lab

## The question

How accurately can small objects in drone video be tracked when every frame
must be finished inside a fixed latency budget?

Drone footage (VisDrone) has many small, slow-moving objects, frequent
occlusion, and camera motion. A detector good enough for small objects is slow
on the hardware a drone carries. The usual answer is "run the detector on every
frame and accept whatever frame rate falls out". This project asks what happens
when the frame rate is fixed first and the tracker has to live with it.

## Baseline

A YOLOv8 detector trained on VisDrone feeding ByteTrack at its published
default settings: unit-step Kalman prediction, two-stage IoU association with
score fusion, no appearance term, no latency budget. Detection runs on every
frame, however long it takes.

The baseline is implemented in this repo in C++ so both trackers consume
identical detections. Level 2 cross-checks it against the Python ByteTrack on
the same recorded detections.

## The hard problem

Keeping track identity through occlusion and through frames where detection
did not run, while the per-frame wall time stays under budget. Three things
fight each other:

1. Small objects need high input resolution, which makes detection slow.
2. A fixed budget means some frames get no detection at all. The tracker must
   predict through those gaps and re-associate when detections return, without
   swapping identities.
3. Objects that disappear behind buildings or trees look the same as objects
   whose frame was dropped. The track-death rule has to tell them apart.

## Design (level 1)

- **Two layers.** `atr_core` holds everything that is not inference: box
  geometry, YOLO decoding, Kalman filter, assignment, both trackers, budget
  scheduler, replay schedule, file formats. It needs OpenCV only.
  `atr_backends` holds inference and needs CUDA.
- **Inference backend interface.** `InferenceBackend::detect(frame)`.
  - `TensorRtBackend` (primary): FP16 engine built from the ONNX file by
    `atr_build_engine`.
  - `OnnxCudaBackend` (alternative): ONNX Runtime with the CUDA execution
    provider and fallback to the CPU provider disabled, so a graph that does
    not run fully on the GPU is an error rather than a slow success.
- **Detector.** YOLOv8 n and s trained on VisDrone-DET, as published in ONNX by
  `EdgeFirst/visdrone-yolov8-det` on Hugging Face at 1344x768 and 640x640.
  Downloaded by a script, never committed.
- **Tracker.** Per-track constant-velocity Kalman filter on (cx, cy, aspect, h).
  Hungarian assignment on (1 - IoU) blended with an appearance distance (HSV
  colour histogram, cosine). Birth: `n_init` consecutive matches. Death:
  `max_misses` frames without a match, counting only frames on which the
  detector ran. Prediction uses the real time step from frame timestamps, so a
  3-frame gap is one predict with dt = 3.
- **Latency budget.** Deadline = arrival time + budget. Before detection the
  scheduler compares the slack with an exponentially weighted mean of past
  detector times. If it does not fit, the frame is tracked on prediction alone.
  After `max_skip` skips in a row detection is forced. Every decision is one
  JSON line: reason, slack, estimate, measured times.
- **Recorded detections.** `atr_track --record` writes each frame's detections
  with the measured detector time. `atr_replay` runs trackers and scheduler on
  that recording with a virtual clock driven by the recorded times, so budget
  decisions are repeatable and trackers are compared on identical detections.
- **Failure replay.** `atr_replay` injects frame drops (random or in bursts) and
  timestamp jitter from a seed. Identity switches and recovery after each gap
  are measured against ground truth.
- **Evaluation.** Python package `aerialtrack`: VisDrone-MOT loader, MOTA and
  IDF1 through `motmetrics`, latency percentiles, recovery statistics, plots.

## Data

VisDrone2019-MOT validation split: 7 sequences, 2846 frames. The official
download is a Google Drive link behind an academic-use notice. The Hugging Face
copy `Voxel51/visdrone-mot` has the same frames and labels and states
CC BY-SA 3.0. The two statements disagree, so no frame or label is committed;
`scripts/download_data.py` fetches sequences and writes MOTChallenge layout.

Scoring covers the five classes of the VisDrone-MOT protocol (pedestrian, car,
van, truck, bus), without separating classes. Boxes in ignored regions are
removed from both sides, and predictions matched to a class that is not scored
are removed. Frames that never reached the runtime are not scored, so a drop
shows up as an identity error and not as a block of misses.

## Toolchain

- Target: Linux, CUDA 12, TensorRT 10, OpenCV 4, GCC with C++20, CMake.
- Development: Windows with MSYS2 mingw64 GCC 15.2 for `atr_core`, its tests
  and `atr_replay`; Docker for the Linux build.
- CI: Docker image that builds `atr_core` and runs the C++ and Python tests.

## Levels

1. **Works**: on a CUDA machine, download one sequence and the model, build the
   engine, track under a budget, print MOTA, IDF1 and p95 latency.
2. **Measured**: MOTA and IDF1 against budget for the budgeted runtime and the
   baseline on all 7 sequences, with the sequences where the budgeted runtime
   loses named.
3. **Hard part**: ablations on the identity-keeping pieces (time-step-aware
   prediction, appearance term, miss counting) under drops and jitter.
4. **Proven**: load test with arrivals faster than the budget, limits, write-up.
   Stereo pose replay on KITTI belongs here.

## Done criteria

Level 1 is done when:

- On a CUDA machine a clone plus the quickstart commands print MOTA, IDF1 and
  p95 latency for one VisDrone-MOT validation sequence.
- The decision log shows skipped detections under a tight budget and none
  without a budget.
- Replay with injected drops reports identity switches and recovery.
- C++ and Python tests pass in the Docker CI job.
- README follows the STANDARDS layout.

## Status

Level 0, updated 2026-12-26. The code for level 1 is complete, but level 1
means the quickstart has run on a CUDA machine and that has not happened yet.

- Checked: core library, both trackers, scheduler, replay and scoring, by unit
  tests in CI and on real detections for two sequences (see below).
- Built, never executed on a GPU: `atr_track`, `atr_build_engine` and both
  backends. On Ubuntu 24.04 they compile and link against CUDA 12.6, ONNX
  Runtime 1.32 and the TensorRT 10.7 headers and ONNX parser. `libnvinfer`
  itself was replaced by an empty library in that check.
- Next for level 1: run the README quickstart on a CUDA machine.
- Next for level 2: run the two sweeps from the README, and compare the C++
  ByteTrack with the reference Python implementation on the same recordings.
- Not started: stereo pose replay on KITTI.

## Decisions

- 2026-12-25: MinGW (MSYS2) chosen over installing MSVC; it was already present.
- 2026-12-25: data from the Hugging Face copy of VisDrone-MOT val, no frames
  committed because the licence statements disagree.
- 2026-12-25: `motmetrics` over TrackEval: a plain pip package that gives MOTA
  and IDF1 directly. TrackEval adds HOTA, which is not the question here.
- 2026-12-25: GPU backends only. TensorRT FP16 is primary, ONNX Runtime with
  CUDA is the alternative; the CPU execution provider is not offered.
- 2026-12-25: detector weights from EdgeFirst (AGPL-3.0) because they are
  published as ONNX at a drone-video aspect ratio. They are downloaded by the
  user and not redistributed here.
- 2026-12-25: after a detection gap IoU is taken on boxes grown by the track's
  predicted position uncertainty. With detections ten frames apart a small object moves further
  than its own width, plain IoU is zero, and new tracks never confirm.
- 2026-12-25: the assignment solver charges the gate value for an unmatched
  pair, the same objective as the solver in the ByteTrack reference code.
- 2026-12-26: no Mahalanobis gate by default. It ignores camera motion and
  raised identity switches from about 180 to 820 on the two sequences below.
- 2026-12-26: overlap alone decides which pairs may match; colour only ranks
  them. Blending colour into the gate let weak overlaps through and cost MOTA.
- 2026-12-26: `max_skip` defaults to 20. At 10, one frame in eleven is a forced
  detection and p95 latency exceeds the budget.

## Development measurements

These guided the defaults above and are not results. Sequences
uav0000137_00458_v and uav0000305_00000_v (417 frames), YOLOv8n at 1344x768.
Detections were recorded on the development machine with ONNX Runtime on its
CPU, and the detector time was set to 20 ms by hand. Latency therefore says
nothing about a GPU.

| Setting | Tracker | MOTA | IDF1 | Identity switches |
|---|---|---|---|---|
| every frame | ByteTrack | 0.543 | 0.706 | 187 |
| every frame | budgeted | 0.538 | 0.708 | 150 |
| 30% of frames dropped in bursts of 8 | ByteTrack | 0.523 | 0.523 | 291 |
| 30% of frames dropped in bursts of 8 | budgeted | 0.526 | 0.569 | 213 |
| 16 ms budget, `max_skip` 10 | ByteTrack | 0.030 | 0.063 | 12 |
| 16 ms budget, `max_skip` 10 | budgeted | 0.229 | 0.512 | 176 |
| 16 ms budget, `max_skip` 20 | budgeted | 0.040 | 0.395 | 132 |

What they show:

- With a detection on every frame the budgeted tracker has no clear advantage.
- When the detector cannot fit the budget, holding p95 costs most of the
  accuracy: MOTA falls to 0.04. Running the detector beside the frame loop and
  merging its late result is the candidate for level 3.
- Predicting on noisy timestamps is slightly worse than ByteTrack's unit steps:
  with 10 ms jitter an earlier version scored IDF1 0.682 against 0.706.
