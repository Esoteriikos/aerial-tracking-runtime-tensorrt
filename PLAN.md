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

A YOLOv8 detector (trained on VisDrone, run through ONNX Runtime) feeding a
ByteTrack-style tracker at the published default settings: Kalman motion model,
two-stage IoU association (high-score then low-score detections), no appearance
model, no latency budget. Detection runs on every frame, however long it takes.

The baseline is implemented in this repo in C++ so that both trackers consume
identical detections. Level 2 cross-checks it against the Python ByteTrack in
`boxmot` on the same cached detections.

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

- **Inference backend interface.** `InferenceBackend::detect(frame) -> detections`.
  `OnnxRuntimeBackend` (CPU) is the backend used for every number in this repo.
  `TensorRtBackend` (FP16) is written behind the same interface with an engine
  build script, compiled only with `-DATR_WITH_TENSORRT=ON`, and is **untested**:
  this machine has no NVIDIA GPU.
- **Detector.** YOLOv8 exported to ONNX from a public VisDrone checkpoint
  (`mshamrai/yolov8n-visdrone` on Hugging Face, OpenRAIL licence; fallback:
  `ENOT-AutoDL/yolov8s_visdrone`, Apache-2.0). Letterbox preprocessing, output
  decoding and class-aware NMS live in the runtime. Model files are downloaded
  by a script, never committed.
- **Tracker.** Per-track constant-velocity Kalman filter on
  (cx, cy, aspect, h). Assignment by the Hungarian algorithm on a cost of
  (1 - IoU) blended with an appearance distance (HSV colour histogram, cosine).
  Track birth: a detection unmatched for `n_init` consecutive frames becomes
  confirmed. Track death: `max_age` frames without a match, where age counts
  frames the track should have been seen, not frames the detector ran. Dropped
  frames: the filter predicts forward by the real timestamp gap (dt in frames),
  so a 3-frame gap is one predict with dt=3, not three unit steps.
- **Latency budget.** Each frame has a deadline = arrival time + budget. Before
  detection, the scheduler estimates the detector's cost from an exponentially
  weighted mean of past runs. If the estimate would miss the deadline, detection
  is skipped and the frame is tracked on prediction alone. Every decision
  (run / skip, reason, estimate, actual) is logged as one JSON line per frame.
- **Failure replay.** Any sequence can be replayed with injected frame drops
  (random with a seed, or a fixed pattern) and timestamp jitter. Detections are
  cached per frame to a file so replays re-run only the tracker, and identity
  switches and recovery time are measured against ground truth.
- **Evaluation.** Python package `aerialtrack`: VisDrone-MOT loader, MOT-format
  writer, MOTA and IDF1 via `motmetrics`, latency percentiles, plots. Results
  as JSON and CSV in `results/`.

## Data

VisDrone2019-MOT validation split, 7 sequences, 2846 frames. The official
download is a Google Drive link behind an academic-use-only notice; the
Hugging Face mirror `Voxel51/visdrone-mot` carries the same frames and labels
in FiftyOne format (scene id, frame number, track id, class, bbox, occlusion,
ignore flag) and states CC BY-SA 3.0. The two statements disagree, so no frame
is committed to this repo; `scripts/download_data.py` fetches sequences and
converts them to MOTChallenge layout. Evaluation uses the VisDrone-MOT protocol:
the five classes car, bus, truck, van, pedestrian; ignored regions and
score-0 boxes removed from both prediction and ground truth.

## Toolchain

- Windows: MSYS2 mingw64 GCC 15.2, CMake, Ninja, OpenCV from pacman.
  ONNX Runtime 1.32.0 prebuilt win-x64 from the Microsoft GitHub release
  (`third_party/`, not committed), linked through its C API.
- Linux CI: Ubuntu Docker image with GCC, apt OpenCV, the same ONNX Runtime
  release for linux-x64. Catch2 and nlohmann-json via CMake FetchContent, pinned.
- No MSVC on this machine; MinGW was already installed, so it was used.

## Levels

1. **Works**: `scripts/run_quickstart.ps1` (or `.sh`) downloads one sequence
   and the model, builds, tracks it under a budget, writes MOT output and a
   latency log, and prints MOTA, IDF1 and p95 latency.
2. **Measured**: MOTA and IDF1 against budget (unbounded, 100, 66, 50, 33 ms)
   for the budgeted runtime and for the baseline that ignores the budget, on
   all 7 validation sequences, in `results/` and the README, with the sequences
   where the budgeted runtime loses named.
3. **Hard part**: ablations on the identity-keeping pieces: dt-aware prediction
   vs unit steps, appearance term on/off, age counting rule, with replay
   under drops and jitter showing each choice's effect on identity switches.
4. **Proven**: load test with a frame queue (arrival faster than budget),
   limits stated, write-up. Stereo pose replay on KITTI is a separate
   level-4 item and is not started.

## Done criteria

Level 1 is done when:

- A clone plus one command builds and runs on this CPU and prints MOTA, IDF1
  and p95 latency for at least one VisDrone-MOT validation sequence.
- The latency log shows at least one skipped detection under a tight budget
  and none under an unbounded one.
- Replay with injected drops runs and reports identity switches.
- C++ and Python tests pass locally and in a Linux Docker CI job.
- README follows STANDARDS layout with real numbers from `results/`.

## Decisions

- 2026-12-25: MinGW (MSYS2) chosen over installing MSVC; it was already present.
- 2026-12-25: ONNX Runtime from the Microsoft release zip, not pacman; MSYS2
  has no onnxruntime package for mingw64.
- 2026-12-25: data from the Hugging Face mirror of VisDrone-MOT val, no frames
  committed because the licence statements disagree.
- 2026-12-25: `motmetrics` over TrackEval: it is a plain pip package and gives
  MOTA and IDF1 directly; TrackEval needs its folder layout and gives HOTA,
  which is not the question here.
