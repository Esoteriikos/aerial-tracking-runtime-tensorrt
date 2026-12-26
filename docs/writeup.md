# Tracking small objects from a drone when every frame has a deadline

## The question

How accurately can small objects in drone video be tracked when each frame must be answered within a fixed time?

A detector that finds small objects is slow, because it needs a large input. The usual choice is to run it on every frame and accept the frame rate that results. Here the deadline comes first, and the tracker has to work with whatever the detector delivers in time.

The baseline is ByteTrack at its published settings. It is implemented in C++ in this repository so that both trackers get the same detections.

## The design

**The detector runs beside the frame loop.** It takes the newest frame, works on it in its own thread and hands back a result that is usually one or two frames old. A frame waits for its own result only when that is expected before the deadline.

**A late result is applied at the frame it belongs to.** The tracker's state always stands at the last frame with a detection. Showing the tracks on the current frame is a prediction from there that changes no state. When a result arrives, it updates the state at its own time, and the next prediction starts from it. Only one detection is under way at a time, so results come in order and no history has to be kept.

**The tracks follow the camera.** When a drone turns, everything in the picture moves at once. The Kalman filter takes that for object motion and learns it several frames late. The runtime follows up to 300 corners between frames, fits one shift, turn and zoom to them with RANSAC, and applies it to every track. This uses the current image, so it also helps frames that have no detection yet.

**Frames that cannot be on time are shed.** When frames arrive faster than the loop can answer them, a queue makes every later frame late as well. A frame that has waited too long gets no answer. When a detection comes back with no time to spare, the frame is answered first and the detection is worked in afterwards.

**Gaps are measured in time.** Prediction covers the time between timestamps, and after a gap boxes are grown by the uncertainty of the track's position before overlap is computed.

## How it was measured

The tracker results use all seven sequences of the VisDrone2019-MOT validation split, 2846 frames.

- **Detections** come from YOLOv8n at 1344x768. They were recorded once with ONNX Runtime on a CPU, in FP32, by `tests/tools/record_detections.py`.
- **Detector time is set by hand** to 20 or 50 ms. It is an input of the experiment and not a timing of the detector.
- **Two clocks.** The budget, fault and ablation sweeps use a virtual clock that charges 1 ms per frame for the loop, so they are repeatable. Their latency columns follow from the times that were set. The load test runs in real time and measures the frame loop.
- **Hardware** is a GitHub Actions runner with Ubuntu 24.04 on x86-64. Each `results/*.json` holds the command and commit.
- **Defaults** of the tracker were chosen on this same split.
- **Scoring** covers the five classes of the VisDrone-MOT protocol together: pedestrian, car, van, truck and bus. Frames that never reached the runtime are not scored, so a drop shows as lost identity. Frames that were shed count as misses.
- **Playback** is 30 frames per second, except in the load test. Images are decoded before a frame arrives.

[gpu-runbook.md](gpu-runbook.md) has the commands for live runs with a TensorRT engine.

### Is the baseline really ByteTrack?

`scripts/compare_bytetrack.py` runs the original Python files at a fixed commit on the same detections.

| Implementation | MOTA | IDF1 | Identity switches |
|---|---|---|---|
| this repository, C++ | 0.4514 | 0.6135 | 551 |
| original, Python | 0.4517 | 0.6172 | 523 |
| original with continuous IoU | 0.4514 | 0.6135 | 551 |

The original counts whole pixels, so a box from x1 to x2 is x2 - x1 + 1 wide. The C++ version measures boxes continuously. With the same continuous formula, 99.98% of the boxes and ids are identical; with the whole-pixel formula, 97.0% are.

## Results

### Accuracy with a deadline

`results/budgets_20ms.csv` and `results/budgets_50ms.csv`. Frames arrive every 33 ms and the deadline is 16 ms.

| Tracker | Late detections | MOTA, 20 ms detector | IDF1 | MOTA, 50 ms detector | IDF1 |
|---|---|---|---|---|---|
| ByteTrack, no deadline | waited for | 0.451 | 0.614 | 0.451 | 0.614 |
| this runtime, no deadline | waited for | 0.460 | 0.672 | 0.460 | 0.672 |
| ByteTrack | last answer stands | 0.361 | 0.577 | 0.180 | 0.452 |
| this runtime | detector only runs when it fits | 0.150 | 0.434 | 0.150 | 0.434 |
| this runtime | applied at their own frame | 0.444 | 0.665 | 0.410 | 0.650 |

With no deadline, a 50 ms detector falls behind the camera by up to 16 seconds over a sequence.

By sequence, with the 20 ms detector and the 16 ms deadline:

| Sequence | MOTA, ByteTrack | MOTA, this runtime | IDF1, ByteTrack | IDF1, this runtime |
|---|---|---|---|---|
| uav0000086_00000_v | 0.567 | 0.528 | 0.707 | 0.685 |
| uav0000117_02622_v | 0.247 | 0.379 | 0.474 | 0.637 |
| uav0000137_00458_v | 0.419 | 0.571 | 0.638 | 0.761 |
| uav0000182_00000_v | 0.243 | 0.445 | 0.605 | 0.724 |
| uav0000268_05773_v | 0.220 | 0.218 | 0.375 | 0.361 |
| uav0000305_00000_v | 0.453 | 0.507 | 0.726 | 0.746 |
| uav0000339_00001_v | 0.376 | 0.531 | 0.471 | 0.715 |

### Dropped frames and jitter

`results/failures.csv`, three seeds per fault. "Identity kept" is the share of objects tracked just before a gap that come back under the same id.

| Fault | Tracker | MOTA | IDF1 | Identity switches | Identity kept |
|---|---|---|---|---|---|
| 30% dropped, single frames | ByteTrack | 0.431 | 0.527 | 2803 | 91.5% |
| 30% dropped, single frames | this runtime | 0.461 | 0.667 | 481 | 97.7% |
| 30% dropped, runs of 8 | ByteTrack | 0.420 | 0.452 | 3081 | 58.9% |
| 30% dropped, runs of 8 | this runtime | 0.457 | 0.647 | 593 | 90.3% |

With 10 ms of timestamp jitter and no missing frames:

| Tracker | MOTA | IDF1 | Identity switches |
|---|---|---|---|
| ByteTrack | 0.451 | 0.614 | 1653 |
| this runtime | 0.461 | 0.676 | 450 |

### What each part contributes

`results/ablations.csv`: IDF1 with one part taken out at a time.

| Taken out | Every frame | Dropped in runs of 8 | 10 ms jitter |
|---|---|---|---|
| nothing | 0.672 | 0.647 | 0.676 |
| following the camera | 0.607 | 0.532 | 0.606 |
| real time step | 0.672 | 0.588 | 0.674 |
| growing boxes after a gap | 0.672 | 0.611 | 0.669 |
| colour | 0.672 | 0.639 | 0.676 |
| not counting gaps as misses | 0.672 | 0.651 | 0.674 |

With a 50 ms detector and a 16 ms deadline:

| Taken out | IDF1 |
|---|---|
| nothing | 0.650 |
| detector beside the loop | 0.434 |
| late results at their own frame | 0.501 |
| following the camera | 0.522 |
| growing boxes after a gap | 0.645 |
| not counting gaps as misses | 0.646 |
| colour | 0.649 |

- With detections on every frame, dropped frames or jitter, following the camera matters most.
- Under a deadline, running the detector beside the loop and applying its results at their own frame matter even more. Without any one of the three, IDF1 falls from 0.650 to between 0.434 and 0.522.
- The real time step and the grown boxes matter when frames are missing.
- Colour and the rule for counting misses change IDF1 by 0.008 or less.

### Load

`results/load.csv`: the first 180 frames of each sequence, in real time, with a 20 ms detector and a 16 ms deadline.

| Frames per second | ByteTrack without a deadline, p95 latency | This runtime, on time | p95 latency | MOTA | IDF1 |
|---|---|---|---|---|---|
| 30 | 21 ms | 100% | 7.3 ms | 0.482 | 0.705 |
| 60 | 637 ms | 100% | 7.6 ms | 0.461 | 0.698 |
| 120 | 2059 ms | 100% | 7.4 ms | 0.418 | 0.680 |
| 240 | 2762 ms | 76% | 15.6 ms | 0.244 | 0.528 |
| 480 | 3116 ms | 36% | 15.7 ms | 0.049 | 0.250 |

Latencies are those of the worst sequence. Up to 120 frames per second every frame is answered on time. At 240, frames arrive every 4.2 ms and the loop needs 5 to 6 ms per frame, nearly all of it to follow the camera, so frames are shed. The table shows the run of commit `faf9905`; a run of a slightly earlier version on another runner answered 97% on time at that rate.

### Stereo poses through faulty pairs

`atr_stereo` estimates the pose of a stereo camera and replays a sequence with faults. A stereo pair can fail quietly: when the right image is one frame old, every point gets a depth, and the depth is wrong.

The odometry checks each frame. It looks at how many matches agree on the pose, how far the pose is from where the car would be if it kept its motion, and how many rows apart matched points of the pair sit. A pair that is out of step gives no new depth, and the last sound one stays the reference. A frame without a usable pose is predicted over the real time.

`results/stereo.csv`: KITTI sequences 04, 06, 07 and 10, 3674 pairs, with ground truth from the GPS/IMU unit. Each fault hits 15% of the frames, three in a row, with three seeds. Drift is the mean translation error over all segments of 100 to 800 m, the KITTI odometry measure. "Error across a fault" is the position error picked up between the last good frame before a fault and the third good one after it. Without faults, frame to frame drifts 1.60% and bridged 1.61%.

| Fault | Odometry | Drift | Worst run | Error across a fault, mean | worst |
|---|---|---|---|---|---|
| frames dropped | frame to frame | 9.71% | 41.95% | 0.25 m | 23.8 m |
| frames dropped | bridged | 1.55% | 1.99% | 0.12 m | 0.8 m |
| right image one frame old | frame to frame | 8.75% | 36.56% | 1.20 m | 15.6 m |
| right image one frame old | bridged | 1.55% | 1.98% | 0.11 m | 0.8 m |
| dark images | frame to frame | 1.97% | 2.40% | 0.20 m | 4.6 m |
| dark images | bridged | 1.79% | 2.43% | 0.13 m | 0.9 m |

Both versions use the same corners, matching and pose solver. Frame to frame trusts every pair and repeats its last step when it finds no pose, or one faster than 60 m/s. One pair takes about 37 ms at the median, with two runs side by side. Sequence 10 was also used to develop the recovery after a gap.

## What was rejected and why

- **Running the detector only when it fits.** This was the first design. A detector slower than the deadline is then skipped on almost every frame: MOTA is 0.150, against 0.444 with the detector beside the loop. `--late-results skip` selects it.
- **A Mahalanobis gate on matches.** It raised identity switches from about 180 to 820 on two sequences, because the filter knew nothing of the camera's motion. `--gate-chi2` turns it on.
- **Colour in the match threshold.** It let pairs with weak overlap through. Overlap alone now decides which pairs are allowed, and colour ranks them.
- **One dense assignment problem per frame.** It took 6 to 8 ms at p95. Nearly every track has one candidate, so splitting the problem into independent groups brought it to about 0.2 ms with the same optimum.
