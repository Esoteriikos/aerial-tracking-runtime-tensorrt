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

- **Detections** come from YOLOv8n at 1344x768. They were recorded once with ONNX Runtime on a CPU, in FP32, by `tests/tools/record_detections.py`. An FP16 engine on a GPU will give slightly different boxes.
- **Detector time is set by hand** to 20 or 50 ms. It is not a measurement of any GPU.
- **Two clocks.** The budget, fault and ablation sweeps use a virtual clock that charges 1 ms per frame for the loop, so they are repeatable. Their latency columns follow from the times that were set. Only the load test runs in real time, and only its latencies are measurements.
- **Hardware** is a GitHub Actions runner with Ubuntu 24.04 on x86-64. Each `results/*.json` holds the command and commit.
- **No held-out data.** Defaults were chosen while looking at this split, first at two of its sequences and later at all seven. The numbers may flatter this tracker compared with new footage.

Accuracy on a GPU, with its real timings, is not measured yet. [gpu-runbook.md](gpu-runbook.md) has the commands.

### Is the baseline really ByteTrack?

`scripts/compare_bytetrack.py` runs the original Python files at a fixed commit on the same detections.

| Implementation | MOTA | IDF1 | Identity switches | Same box and id as the C++ version |
|---|---|---|---|---|
| this repository, C++ | 0.4514 | 0.6135 | 551 | |
| original, Python | 0.4517 | 0.6172 | 523 | 97.0% |
| original with continuous IoU | 0.4514 | 0.6135 | 551 | 99.98% |

The original counts whole pixels, so a box from x1 to x2 is x2 - x1 + 1 wide. That explains the difference. It is also slightly the better choice here, by 0.004 IDF1.

## Results

### Accuracy with a deadline

`results/budgets_20ms.csv` and `results/budgets_50ms.csv`. Frames arrive every 33 ms and the deadline is 16 ms.

| Tracker | Late detections | MOTA, 20 ms detector | IDF1 | MOTA, 50 ms detector | IDF1 |
|---|---|---|---|---|---|
| ByteTrack, no deadline | | 0.451 | 0.614 | 0.451 | 0.614 |
| this runtime, no deadline | | 0.460 | 0.672 | 0.460 | 0.672 |
| ByteTrack | last answer stands | 0.361 | 0.577 | 0.180 | 0.452 |
| this runtime | detector only runs when it fits | 0.150 | 0.434 | 0.150 | 0.434 |
| this runtime | applied at their own frame | 0.444 | 0.665 | 0.410 | 0.650 |

With no deadline, a 50 ms detector falls behind the camera by up to 16 seconds over a sequence.

The gain differs by sequence. With the 20 ms detector and the 16 ms deadline:

| Sequence | MOTA, ByteTrack | MOTA, this runtime | IDF1, ByteTrack | IDF1, this runtime |
|---|---|---|---|---|
| uav0000086_00000_v | **0.567** | 0.528 | **0.707** | 0.685 |
| uav0000117_02622_v | 0.247 | **0.379** | 0.474 | **0.637** |
| uav0000137_00458_v | 0.419 | **0.571** | 0.638 | **0.761** |
| uav0000182_00000_v | 0.243 | **0.445** | 0.605 | **0.724** |
| uav0000268_05773_v | **0.220** | 0.218 | **0.375** | 0.361 |
| uav0000305_00000_v | 0.453 | **0.507** | 0.726 | **0.746** |
| uav0000339_00001_v | 0.376 | **0.531** | 0.471 | **0.715** |

### Dropped frames and jitter

`results/failures.csv`, three seeds per fault. "Identity kept" is the share of objects tracked just before a gap that come back under the same id.

| Fault | Tracker | MOTA | IDF1 | Identity switches | Identity kept |
|---|---|---|---|---|---|
| 30% dropped, single frames | ByteTrack | 0.431 | 0.527 | 2803 | 91.5% |
| | this runtime | 0.461 | 0.667 | 481 | 97.7% |
| 30% dropped, runs of 8 | ByteTrack | 0.420 | 0.452 | 3081 | 58.9% |
| | this runtime | 0.457 | 0.647 | 593 | 90.3% |
| 10 ms jitter | ByteTrack | 0.451 | 0.614 | 1653 | |
| | this runtime | 0.461 | 0.676 | 450 | |

### What each part contributes

`results/ablations.csv`: IDF1 with one part taken out at a time.

| Taken out | Every frame | Dropped in runs of 8 | 10 ms jitter | 50 ms detector, 16 ms deadline |
|---|---|---|---|---|
| nothing | 0.672 | 0.647 | 0.676 | 0.650 |
| following the camera | 0.607 | 0.532 | 0.606 | 0.522 |
| late results at their own frame | | | | 0.501 |
| detector beside the loop | | | | 0.434 |
| real time step | 0.672 | 0.588 | 0.674 | |
| growing boxes after a gap | 0.672 | 0.611 | 0.669 | 0.645 |
| colour | 0.672 | 0.639 | 0.676 | 0.649 |
| not counting gaps as misses | 0.672 | 0.651 | 0.674 | 0.646 |

- With detections on every frame, dropped frames or jitter, following the camera matters most.
- Under a deadline, running the detector beside the loop and applying its results at their own frame matter even more. Without any one of the three, IDF1 falls from 0.650 to between 0.434 and 0.522.
- The real time step and the grown boxes help when frames are missing. With late detections, growing the boxes costs 0.008 MOTA for 0.005 IDF1.
- Colour helps a little under dropped frames and nowhere else.
- Not counting gaps as misses has no effect that these runs can show. It stays because it is the simpler rule.

### Load

`results/load.csv`: the first 180 frames of each sequence, in real time, with a 20 ms detector and a 16 ms deadline.

| Frames per second | ByteTrack without a deadline, p95 latency | This runtime, on time | p95 latency | MOTA | IDF1 |
|---|---|---|---|---|---|
| 30 | 21 ms | 100% | 7.3 ms | 0.482 | 0.705 |
| 60 | 637 ms | 100% | 7.6 ms | 0.461 | 0.698 |
| 120 | 2059 ms | 100% | 7.4 ms | 0.418 | 0.680 |
| 240 | 2762 ms | 76% | 15.6 ms | 0.244 | 0.528 |
| 480 | 3116 ms | 36% | 15.7 ms | 0.049 | 0.250 |

Latencies are those of the worst sequence. Up to 120 frames per second every frame is answered on time. At 240, frames arrive every 4.2 ms and following the camera alone takes about 5 ms, so frames are shed. How many depends on the runner: an earlier run of nearly the same code answered 97% on time. Of the frames that were answered at 240, nine were late.

### Stereo poses through faulty pairs

`atr_stereo` estimates the pose of a stereo camera and replays a sequence with faults. A stereo pair can fail quietly: when the right image is one frame old, every point gets a depth, and the depth is wrong.

The odometry checks each frame. It looks at how many matches agree on the pose, how far the pose is from where the car would be if it kept its motion, and how many rows apart matched points of the pair sit. A pair that is out of step gives no new depth, and the last sound one stays the reference. A frame without a usable pose is predicted over the real time.

`results/stereo.csv`: KITTI sequences 04, 06, 07 and 10, 3674 pairs, with ground truth from the GPS/IMU unit. Each fault hits 15% of the frames, three in a row, with three seeds. Drift is the mean translation error over all segments of 100 to 800 m, the KITTI odometry measure. "Error across a fault" is the position error picked up between the last good frame before a fault and the third good one after it.

| Fault | Odometry | Drift | Worst run | Error across a fault, mean | worst |
|---|---|---|---|---|---|
| none | frame to frame | 1.60% | 2.05% | | |
| | bridged | 1.61% | 2.07% | | |
| frames dropped | frame to frame | 9.71% | 41.95% | 0.25 m | 23.8 m |
| | bridged | 1.55% | 1.99% | 0.12 m | 0.8 m |
| right image one frame old | frame to frame | 8.75% | 36.56% | 1.20 m | 15.6 m |
| | bridged | 1.55% | 1.98% | 0.11 m | 0.8 m |
| dark images | frame to frame | 1.97% | 2.40% | 0.20 m | 4.6 m |
| | bridged | 1.79% | 2.43% | 0.13 m | 0.9 m |

- Both versions use the same corners, matching and pose solver. Frame to frame trusts every pair and repeats its last step when it finds no pose, or one faster than 60 m/s. It is not a full SLAM system, and neither is compared with one.
- Dark frames gain the least. On sequence 07 frame to frame is better there (2.16% against 2.35%), and on the short sequence 04 it is slightly better without faults, with dropped frames and with dark ones.
- One pair takes about 37 ms at the median with two runs side by side, so it keeps up with KITTI's 10 frames per second. It has no deadline logic.
- The recovery rule after a gap was fixed after a loss on sequence 10, which is one of the four reported here.

## Where it loses

- **A still camera.** On uav0000086 and uav0000268 ByteTrack does better with a deadline. On uav0000086 part of the reason is in the labels: ByteTrack's own output scores higher when it is shown one frame later (MOTA 0.566 against 0.547), so an old answer is not punished there.
- **Cost.** ByteTrack needs about 0.2 ms per frame. This tracker needs 5 to 7 ms, nearly all of it for following the camera. ByteTrack answers every frame on time at 480 frames per second, though with a MOTA below zero.
- **Deadlines under about 8 ms** cannot be kept on this hardware while the camera is followed. `--camera-motion 0` turns that off, at the price in the ablation table.
- **uav0000268**, a 4K sequence, stays near 0.22 MOTA for both trackers. The tracks built from the detector's output cover under a quarter of its labelled boxes, with either tracker and no deadline.

## What was tried and dropped

- **Running the detector only when it fits.** This was the first design. A detector slower than the deadline is then skipped almost always. A forced run every 20 frames keeps p95 latency inside the budget, but MOTA fell to -0.04 before the camera was followed, and is 0.15 with it. It is still there as `--late-results skip`.
- **A Mahalanobis gate on matches.** It raised identity switches from about 180 to 820 on two sequences, because the filter knew nothing of the camera's motion. `--gate-chi2` turns it on.
- **Colour in the match threshold.** It let pairs with weak overlap through. Overlap alone now decides which pairs are allowed, and colour ranks them.
- **One dense assignment problem per frame.** It took 6 to 8 ms at p95. Nearly every track has one candidate, so splitting the problem into independent groups brought it to about 0.2 ms with the same optimum.

## Other limits

- One shift, turn and zoom describes a distant ground plane well. Low flight over tall buildings breaks that assumption.
- Image decoding stands in for the camera and is not part of the latency.
- Scoring covers the five classes of the VisDrone-MOT protocol together: pedestrian, car, van, truck and bus.
- Sequences are played at 30 frames per second, because the dataset states no frame rate.
- Frames that never reached the runtime are not scored, so a drop shows as lost identity and not as misses. Frames that were shed do count as misses.
