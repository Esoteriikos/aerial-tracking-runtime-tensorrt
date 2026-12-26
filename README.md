# aerial-tracking-runtime-tensorrt

A C++ runtime that tracks small objects in drone video and answers every frame by a deadline, with a stereo pose replay for faulty cameras. It answers one question: how accurately can objects be tracked when each frame has a fixed latency budget?

A YOLOv8 detector runs on the GPU through TensorRT FP16, or through ONNX Runtime with the CUDA provider. The detector works beside the frame loop: a frame whose detection is still under way is answered from the tracks, moved to where the objects and the camera are now.

## Quickstart

You need Linux, an NVIDIA GPU, CUDA 12, [TensorRT 10](https://developer.nvidia.com/tensorrt) and [uv](https://docs.astral.sh/uv/). On Ubuntu 24.04:

```bash
sudo apt install cmake g++ ninja-build libopencv-dev nlohmann-json3-dev catch2
git clone https://github.com/Esoteriikos/aerial-tracking-runtime-tensorrt
cd aerial-tracking-runtime-tensorrt
uv sync
```

Fetch one sequence and the detector, build, and convert the detector to an FP16 engine for your GPU. Set `TENSORRT_ROOT` if TensorRT is not installed in a system path.

```bash
uv run scripts/download_data.py --sequence uav0000305_00000_v
uv run scripts/download_model.py --variant n --size 1344x768
cmake -S . -B build -G Ninja -DATR_WITH_TENSORRT=ON -DTENSORRT_ROOT=$TENSORRT_ROOT
cmake --build build
build/atr_build_engine models/yolov8n-visdrone-1344x768.onnx models/yolov8n-visdrone-1344x768.engine
```

Track the sequence at 30 frames per second with 16 ms per frame, then score it:

```bash
build/atr_track --seq data/visdrone-mot-val/uav0000305_00000_v \
  --model models/yolov8n-visdrone-1344x768.engine --budget-ms 16 --out out
uv run aerialtrack evaluate --seq data/visdrone-mot-val/uav0000305_00000_v --run out
```

`atr_track` prints a summary of the run. `aerialtrack evaluate` prints MOTA, IDF1, identity switches, p95 latency and how often the detector ran. The output directory holds:

| File | Content |
|---|---|
| `track.txt` | tracks in MOTChallenge format; the last column is 1 for a predicted box |
| `latency.jsonl` | one line per frame: decision, reason, slack, detector estimate, measured times |
| `summary.json` | the settings of the run and its counts |

### ONNX Runtime with CUDA

```bash
curl -L https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-gpu_cuda12-1.32.0.tgz | tar xz
cmake -S . -B build -G Ninja -DATR_WITH_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT=$PWD/onnxruntime-linux-x64-gpu_cuda12-1.32.0
cmake --build build
build/atr_track --backend onnxruntime --model models/yolov8n-visdrone-1344x768.onnx \
  --seq data/visdrone-mot-val/uav0000305_00000_v --budget-ms 16 --out out
```

The session does not allow operators to fall back to the host, so a model that does not fit the CUDA provider stops with an error.

## Results

All seven sequences of the VisDrone2019-MOT validation split, 2846 frames, pooled. The baseline is ByteTrack at its published settings on identical detections; the C++ version here reproduces 99.98% of the original Python tracker's boxes and ids when both measure overlap the same way.

The tables in the next three sections replay YOLOv8n detections (1344x768, FP32, recorded once on the host processor) with the detector time set to the stated value. The first two run on a repeatable virtual clock that charges 1 ms per frame for the loop; the third runs in real time. They ran on a GitHub Actions runner, Ubuntu 24.04 on x86-64, at commit `faf9905`.

### Every frame answered within 16 ms

Frames arrive every 33 ms and each has a 16 ms deadline, which is shorter than one detection.

| Tracker | Detector time | MOTA | IDF1 | Identity switches |
|---|---|---|---|---|
| ByteTrack | 20 ms | 0.361 | 0.577 | 421 |
| **this runtime** | 20 ms | **0.444** | **0.665** | **151** |
| ByteTrack | 50 ms | 0.180 | 0.452 | 610 |
| **this runtime** | 50 ms | **0.410** | **0.650** | **142** |

With the 50 ms detector and a deadline, the runtime reaches a higher IDF1 than ByteTrack does with no deadline at all (0.614).

```bash
uv run aerialtrack budgets --recordings recordings --detect-ms 20 --suffix _20ms --budgets 33,16
uv run aerialtrack budgets --recordings recordings --detect-ms 50 --suffix _50ms --budgets 33,16
```

### Identity through missing frames

30% of the frames never arrive, three seeds, detector on every frame that does. "Identity kept" is the share of objects tracked just before a gap that come back under the same id.

| Tracker | Missing frames | IDF1 | Identity switches | Identity kept |
|---|---|---|---|---|
| ByteTrack | one at a time | 0.527 | 2803 | 91.5% |
| **this runtime** | one at a time | **0.667** | **481** | **97.7%** |
| ByteTrack | 8 in a row | 0.452 | 3081 | 58.9% |
| **this runtime** | 8 in a row | **0.647** | **593** | **90.3%** |

```bash
uv run aerialtrack failures --recordings recordings --detect-ms 20 --drop-rates 0.3 --bursts 1,8 --jitters 10
```

### Four times the frame rate, still on time

The frame loop in real time, with a 20 ms detector and a 16 ms deadline, on the first 180 frames of each sequence. Latency runs from a frame's arrival to its tracks, for the worst sequence.

| Frames per second | Answered on time | p95 latency | IDF1 | IDF1 of ByteTrack, same deadline |
|---|---|---|---|---|
| 30 | 100% | 7.3 ms | **0.705** | 0.610 |
| 60 | 100% | 7.6 ms | **0.698** | 0.535 |
| 120 | 100% | 7.4 ms | **0.680** | 0.421 |

```bash
uv run aerialtrack load --recordings recordings --detect-ms 20
```

### Stereo poses through faulty pairs

`atr_stereo` replays a stereo camera with dropped frames, right images that are one frame old, and dark images. It checks every pair and bridges the ones it cannot trust. KITTI sequences 04, 06, 07 and 10, each fault on 15% of the frames, three in a row, three seeds. Drift is the KITTI odometry measure over 100 to 800 m, at commit `21ffcda` on the same kind of runner.

| Fault | Drift, frame to frame | Drift, bridged | Worst error across a fault, frame to frame | Worst error, bridged |
|---|---|---|---|---|
| frames dropped | 9.7% | **1.6%** | 23.8 m | **0.8 m** |
| right image one frame old | 8.7% | **1.5%** | 15.6 m | **0.8 m** |
| dark images | 2.0% | **1.8%** | 4.6 m | **0.9 m** |

Without any fault both drift 1.6%.

```bash
for s in 04 06 07 10; do uv run scripts/download_kitti.py --sequence $s; done
uv run aerialtrack stereo
```

### On a GPU, live

The detector runs as a TensorRT FP16 engine and all times are measured. [docs/gpu-runbook.md](docs/gpu-runbook.md) lists every step.

```bash
uv run aerialtrack budgets --model models/yolov8n-visdrone-1344x768.engine --budgets 33,16 --suffix _gpu
```

| Tracker | Budget (ms) | MOTA | IDF1 | Identity switches | p95 latency (ms) | GPU | Commit |
|---|---|---|---|---|---|---|---|
| ByteTrack | none | | | | | | |
| this runtime | none | | | | | | |
| ByteTrack | 33 | | | | | | |
| this runtime | 33 | | | | | | |
| ByteTrack | 16 | | | | | | |
| this runtime | 16 | | | | | | |

### Everything else

[docs/writeup.md](docs/writeup.md) has the results per sequence, the contribution of each part, the trade-offs and what was tried and dropped. The full numbers are in [results/](results). To repeat the replays, run the [measure workflow](.github/workflows/measure.yml), or make the recordings with `tests/tools/record_detections.py`.

## Design

The hard part is keeping an object's identity across frames that have no detection of their own.

- **The detector runs beside the frame loop.** It works on the newest frame. A frame waits for its own detection only when that is expected before the deadline, and never past it.
- **A late result goes where it belongs.** It is applied at the time of the frame the detector saw. The tracks are then predicted from there to the current frame.
- **The tracks follow the camera.** Corners are tracked from frame to frame, and the shift, turn and zoom they agree on is applied to every track. This works on frames without a detection too. With a 50 ms detector and a 16 ms deadline, IDF1 is 0.650 with it and 0.522 without.
- **Late frames are shed.** When frames arrive faster than they can be answered, one that can no longer meet its deadline is given up, so the frames behind it stay on time.
- **Prediction over real time.** The Kalman filter steps by the difference between timestamps, so three missing frames are one step of three frames.
- **Matching after a gap.** A small object can move further than its own width between two detections, which makes overlap zero. After a gap, boxes are grown by the track's position uncertainty before overlap is computed.
- **A stereo pair has to prove itself.** When matched points of a pair sit on different rows, its images were not taken together. Such a pair gives no depth, and the last sound one stays the reference.
- **Repeatable replay.** `atr_replay` runs trackers and scheduler on recorded detections with a clock driven by the recorded detector times. The same recording and seed give the same decisions.

## Tests

```bash
cmake -S . -B build && cmake --build build && ctest --test-dir build
uv run pytest
```

## Licence

- VisDrone is for academic use according to its authors. The [copy on Hugging Face](https://huggingface.co/datasets/Voxel51/visdrone-mot) that the script downloads states CC BY-SA 3.0. No images or labels are in this repository.
- The detector weights come from [EdgeFirst](https://huggingface.co/EdgeFirst/visdrone-yolov8-det) and are AGPL-3.0. They are downloaded, not redistributed.
- KITTI is CC BY-NC-SA 3.0. `scripts/download_kitti.py` reads the images it needs from the public archive; none are in this repository.
- The code in this repository is MIT.

## Also listed as

Aerial Perception Runtime, Stereo Failure Replay Lab
