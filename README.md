# aerial-tracking-runtime-tensorrt

A C++ runtime that tracks small objects in drone video and answers every frame by a deadline. It answers one question: how accurately can objects be tracked when each frame has a fixed latency budget?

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

VisDrone2019-MOT validation split, all 7 sequences (`uv run scripts/download_data.py --all`). MOTA and IDF1 are pooled over sequences. p95 latency is the worst sequence, measured from a frame's arrival to its tracks.

### Accuracy against the budget

One command produces every row, in `results/budgets.csv`:

```bash
uv run aerialtrack budgets --model models/yolov8n-visdrone-1344x768.engine --budgets 33,16
```

| Tracker | Budget (ms) | Late detections | MOTA | IDF1 | Identity switches | p95 latency (ms) | GPU | Commit |
|---|---|---|---|---|---|---|---|---|
| ByteTrack | none | | | | | | | |
| budgeted | none | | | | | | | |
| ByteTrack | 33 | last answer stands | | | | | | |
| budgeted | 33 | rewind | | | | | | |
| ByteTrack | 16 | last answer stands | | | | | | |
| budgeted | 16 | rewind | | | | | | |

### Dropped frames and timestamp jitter

Record each sequence once, then replay the recordings with faults. Results go to `results/failures.csv`:

```bash
mkdir -p recordings
for s in data/visdrone-mot-val/*/; do
  build/atr_track --seq "$s" --model models/yolov8n-visdrone-1344x768.engine \
    --record "recordings/$(basename "$s").jsonl" --out out
done
uv run aerialtrack failures --recordings recordings --drop-rates 0.3 --bursts 1,8 --jitters 10
```

"Identity kept" is the share of objects tracked just before a gap that come back under the same id.

| Tracker | Fault | MOTA | IDF1 | Identity switches | Identity kept | GPU | Commit |
|---|---|---|---|---|---|---|---|
| ByteTrack | none | | | | | | |
| budgeted | none | | | | | | |
| ByteTrack | 30% dropped, single frames | | | | | | |
| budgeted | 30% dropped, single frames | | | | | | |
| ByteTrack | 30% dropped, runs of 8 | | | | | | |
| budgeted | 30% dropped, runs of 8 | | | | | | |
| ByteTrack | 10 ms jitter | | | | | | |
| budgeted | 10 ms jitter | | | | | | |

## Design

The hard part is keeping an object's identity across frames that have no detection of their own.

- **The detector runs beside the frame loop.** It works on the newest frame. A frame waits for its own detection only when that is expected before the deadline, and never past it.
- **A late result goes where it belongs.** It is applied at the time of the frame the detector saw. The tracks are then predicted from there to the current frame.
- **The tracks follow the camera.** Corners are tracked from frame to frame, and the shift, turn and zoom they agree on is applied to every track. This works on frames without a detection too.
- **Late frames are shed.** When frames arrive faster than they can be answered, one that can no longer meet its deadline is given up, so the frames behind it stay on time.
- **Prediction over real time.** The Kalman filter steps by the difference between timestamps, so three missing frames are one step of three frames.
- **Matching after a gap.** A small object can move further than its own width between two detections, which makes overlap zero. After a gap, boxes are grown by the track's position uncertainty before overlap is computed.
- **A miss needs evidence.** A track ages only on frames where the detector ran and did not find it. Skipped frames do not count against it.
- **Colour breaks ties.** Overlap decides which pairs may match. A colour histogram only ranks them.
- **Repeatable replay.** `atr_replay` runs trackers and scheduler on recorded detections with a clock driven by the recorded detector times. The same recording and seed give the same decisions.

## Tests

```bash
cmake -S . -B build && cmake --build build && ctest --test-dir build
uv run pytest
```

## Licence

- VisDrone is for academic use according to its authors. The [copy on Hugging Face](https://huggingface.co/datasets/Voxel51/visdrone-mot) that the script downloads states CC BY-SA 3.0. No images or labels are in this repository.
- The detector weights come from [EdgeFirst](https://huggingface.co/EdgeFirst/visdrone-yolov8-det) and are AGPL-3.0. They are downloaded, not redistributed.
- The code in this repository is MIT.

## Also listed as

Aerial Perception Runtime
