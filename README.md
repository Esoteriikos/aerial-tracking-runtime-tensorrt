# aerial-tracking-runtime-tensorrt

A C++ runtime that tracks small objects in drone video inside a fixed per-frame latency budget. It answers one question: how much tracking accuracy is left when every frame has a deadline?

A YOLOv8 detector runs on the GPU through TensorRT FP16, or through ONNX Runtime with the CUDA provider. When a detection would miss the deadline, the runtime skips it and moves the tracks forward by prediction.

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
uv run aerialtrack budgets --model models/yolov8n-visdrone-1344x768.engine --budgets 0,33,16,8,4
```

| Tracker | Budget (ms) | MOTA | IDF1 | Identity switches | p95 latency (ms) | Frames detected | GPU | Commit |
|---|---|---|---|---|---|---|---|---|
| ByteTrack | none | | | | | | | |
| budgeted | none | | | | | | | |
| budgeted | 33 | | | | | | | |
| budgeted | 16 | | | | | | | |
| budgeted | 8 | | | | | | | |
| budgeted | 4 | | | | | | | |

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

The hard part is keeping an object's identity across frames on which the detector did not run.

- **Deadline first.** Before each frame the scheduler compares the time left with a running average of the detector's cost. If it does not fit, the frame gets prediction only. A detection is forced after 20 skipped frames, which keeps forced overruns below one frame in twenty.
- **Prediction over real time.** The Kalman filter steps by the difference between timestamps, so three missing frames are one step of three frames.
- **Matching after a gap.** A small object can move further than its own width between two detections, which makes overlap zero. After a gap, boxes are grown by the track's position uncertainty before overlap is computed.
- **A miss needs evidence.** A track ages only on frames where the detector ran and did not find it. Skipped frames do not count against it.
- **Colour breaks ties.** Overlap decides which pairs may match. A colour histogram only ranks them.
- **Repeatable replay.** `atr_replay` runs trackers and scheduler on recorded detections with a clock driven by the recorded detector times. The same recording and seed give the same decisions.

Rejected:

- **A Mahalanobis gate on matches.** The filter does not model camera motion, so the gate rejects correct matches when the drone turns. `--gate-chi2` turns it on.
- **Colour blended into the match threshold.** It lets pairs with weak overlap through.
- **A learned appearance network.** It would compete with the detector for the same GPU milliseconds.

## Limits

- If the detector cannot finish inside the budget, p95 latency holds only because almost every frame is prediction. Accuracy drops sharply there. `--max-skip` trades latency for accuracy.
- The budgeted tracker is built for gaps. With a detection on every frame, expect it to be close to ByteTrack and not ahead of it.
- Camera motion is not compensated. Fast turns during a gap lose tracks.
- Prediction trusts frame timestamps, so clock jitter reaches the tracks.
- Image decoding stands in for the camera and is not part of the latency. Letterboxing, copies to and from the GPU and non-maximum suppression are.
- Scoring covers the five classes of the VisDrone-MOT protocol together: pedestrian, car, van, truck and bus.
- Sequences are played at 30 frames per second, because the dataset does not state a frame rate.

## Tests

```bash
cmake -S . -B build && cmake --build build && ctest --test-dir build
uv run pytest
```

## Data and model terms

- VisDrone is for academic use according to its authors. The [copy on Hugging Face](https://huggingface.co/datasets/Voxel51/visdrone-mot) that the script downloads states CC BY-SA 3.0. No images or labels are in this repository.
- The detector weights come from [EdgeFirst](https://huggingface.co/EdgeFirst/visdrone-yolov8-det) and are AGPL-3.0. They are downloaded, not redistributed.
- The code here is MIT.

## Also listed as

Aerial Perception Runtime, Stereo Failure Replay Lab
