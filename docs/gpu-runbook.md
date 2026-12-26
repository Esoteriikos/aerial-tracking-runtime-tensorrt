# GPU runbook

The commands for live runs with a TensorRT engine, in order, with the files each step writes.

## Machine

- Linux with one NVIDIA GPU of the Turing generation or newer and 8 GB of memory or more. Ubuntu 24.04 is what the packages below are named for.
- CUDA 12 and TensorRT 10, with the headers and the ONNX parser (`libnvinfer-dev` and `libnvonnxparsers-dev` from NVIDIA's CUDA repository, or the TensorRT archive with `TENSORRT_ROOT` pointing at it).
- 16 GB of main memory: the load test keeps 180 images per sequence in memory.
- 10 GB of free disk for the seven sequences and the Hugging Face cache.
- Nothing else running on the GPU or on the processor. These are timing runs.

Times below are estimates. Live runs play each sequence in real time, so most of them follow from the length of the data: 2846 frames at 30 per second are 95 seconds per setting.

## 1. Build and fetch (about 15 minutes, mostly download)

```bash
sudo apt install cmake g++ ninja-build libopencv-dev nlohmann-json3-dev catch2
uv sync
uv run scripts/download_data.py --all
uv run scripts/download_model.py --variant n --size 1344x768
cmake -S . -B build -G Ninja -DATR_WITH_TENSORRT=ON -DTENSORRT_ROOT=$TENSORRT_ROOT
cmake --build build
ctest --test-dir build --output-on-failure
```

The last command includes the tests marked `gpu` once step 2 has written an engine.

## 2. Engine and GPU tests (about 2 minutes)

```bash
build/atr_build_engine models/yolov8n-visdrone-1344x768.onnx models/yolov8n-visdrone-1344x768.engine
ATR_TEST_ENGINE=$PWD/models/yolov8n-visdrone-1344x768.engine \
ATR_TEST_IMAGE=$PWD/data/visdrone-mot-val/uav0000305_00000_v/img1/000001.jpg \
  ctest --test-dir build -L gpu --output-on-failure
```

The test compares the engine's boxes for the first frame of `uav0000305_00000_v` with the recorded ones in `tests/data`.

## 3. Quickstart (under a minute)

```bash
build/atr_track --seq data/visdrone-mot-val/uav0000305_00000_v \
  --model models/yolov8n-visdrone-1344x768.engine --budget-ms 16 --out out
uv run aerialtrack evaluate --seq data/visdrone-mot-val/uav0000305_00000_v --run out --out results/quickstart.json
```

Writes `results/quickstart.json`. `results/budgets_20ms_by_sequence.csv` has the same sequence with recorded detections; a very different accuracy points at the detector's boxes.

## 4. Accuracy against the budget (about 15 minutes)

```bash
uv run aerialtrack budgets --model models/yolov8n-visdrone-1344x768.engine --budgets 33,16 --suffix _gpu
```

Writes `results/budgets_gpu.csv`, `results/budgets_gpu_by_sequence.csv` and `results/budgets_gpu.json`.

| Run | Rows in `results/budgets_gpu.csv` |
|---|---|
| ByteTrack, no budget | `bytetrack`, empty budget |
| this runtime, no budget | `budgeted`, empty budget |
| ByteTrack, N ms | `bytetrack`, `budget_ms` = N |
| this runtime, N ms | `budgeted`, `budget_ms` = N, `late_results` = `rewind` |

Repeat with `--backend onnxruntime --model models/yolov8n-visdrone-1344x768.onnx --suffix _ort` in a build with `-DATR_WITH_ONNXRUNTIME=ON` to compare the two backends. That writes `results/budgets_ort.csv`.

## 5. Load (about 10 minutes)

```bash
uv run aerialtrack load --model models/yolov8n-visdrone-1344x768.engine --suffix _gpu
```

Writes `results/load_gpu.csv`: the share of frames answered on time at 30 to 480 frames per second, while the detector competes for the same machine.

## 6. Detector times for the replays (about 2 minutes)

```bash
mkdir -p recordings
for s in data/visdrone-mot-val/*/; do
  build/atr_track --seq "$s" --model models/yolov8n-visdrone-1344x768.engine \
    --record "recordings/$(basename "$s").jsonl" --out out
done
uv run aerialtrack failures --recordings recordings --drop-rates 0.3 --bursts 1,8 --jitters 10 --suffix _gpu
```

Writes `recordings/*.jsonl`, the engine's boxes and its time per frame, and `results/failures_gpu.csv`. The replay runs on the host and takes about 20 minutes.

## Provenance

`results/*.json` records the command, commit, GPU, driver and system of each step. Check that `gpu` is filled in before committing.
