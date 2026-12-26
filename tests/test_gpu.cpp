// The detector on the GPU against recorded boxes of the same frame. Needs
// ATR_TEST_ENGINE (or ATR_TEST_ONNX) and ATR_TEST_IMAGE, see docs/gpu-runbook.md.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "atr/backend.hpp"
#include "atr/detector_worker.hpp"

using namespace atr;

namespace {
std::string env(const char* name) {
    const char* v = std::getenv(name);
    return v ? v : "";
}

// Share of the confident boxes in `a` that `b` has too, with the same class.
double found(const std::vector<Detection>& a, const std::vector<Detection>& b) {
    int total = 0, hit = 0;
    for (const auto& x : a) {
        if (x.score < 0.4f) continue;
        ++total;
        hit += std::any_of(b.begin(), b.end(), [&](const Detection& y) {
            return y.class_id == x.class_id && iou(x.box, y.box) > 0.7f;
        });
    }
    return total ? static_cast<double>(hit) / total : 0;
}

void check(const std::string& kind, const std::string& model) {
    const std::string image_path = env("ATR_TEST_IMAGE");
    if (model.empty() || image_path.empty()) SKIP("no model or image given");
    const cv::Mat image = cv::imread(image_path);
    REQUIRE_FALSE(image.empty());
    BackendOptions options;
    options.model_path = model;
    const auto backend = make_backend(kind, options);
    const auto expected = read_recording(ATR_TEST_DATA "/uav0000305_first50.jsonl").at(1).dets;
    const auto dets = backend->detect(image);
    REQUIRE(found(expected, dets) > 0.9);
    REQUIRE(found(dets, expected) > 0.9);

    // The same from the detector's own thread.
    WallClock clock;
    ThreadedDetector worker([&](const FrameInfo&, const cv::Mat& m) { return FrameDetections{backend->detect(m), 0}; }, clock);
    FrameInfo frame;
    frame.index = 1;
    worker.offer({frame, image});
    worker.wait(1, clock.now_ms() + 10000);
    const auto results = worker.take();
    REQUIRE(results.size() == 1);
    REQUIRE(results[0].found.dets.size() == dets.size());
}
}  // namespace

#ifdef ATR_WITH_TENSORRT
TEST_CASE("the TensorRT engine finds the recorded boxes") { check("tensorrt", env("ATR_TEST_ENGINE")); }
#endif
#ifdef ATR_WITH_ONNXRUNTIME
TEST_CASE("ONNX Runtime with CUDA finds the recorded boxes") { check("onnxruntime", env("ATR_TEST_ONNX")); }
#endif
