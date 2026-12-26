#pragma once
// Detector inference. Decoding, tracking and scheduling do not depend on which
// backend is behind this interface.
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "atr/types.hpp"

namespace atr {

struct BackendOptions {
    std::string model_path;  // .engine for tensorrt, .onnx for onnxruntime
    int device{0};
    // Low, because the trackers use weak detections to keep existing tracks.
    float score_thresh{0.1f};
    float nms_iou{0.7f};
};

class InferenceBackend {
public:
    virtual ~InferenceBackend() = default;
    // Preprocess, run and decode one BGR frame. Returns after the GPU is done.
    virtual std::vector<Detection> detect(const cv::Mat& frame_bgr) = 0;
    virtual std::string name() const = 0;
    virtual int input_width() const = 0;
    virtual int input_height() const = 0;
};

// kind: "tensorrt" or "onnxruntime". Throws std::runtime_error when the backend
// was not compiled in or the model cannot be loaded onto the GPU.
std::unique_ptr<InferenceBackend> make_backend(const std::string& kind, const BackendOptions& options);

std::unique_ptr<InferenceBackend> make_tensorrt_backend(const BackendOptions& options);
std::unique_ptr<InferenceBackend> make_onnx_cuda_backend(const BackendOptions& options);

}  // namespace atr
