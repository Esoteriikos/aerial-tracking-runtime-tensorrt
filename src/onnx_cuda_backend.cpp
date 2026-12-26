// ONNX Runtime with the CUDA execution provider.
#include <array>
#include <stdexcept>

#include <onnxruntime_cxx_api.h>
#include <onnxruntime_session_options_config_keys.h>

#include "atr/backend.hpp"
#include "atr/yolo.hpp"

namespace atr {
namespace {

class OnnxCudaBackend final : public InferenceBackend {
public:
    explicit OnnxCudaBackend(const BackendOptions& o) : options_(o) {
        Ort::SessionOptions so;
        so.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
        // Refuse graphs with nodes the CUDA provider cannot take, so a timing
        // never mixes GPU and host execution.
        so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
        OrtCUDAProviderOptions cuda{};
        cuda.device_id = o.device;
        cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchExhaustive;
        cuda.gpu_mem_limit = SIZE_MAX;
        cuda.do_copy_in_default_stream = 1;
        so.AppendExecutionProvider_CUDA(cuda);
        const std::basic_string<ORTCHAR_T> path(o.model_path.begin(), o.model_path.end());
        session_ = Ort::Session(env_, path.c_str(), so);

        Ort::AllocatorWithDefaultOptions alloc;
        input_name_ = session_.GetInputNameAllocated(0, alloc).get();
        output_name_ = session_.GetOutputNameAllocated(0, alloc).get();
        // Keep the type infos alive while their shape views are read.
        const auto in_info = session_.GetInputTypeInfo(0);
        const auto out_info = session_.GetOutputTypeInfo(0);
        const auto in = in_info.GetTensorTypeAndShapeInfo().GetShape();
        const auto out = out_info.GetTensorTypeAndShapeInfo().GetShape();
        if (in.size() != 4 || in[1] != 3 || in[2] <= 0 || in[3] <= 0) {
            throw std::runtime_error("model input must be a static [1,3,H,W] tensor");
        }
        if (out.size() != 3 || out[1] <= 4 || out[2] <= 0) {
            throw std::runtime_error("model output must be [1, 4+classes, anchors]");
        }
        shape_ = {1, 3, in[2], in[3]};
        num_classes_ = static_cast<int>(out[1]) - 4;
        num_anchors_ = static_cast<int>(out[2]);
    }

    std::vector<Detection> detect(const cv::Mat& frame) override {
        const Letterbox lb = letterbox_chw(frame, input_width(), input_height(), input_);
        const auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const Ort::Value in = Ort::Value::CreateTensor<float>(mem, input_.data(), input_.size(), shape_.data(), shape_.size());
        const char* in_name = input_name_.c_str();
        const char* out_name = output_name_.c_str();
        const auto out = session_.Run(Ort::RunOptions{nullptr}, &in_name, &in, 1, &out_name, 1);
        return nms(decode_yolov8(out[0].GetTensorData<float>(), num_classes_, num_anchors_, lb, frame.cols,
                                 frame.rows, options_.score_thresh), options_.nms_iou);
    }

    std::string name() const override { return "onnxruntime-cuda"; }
    int input_width() const override { return static_cast<int>(shape_[3]); }
    int input_height() const override { return static_cast<int>(shape_[2]); }

private:
    BackendOptions options_;
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "atr"};
    Ort::Session session_{nullptr};
    std::string input_name_, output_name_;
    std::array<int64_t, 4> shape_{};
    int num_classes_{0}, num_anchors_{0};
    std::vector<float> input_;
};

}  // namespace

std::unique_ptr<InferenceBackend> make_onnx_cuda_backend(const BackendOptions& options) {
    return std::make_unique<OnnxCudaBackend>(options);
}

}  // namespace atr
