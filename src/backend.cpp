#include "atr/backend.hpp"

#include <stdexcept>

namespace atr {

std::unique_ptr<InferenceBackend> make_backend(const std::string& kind, const BackendOptions& options) {
    if (kind == "tensorrt") {
#ifdef ATR_WITH_TENSORRT
        return make_tensorrt_backend(options);
#else
        throw std::runtime_error("built without TensorRT (configure with -DATR_WITH_TENSORRT=ON)");
#endif
    }
    if (kind == "onnxruntime") {
#ifdef ATR_WITH_ONNXRUNTIME
        return make_onnx_cuda_backend(options);
#else
        throw std::runtime_error("built without ONNX Runtime (configure with -DATR_WITH_ONNXRUNTIME=ON)");
#endif
    }
    throw std::runtime_error("unknown backend: " + kind);
}

}  // namespace atr
