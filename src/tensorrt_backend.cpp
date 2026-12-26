// TensorRT 10 runtime for an engine written by atr_build_engine.
#include <fstream>
#include <iterator>
#include <stdexcept>

#include <cuda_runtime_api.h>

#include "atr/backend.hpp"
#include "atr/yolo.hpp"
#include "trt_common.hpp"

namespace atr {
namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct PinnedDelete { void operator()(float* p) const { cudaFreeHost(p); } };
struct DeviceDelete { void operator()(void* p) const { cudaFree(p); } };
using Pinned = std::unique_ptr<float, PinnedDelete>;
using Device = std::unique_ptr<void, DeviceDelete>;

Pinned pinned(size_t floats) {
    void* p = nullptr;
    check(cudaMallocHost(&p, floats * sizeof(float)), "cudaMallocHost");
    return Pinned(static_cast<float*>(p));
}
Device device(size_t floats) {
    void* p = nullptr;
    check(cudaMalloc(&p, floats * sizeof(float)), "cudaMalloc");
    return Device(p);
}

struct Stream {
    cudaStream_t s{};
    Stream() { check(cudaStreamCreate(&s), "cudaStreamCreate"); }
    ~Stream() { cudaStreamDestroy(s); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

class TensorRtBackend final : public InferenceBackend {
public:
    explicit TensorRtBackend(const BackendOptions& o) : options_(o) {
        check(cudaSetDevice(o.device), "cudaSetDevice");
        std::ifstream f(o.model_path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open engine " + o.model_path);
        const std::vector<char> blob{std::istreambuf_iterator<char>(f), {}};
        runtime_.reset(nvinfer1::createInferRuntime(logger_));
        if (!runtime_) throw std::runtime_error("cannot create TensorRT runtime");
        engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
        if (!engine_) {
            throw std::runtime_error("cannot load " + o.model_path +
                                     "; engines are tied to the GPU and TensorRT version, rebuild with atr_build_engine");
        }
        context_.reset(engine_->createExecutionContext());
        if (!context_) throw std::runtime_error("cannot create execution context");

        const char* in = nullptr;
        const char* out = nullptr;
        for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
            const char* name = engine_->getIOTensorName(i);
            (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT ? in : out) = name;
        }
        if (!in || !out || engine_->getNbIOTensors() != 2) throw std::runtime_error("engine must have one input and one output");
        if (engine_->getTensorDataType(in) != nvinfer1::DataType::kFLOAT ||
            engine_->getTensorDataType(out) != nvinfer1::DataType::kFLOAT) {
            throw std::runtime_error("engine input and output must be float32");
        }
        const auto id = engine_->getTensorShape(in);
        const auto od = engine_->getTensorShape(out);
        if (id.nbDims != 4 || od.nbDims != 3 || od.d[1] <= 4) throw std::runtime_error("engine is not a YOLOv8 detector");
        net_h_ = static_cast<int>(id.d[2]);
        net_w_ = static_cast<int>(id.d[3]);
        num_classes_ = static_cast<int>(od.d[1]) - 4;
        num_anchors_ = static_cast<int>(od.d[2]);
        in_floats_ = size_t{3} * net_w_ * net_h_;
        out_floats_ = static_cast<size_t>(od.d[1]) * num_anchors_;

        host_in_ = pinned(in_floats_);
        host_out_ = pinned(out_floats_);
        dev_in_ = device(in_floats_);
        dev_out_ = device(out_floats_);
        if (!context_->setTensorAddress(in, dev_in_.get()) || !context_->setTensorAddress(out, dev_out_.get())) {
            throw std::runtime_error("cannot bind engine tensors");
        }
    }

    std::vector<Detection> detect(const cv::Mat& frame) override {
        // The current device is per thread, and detection may run on its own.
        check(cudaSetDevice(options_.device), "cudaSetDevice");
        const Letterbox lb = letterbox_chw(frame, net_w_, net_h_, scratch_);
        std::copy(scratch_.begin(), scratch_.end(), host_in_.get());
        const cudaStream_t s = stream_.s;
        check(cudaMemcpyAsync(dev_in_.get(), host_in_.get(), in_floats_ * sizeof(float), cudaMemcpyHostToDevice, s), "copy to GPU");
        if (!context_->enqueueV3(s)) throw std::runtime_error("TensorRT inference failed");
        check(cudaMemcpyAsync(host_out_.get(), dev_out_.get(), out_floats_ * sizeof(float), cudaMemcpyDeviceToHost, s), "copy from GPU");
        check(cudaStreamSynchronize(s), "cudaStreamSynchronize");
        return nms(decode_yolov8(host_out_.get(), num_classes_, num_anchors_, lb, frame.cols, frame.rows,
                                 options_.score_thresh), options_.nms_iou);
    }

    std::string name() const override { return "tensorrt"; }
    int input_width() const override { return net_w_; }
    int input_height() const override { return net_h_; }

private:
    BackendOptions options_;
    // Declaration order matters: members are destroyed bottom to top.
    TrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    Stream stream_;
    Pinned host_in_, host_out_;
    Device dev_in_, dev_out_;
    size_t in_floats_{0}, out_floats_{0};
    int net_w_{0}, net_h_{0}, num_classes_{0}, num_anchors_{0};
    std::vector<float> scratch_;
};

}  // namespace

std::unique_ptr<InferenceBackend> make_tensorrt_backend(const BackendOptions& options) {
    return std::make_unique<TensorRtBackend>(options);
}

}  // namespace atr
