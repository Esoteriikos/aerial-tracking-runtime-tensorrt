#pragma once
// Small helpers shared by the TensorRT backend and the engine builder.
#include <cstdio>

#include <NvInfer.h>

namespace atr {

class TrtLogger final : public nvinfer1::ILogger {
public:
    explicit TrtLogger(Severity level = Severity::kWARNING) : level_(level) {}
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= level_) std::fprintf(stderr, "[tensorrt] %s\n", msg);
    }

private:
    Severity level_;
};

}  // namespace atr
