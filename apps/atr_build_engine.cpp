// Build a TensorRT engine from an ONNX detector:
//   atr_build_engine model.onnx model.engine [--fp32]
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include <NvInfer.h>
#include <NvOnnxParser.h>

#include "../src/trt_common.hpp"

int main(int argc, char** argv) {
    const bool fp32 = argc == 4 && std::string(argv[3]) == "--fp32";
    if (argc != 3 && !fp32) {
        std::cerr << "atr_build_engine MODEL.onnx OUT.engine [--fp32]\n";
        return 2;
    }
    atr::TrtLogger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    if (!builder) { std::cerr << "cannot create TensorRT builder\n"; return 1; }
    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0));
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser->parseFromFile(argv[1], static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        for (int i = 0; i < parser->getNbErrors(); ++i) std::cerr << parser->getError(i)->desc() << "\n";
        return 1;
    }
    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    // FP16 lets the builder choose half precision per layer; inputs and outputs
    // stay float32.
    if (!fp32) config->setFlag(nvinfer1::BuilderFlag::kFP16);
    std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    if (!plan) { std::cerr << "engine build failed\n"; return 1; }
    std::ofstream out(argv[2], std::ios::binary);
    out.write(static_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
    if (!out) { std::cerr << "cannot write " << argv[2] << "\n"; return 1; }
    std::cout << argv[2] << ": " << (fp32 ? "fp32" : "fp16") << ", " << plan->size() << " bytes\n";
    return 0;
}
