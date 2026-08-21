#ifndef COMMON_HPP
#define COMMON_HPP

#include "NvOnnxParser.h"
#include "logging.h"
#include <cuda_runtime_api.h>
#include <dirent.h>
#include <fstream>
#include <numeric>
#include "NvInferPlugin.h" 

// These is necessary if we want to be able to write 1_GiB instead of 1.0_GiB.
// Since the return type is signed, -1_GiB will work as expected.
constexpr long long int operator"" _GiB(long long unsigned int val)
{
    return val * (1 << 30);
}
constexpr long long int operator"" _MiB(long long unsigned int val)
{
    return val * (1 << 20);
}
constexpr long long int operator"" _KiB(long long unsigned int val)
{
    return val * (1 << 10);
}

inline unsigned int GetElementSize(nvinfer1::DataType t)
{
    switch (t)
    {
        case nvinfer1::DataType::kINT32: return 4;
        case nvinfer1::DataType::kFLOAT: return 4;
        case nvinfer1::DataType::kHALF:  return 2;
        case nvinfer1::DataType::kBOOL:  return 1;
        case nvinfer1::DataType::kINT8:  return 1;
    }
    throw std::runtime_error("Invalid DataType.");
    return 0;
}

inline size_t GetTotalBytes(const nvinfer1::Dims& dims, nvinfer1::DataType dtype) {
    size_t elementCount = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        elementCount *= dims.d[i];
    }
    return elementCount * GetElementSize(dtype);
}

inline int64_t Volume(const nvinfer1::Dims &d)
{
    return std::accumulate(d.d, d.d + d.nbDims, 1, std::multiplies<int64_t>());
}

Logger gLogger{Logger::Severity::kINFO};
LogStreamConsumer gLogVerbose{LOG_VERBOSE(gLogger)};
LogStreamConsumer gLogInfo{LOG_INFO(gLogger)};
LogStreamConsumer gLogWarning{LOG_WARN(gLogger)};
LogStreamConsumer gLogError{LOG_ERROR(gLogger)};
LogStreamConsumer gLogFatal{LOG_FATAL(gLogger)};

void setReportableSeverity(Logger::Severity severity)
{
    gLogger.setReportableSeverity(severity);
    gLogVerbose.setReportableSeverity(severity);
    gLogInfo.setReportableSeverity(severity);
    gLogWarning.setReportableSeverity(severity);
    gLogError.setReportableSeverity(severity);
    gLogFatal.setReportableSeverity(severity);
}

bool ReadTrtFile(const std::string &engineFile, nvinfer1::ICudaEngine *&engine)
{
    std::string cached_engine;
    std::fstream file;
    std::cout << "loading filename from:" << engineFile << std::endl;
    nvinfer1::IRuntime *trtRuntime;
    file.open(engineFile, std::ios::binary | std::ios::in);         //以二进制模式打开文件且以只读模式打开文件

    if (!file.is_open())
    {
        std::cout << "read file error: " << engineFile << std::endl;
        cached_engine = "";
    }

    while (file.peek() != EOF)
    {
        std::stringstream buffer;
        buffer << file.rdbuf();
        cached_engine.append(buffer.str());
    }
    file.close();

    // 必须在创建runtime之前初始化插件注册表
    initLibNvInferPlugins(&gLogger.getTRTLogger(), "");

    trtRuntime = nvinfer1::createInferRuntime(gLogger.getTRTLogger());
    engine = trtRuntime->deserializeCudaEngine(cached_engine.data(), cached_engine.size(), nullptr);
    std::cout << "deserialize done" << std::endl;

    return true;
}

void OnnxToTRTModel(const std::string &modelFile, const std::string &filename, nvinfer1::ICudaEngine *&engine, const int &BATCH_SIZE)
{   
    // 在构建引擎之前也需要初始化插件注册表
    initLibNvInferPlugins(&gLogger.getTRTLogger(), "");

    // 1、create the builder
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(gLogger.getTRTLogger());
    assert(builder != nullptr);

    // 2、创建 Network(Explicit batch) 和 BuilderConfig
    const auto explicitBatch = 1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = builder->createNetworkV2(explicitBatch);
    auto config = builder->createBuilderConfig();

    // 3、解析 ONNX
    auto parser = nvonnxparser::createParser(*network, gLogger.getTRTLogger());
    if (!parser->parseFromFile(modelFile.c_str(), static_cast<int>(gLogger.getReportableSeverity())))
    {
        gLogError << "Failure while parsing ONNX file" << std::endl;
    }

    // 4、检测输入是否为动态尺寸，如果是动态则设置优化 profile
    auto input = network->getInput(0);
    const char* input_name = input->getName();
    nvinfer1::Dims input_dims = input->getDimensions();
    
    // 检查是否有动态维度（即维度值为 -1）
    bool is_dynamic_input = false;
    for (int i = 0; i < input_dims.nbDims; ++i) {
        if (input_dims.d[i] == -1) {
            is_dynamic_input = true;
            break;
        }
    }
    
    if (is_dynamic_input) {
        int c = input_dims.d[1];
        nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
        // 这里假设batch=1，通道数c，动态h,w
        profile->setDimensions(input_name, nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims4{1, c, 512, 512});
        profile->setDimensions(input_name, nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims4{1, c, 960, 960});
        profile->setDimensions(input_name, nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims4{1, c, 1920, 1920});
        config->addOptimizationProfile(profile);
    }

    // 5、 Builder 配置
    config->setMaxWorkspaceSize(4_GiB);
    config->setFlag(nvinfer1::BuilderFlag::kFP16);

    // 6、 构建 Engine
    std::cout << "start building engine" << std::endl;
    engine = builder->buildEngineWithConfig(*network, *config);
    std::cout << "build engine done" << std::endl;
    assert(engine);

    std::cout << "Engine created with " << engine->getNbOptimizationProfiles() << " optimization profiles." << std::endl;

    // we can destroy the parser
    parser->destroy();
    // save engine
    nvinfer1::IHostMemory *data = engine->serialize();
    std::ofstream file;
    file.open(filename, std::ios::binary | std::ios::out);
    std::cout << "writing engine file..." << std::endl;
    file.write((const char *)data->data(), data->size());
    std::cout << "save engine file done" << std::endl;
    file.close();

    // then close everything down in correct order
    data->destroy();
    config->destroy();
    network->destroy();
    builder->destroy();
}

#endif
