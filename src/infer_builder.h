#ifndef INFER_BUILDER_H_
#define INFER_BUILDER_H_

#include "basic_infer.h"
#include "trt_infer.h"
#include "dnn_infer.h"
#include <memory>
#include <string>


class InferBuilder {
public:
    static std::unique_ptr<BasicInfer> CreateInference(
        const std::string& engine_name,
        const std::string& model_path,
        const std::string& engine_path = "")
    {
        std::string name = engine_name;
        std::transform(name.begin(), name.end(), name.begin(), ::tolower);  // 转小写

        if (name == "tensorrt" || name == "trt") {
            return std::make_unique<TrtInfer>(model_path, engine_path);
        } 
        else if (name == "opencv" || name == "dnn") {
            return std::make_unique<DnnInfer>(model_path);
        }

    }
};

#endif // INFER_BUILDER_H_