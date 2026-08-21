#ifndef TRT_INFER_H_
#define TRT_INFER_H_

#include "NvInfer.h"
#include <cuda_runtime.h>
#include <sys/time.h> 
#include "detection_type_api.h"
#include "basic_infer.h"

using namespace AIGO;

class TrtInfer : public BasicInfer
{
public:
    TrtInfer(const std::string &onnx_file_path, const std::string &save_trt_file_path);
    ~TrtInfer() override;

    // 实现基类的虚函数
    int Preprocess(ImgMat &input_img) override;
    int Inference() override;
    int Postprocess(std::vector<objinfo> &results) override;
    
    std::vector<objinfo> Postprocess_1head();
    std::vector<objinfo> Postprocess_decodePlugin();
    std::vector<objinfo> Postprocess_efficientNmsPlugin();


private:
    void ModelInit();

    std::string onnx_file_path_;
    std::string save_trt_file_path_;

    int class_num_ = 0;
    int output_box_num_ = 0;

    int batch_size_ = 0;
    int input_channel_ = 0;

    int model_output_size_ = 0;

    // 动态分辨率支持
    int max_input_height_ = 0;
    int max_input_width_ = 0;
    int current_height_ = 0;
    int current_width_ = 0;
    bool is_dynamic_engine_ = false;  // 标记引擎是否支持动态输入

    size_t max_input_bytes_ = 0;
    size_t max_output_bytes_ = 0;
    int input_nums_ = 0;
    int output_nums_ = 0;

    nvinfer1::ICudaEngine *ptr_engine_ = nullptr;
    nvinfer1::IExecutionContext *ptr_context_ = nullptr;
    cudaStream_t stream_ = nullptr;

    void *buffers_[10] = {nullptr};        //cuda地址，初始化为nullptr
    std::vector<int64_t> buffers_data_size_;

    std::vector<void *> output_data_;       //存储后处理输出指针地址，不是连续float数据
    std::vector<float> preprocess_result_;  //存预处理输入数据，连续内存
};

#endif
