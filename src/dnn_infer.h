#ifndef DNN_INFER_H_
#define DNN_INFER_H_

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <sys/time.h>
#include "detection_type_api.h"
#include "basic_infer.h"

using namespace AIGO;

class DnnInfer : public BasicInfer
{
public:
    DnnInfer(const std::string &model_path);
    ~DnnInfer() override;

    // 实现基类的虚函数
    int Preprocess(ImgMat &input_img) override;
    int Inference() override;
    int Postprocess(std::vector<objinfo> &results) override;

private:
    void ModelInit();
    
    std::string model_path_;
    
    cv::dnn::Net net_;
    
    cv::Mat blob_;  // 存储预处理后的输入数据
    std::vector<cv::Mat> outputs_;  // 存储推理输出
};

#endif // DNN_INFER_H_
