#ifndef BASIC_INFER_H_
#define BASIC_INFER_H_

#include "detection_type_api.h"
#include <vector>
#include <string>

using namespace AIGO;

class BasicInfer
{
public:
    BasicInfer();
    virtual ~BasicInfer() = default;
    
    // 纯虚函数 - 子类必须实现
    virtual int Preprocess(ImgMat &input_img) = 0;
    virtual int Inference() = 0;
    virtual int Postprocess(std::vector<objinfo> &results) = 0;
    
    // 统一的推理接口
    int Run(ImgMat &input_img, std::vector<objinfo> &results);
    

protected:
    // 公共的NMS实现
    void Nms(std::vector<objinfo> &boxes, std::vector<objinfo> &result, float iou_threshold = 0.45f);
    
    // 公共的IOU计算
    float Iou(const objinfo &b1, const objinfo &b2);
    
    // 公共的排序函数
    static bool SortScore(const objinfo &box1, const objinfo &box2);
};

#endif // BASIC_INFER_H_