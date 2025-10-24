#include "basic_infer.h"
#include <algorithm>
#include <sys/time.h>
#include <cstdio>

BasicInfer::BasicInfer() 
{
}

int BasicInfer::Run(ImgMat &input_img, std::vector<objinfo> &results) 
{
    struct timeval t1, t2;
    double timeuse;
    gettimeofday(&t1, NULL);
    
    int ret = Preprocess(input_img);
    ret = Inference();
    ret = Postprocess(results);
    
    gettimeofday(&t2, NULL);
    timeuse = 1000000*(t2.tv_sec - t1.tv_sec) + (t2.tv_usec - t1.tv_usec);
    printf("AI total time: %.4f ms\n", timeuse/1000);
    
    return ret;
}



void BasicInfer::Nms(std::vector<objinfo> &boxes, std::vector<objinfo> &result, float iou_threshold) 
{
    result.clear();
    std::sort(boxes.begin(), boxes.end(), SortScore);

    while (boxes.size() != 0) {
        result.push_back(boxes[0]);
        size_t index = 1;
        while (boxes.size() > index) {
            float iou = Iou(boxes[0], boxes[index]);
            if (iou > iou_threshold) {
                boxes.erase(boxes.begin() + index);
                continue;
            }
            ++index;
        }
        boxes.erase(boxes.begin());
    }
}

float BasicInfer::Iou(const objinfo &b1, const objinfo &b2) 
{
    float x1 = std::max(b1.x1, b2.x1);
    float y1 = std::max(b1.y1, b2.y1);
    float x2 = std::min(b1.x2, b2.x2);
    float y2 = std::min(b1.y2, b2.y2);
    float w = std::max(0.0f, x2 - x1 + 1);
    float h = std::max(0.0f, y2 - y1 + 1);
    float area = w * h;
    return area / (b1.area + b2.area - area);
}

bool BasicInfer::SortScore(const objinfo &box1, const objinfo &box2) 
{
    return box1.score > box2.score;
}
