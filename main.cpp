#include "src/infer_builder.h"
#include <opencv2/opencv.hpp>
#include <memory>

void swapYUV_I420toNV12(unsigned char* i420bytes, unsigned char* nv12bytes, int width, int height)
{    
    int nLenY = width * height;    
    int nLenU = nLenY / 4;
    memcpy(nv12bytes, i420bytes, width * height);
    for(int i = 0; i < nLenU; i++){        
        nv12bytes[nLenY + 2 * i] = i420bytes[nLenY + i];              // U        
        nv12bytes[nLenY + 2 * i + 1] = i420bytes[nLenY + nLenU + i];        // V    
    }
}

void BGR2YUV_nv12(cv::Mat src, cv::Mat &dst)
{    
    int w_img = src.cols;    
    int h_img = src.rows;    
    dst = cv::Mat(h_img*1.5, w_img, CV_8UC1, cv::Scalar(0));    
    cv::Mat src_YUV_I420(h_img*1.5, w_img, CV_8UC1, cv::Scalar(0));  //YUV_I420    
    cvtColor(src, src_YUV_I420, cv::COLOR_BGR2YUV_I420);    
    swapYUV_I420toNV12(src_YUV_I420.data, dst.data, w_img, h_img);
}

void draw(cv::Mat rsz_img, const std::vector<objinfo> dets)
{

    for (int i = 0; i < dets.size(); i++)
    {
        
        cv::Point p1, p2;
        p1.x = dets[i].x1;
        p1.y = dets[i].y1;
        p2.x = dets[i].x2;
        p2.y = dets[i].y2;
        int classId = dets[i].classNum;
        float conf = dets[i].score;

        char text1[256];
        sprintf(text1, "%d:%.2f", classId, conf);
        cv::rectangle(rsz_img, p1, p2, cv::Scalar(255, 0, 0), 2);
        cv::putText(rsz_img, text1, p1, cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
    }

    cv::imwrite("./result.jpg", rsz_img);
}



void nv12_run(const std::string& engineName, const std::string& OnnxFile, const std::string& SaveTrtFilePath, cv::Mat SrcImage)
{
    cv::Mat rsz_img;
    cv::resize(SrcImage, rsz_img, cv::Size(1920, 1056));

    cv::Mat NV12Mat;
    BGR2YUV_nv12(rsz_img, NV12Mat);
    
    // 使用工厂模式创建推理引擎
    auto YOLO = InferBuilder::CreateInference(engineName, OnnxFile, SaveTrtFilePath);
    if (!YOLO) {
        printf("Failed to create inference engine: %s\n", engineName.c_str());
        return;
    }
    
    // nv12输入
    ImgMat imgvis;
    imgvis.data = NV12Mat.data;
    imgvis.width = 1920;    
    imgvis.height = 1056;        
    imgvis.depth = 1;
    imgvis.frameID = 0;
    imgvis.inlayout = NV12;
    imgvis.mode = VIS;

    std::vector<objinfo> dets;
    int ret = 0;
    for(int i = 0; i < 5; i++)
    {
        ret = YOLO->Run(imgvis, dets);
    }

    printf("Detection completed, found %zu objects\n", dets.size());
    draw(rsz_img, dets);
}



void RGB_run(const std::string& engineName, const std::string& OnnxFile, const std::string& SaveTrtFilePath, cv::Mat SrcImage)
{
    cv::Mat rsz_img;
    cv::resize(SrcImage, rsz_img, cv::Size(640, 512));
    cv::cvtColor(rsz_img, rsz_img, cv::COLOR_BGR2RGB);

    // 使用工厂模式创建推理引擎
    // std::unique_ptr<BasicInfer> YOLO
    auto YOLO = InferBuilder::CreateInference(engineName, OnnxFile, SaveTrtFilePath);
    if (!YOLO) {
        printf("Failed to create inference engine: %s\n", engineName.c_str());
        return;
    }
    
    // RGB888输入
    ImgMat imgvis;
    imgvis.data = rsz_img.data;
    imgvis.width = 640;
    imgvis.height = 512;
    imgvis.depth = 3;
    imgvis.frameID = 0;
    imgvis.inlayout = RGB;
    imgvis.mode = IR;

    std::vector<objinfo> dets;
    
    // 使用统一的run接口
    int ret = 0;
    for(int i = 0; i < 10; i++)
    {
        ret = YOLO->Run(imgvis, dets);
    }
    
    printf("Detection completed, found %zu objects\n", dets.size());
    draw(rsz_img, dets);
    
}


int main()
{   
    std::string OnnxFile = "../models/1920_1056_1214_nwd.engine";
    std::string SaveTrtFilePath = "../models/1920_1056_1214_nwd.engine";
    cv::Mat SrcImage = cv::imread("../models/images/k2d.jpg");

    if (SrcImage.empty()) {
        printf("Failed to load image: ../images/xx.jpg\n");
        return -1;
    }

    // 方式1: 使用TensorRT引擎 - NV12格式
    nv12_run("tensorrt", OnnxFile, SaveTrtFilePath, SrcImage);
    
    // 方式2: 使用TensorRT引擎 - RGB格式
    // RGB_run("tensorrt", OnnxFile, SaveTrtFilePath, SrcImage);
    
    // 方式3: 使用OpenCV DNN引擎 - NV12格式
    // nv12_run("opencv", OnnxFile, "", SrcImage);

    // 方式4: 使用OpenCV DNN引擎 - RGB格式
    // RGB_run("opencv", OnnxFile, "", SrcImage);
    return 0;
}
