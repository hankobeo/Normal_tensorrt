#include "dnn_infer.h"
#include <algorithm>
#include <cstdio>

DnnInfer::DnnInfer(const std::string &model_path)
{
    this->model_path_ = model_path;
    ModelInit();
}

DnnInfer::~DnnInfer()
{
    // OpenCV DNN会自动管理内存，无需手动释放
}

void DnnInfer::ModelInit()
{
  
        // 读取ONNX模型
    net_ = cv::dnn::readNetFromONNX(model_path_);
    bool isCuda = false;
	//cuda
	if (isCuda) {
		std::cout << "Attempty to use CUDA" << std::endl;
		net_.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
		net_.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
	}
	//cpu
	else {
		std::cout << "Running on CPU\n";
		net_.setPreferableBackend(cv::dnn::DNN_BACKEND_DEFAULT);
		net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
	}


}

int DnnInfer::Preprocess(ImgMat &input_img)
{
    struct timeval t1, t2;
    double timeuse;
    gettimeofday(&t1, NULL);

    // 创建OpenCV Mat
    cv::Mat input_mat;

    if (input_img.inlayout == NV12) {
        cv::Mat yuvImg(input_img.height * 3 / 2, input_img.width, CV_8UC1, input_img.data);
        cv::cvtColor(yuvImg, input_mat, cv::COLOR_YUV2RGB_I420);
    } else {
        // RGB888
        input_mat = cv::Mat(input_img.height, input_img.width, CV_8UC3, input_img.data);
    }

    // 直接使用OpenCV DNN的blobFromImage进行预处理
    blob_ = cv::dnn::blobFromImage(input_mat, 
                                    1.0/255.0,  // scale factor
                                    cv::Size(),  // size
                                    cv::Scalar(0, 0, 0),  // mean
                                    false,  // swapRB: BGR->RGB
                                    false,  // crop
                                    CV_32F);  // depth
    
    gettimeofday(&t2, NULL);
    timeuse = 1000000*(t2.tv_sec - t1.tv_sec) + (t2.tv_usec - t1.tv_usec);
    printf("OpenCV DNN preprocess time: %.4f ms\n", timeuse/1000);
        
    return 0;
  
}

int DnnInfer::Inference()
{
    struct timeval t1, t2;
    double timeuse;
    gettimeofday(&t1, NULL);

    // 设置输入
    net_.setInput(blob_);
    
    // 前向推理
    auto OutLayersNames = net_.getUnconnectedOutLayersNames();
    net_.forward(outputs_, OutLayersNames);
    
    gettimeofday(&t2, NULL);
    timeuse = 1000000*(t2.tv_sec - t1.tv_sec) + (t2.tv_usec - t1.tv_usec);
    printf("OpenCV DNN inference time: %.4f ms\n", timeuse/1000);
    
    return 0;
  
}

int DnnInfer::Postprocess(std::vector<objinfo> &results)
{
    struct timeval t1, t2;
    double timeuse;
    gettimeofday(&t1, NULL);
    
    results.clear();
      
    // 获取输出数据
    cv::Mat output = outputs_[0];  // 假设只有一个输出
    
    // 解析YOLOv5输出格式
    int rows = output.size[2];
    int class_num = rows - 5;  // 总列数减去4(bbox) + 1(conf)
    int output_box_num = output.size[1];  // 行数就是anchor数量
    
    printf("class_num = %d\n", class_num);
    
    float *data = (float *)outputs_[0].data;
    
    std::vector<objinfo> boxes;
    
    for (int i = 0; i < output_box_num; ++i) {
        
        // 获取置信度
        float confidence = data[i*rows+4];
        
        if (confidence < 0.25f) continue;  // 置信度阈值过滤
        
        // 获取边界框坐标 (center_x, center_y, width, height)
        float center_x = data[i*rows+0];
        float center_y = data[i*rows+1];
        float width = data[i*rows+2];
        float height = data[i*rows+3];
        
        // 找到最大类别概率
        float max_class_prob = 0.0f;
        int max_class_id = 0;
        
        for (int j = 5; j < rows; ++j) {
            if (data[i*rows+j] > max_class_prob) {
                max_class_prob = data[i*rows+j];
                max_class_id = j - 5;
            }
        }
        
        // 计算最终置信度
        float final_confidence = confidence * max_class_prob;
        
        if (final_confidence < 0.25f) continue;  // 最终置信度阈值过滤
        
        // 转换为左上角和右下角坐标
        objinfo box;
        box.x1 = center_x - width / 2.0f;
        box.y1 = center_y - height / 2.0f;
        box.x2 = center_x + width / 2.0f;
        box.y2 = center_y + height / 2.0f;
        box.score = final_confidence;
        box.classNum = max_class_id;
        box.area = width * height;
        
        boxes.push_back(box);
    }
    
    // 应用NMS
    Nms(boxes, results);
    
    gettimeofday(&t2, NULL);
    timeuse = 1000000*(t2.tv_sec - t1.tv_sec) + (t2.tv_usec - t1.tv_usec);
    printf("OpenCV DNN postprocess time: %.4f ms\n", timeuse/1000);
    
    return 0;

}


