#include "trt_infer.h"
#include "common/common.hpp"
#include "trt_preprocess.h"
#include <algorithm>

TrtInfer::TrtInfer(const std::string &onnx_file_path, const std::string &save_trt_file_path)
{
    this->onnx_file_path_ = onnx_file_path;
    this->save_trt_file_path_ = save_trt_file_path;

    this->batch_size_ = 1;
    this->input_channel_ = 3;
    this->max_input_height_ = 1920;
    this->max_input_width_ = 1920;

    ModelInit();
}

TrtInfer::~TrtInfer()
{
    // release the stream and the Buffers
    cudaStreamDestroy(stream_);

    for (int i = 0; i < buffers_data_size_.size(); i ++)
    {
        cudaFree(buffers_[i]);
        if (i >= 1)
        {
            free(output_data_[i-1]);
            // delete output_data_[i-1];
        }
    }

    // destroy the engine
    if (nullptr != ptr_context_)
    {
        ptr_context_->destroy();
    }

    if (nullptr != ptr_engine_)
    {
        ptr_engine_->destroy();
    }

}

void TrtInfer::ModelInit()
{
    std::fstream existEngine;
    existEngine.open(save_trt_file_path_, std::ios::in);
    if (existEngine)
    {
        ReadTrtFile(save_trt_file_path_, ptr_engine_);
        assert(ptr_engine_ != nullptr);
    }
    else
    {
        OnnxToTRTModel(onnx_file_path_, save_trt_file_path_, ptr_engine_, batch_size_);
        assert(ptr_engine_ != nullptr);
    }
    assert(ptr_engine_ != nullptr);
    ptr_context_ = ptr_engine_->createExecutionContext();
    
    nvinfer1::Dims max_input_dims;
    
    // 检测引擎是否支持动态输入（通过检查优化 profile 数量）
    if (ptr_engine_->getNbOptimizationProfiles() > 0) {
        is_dynamic_engine_ = true;
        ptr_context_->setOptimizationProfile(0);
        // 设置最大分辨率，获取最大输出shape
        max_input_dims = nvinfer1::Dims4{batch_size_, input_channel_, max_input_height_, max_input_width_};
        ptr_context_->setBindingDimensions(0, max_input_dims);
    } else {
        is_dynamic_engine_ = false;
        // 对于静态输入的模型，直接使用模型定义的静态尺寸
        max_input_dims = ptr_engine_->getBindingDimensions(0);
        this->max_input_height_ = max_input_dims.d[2];
        this->max_input_width_ = max_input_dims.d[3];
    }
    cudaStreamCreate(&stream_);
    
   
    int nbBindings = ptr_engine_->getNbBindings();        // 总绑定数量
    for (int i = 0; i < nbBindings; ++i) {
        if (ptr_engine_->bindingIsInput(i)) {
            ++this->input_nums_;
        } else {
            ++this->output_nums_;
        }
    }


    printf("nbBindings = %d\n", nbBindings);
    printf("input_nums_ = %d, output_nums_ = %d\n", this->input_nums_, this->output_nums_);
    
    // 打印每个绑定的信息
    for (int i = 0; i < nbBindings; ++i) {
        printf("Binding[%d]: %s, 类型=%s\n", 
               i, 
               ptr_engine_->bindingIsInput(i) ? "INPUT" : "OUTPUT",
               ptr_engine_->getBindingName(i));
    }
    
    buffers_data_size_.resize(nbBindings);
    output_data_.resize(this->output_nums_);

    this->max_input_bytes_ = GetTotalBytes(max_input_dims, ptr_engine_->getBindingDataType(0));  // 输入最大字节数
    

    for (int i = 0; i < nbBindings; ++ i)
    {
        if (i < this->input_nums_) {
            // 输入缓冲区
            buffers_data_size_[i] = this->max_input_bytes_;
            cudaMalloc(&buffers_[i], this->max_input_bytes_);
            printf("[Debug] 输入缓冲区[%d]: 大小=%ld bytes, 地址=%p\n", i, this->max_input_bytes_, buffers_[i]);
        } else {
            // 输出缓冲区 - 每个输出可能有不同的大小
            nvinfer1::Dims max_output_dims = ptr_context_->getBindingDimensions(i);
            int64_t max_output_size = GetTotalBytes(max_output_dims, ptr_engine_->getBindingDataType(i));
            buffers_data_size_[i] = max_output_size;
            cudaMalloc(&buffers_[i], max_output_size);
            output_data_[i - 1] = malloc(max_output_size);
            printf("[Debug] 输出缓冲区[%d]: 大小=%ld bytes, 地址=%p\n", i, max_output_size, buffers_[i]);
        }
    }
    // 预分配最大分辨率的预处理buffer
    preprocess_result_.resize(batch_size_ * input_channel_ * max_input_height_ * max_input_width_);
}



int TrtInfer::Preprocess(ImgMat &SrcImage)
{   
    struct  timeval t1, t2;
    double timeuse;
    gettimeofday(&t1, NULL);

    // 如果是动态引擎，设置输入尺寸
    if (is_dynamic_engine_) {
        nvinfer1::Dims4 inputDims{1, 3, SrcImage.height, SrcImage.width};
        ptr_context_->setBindingDimensions(0, inputDims);
    }

    Cuda_preprocess(SrcImage, buffers_[0], stream_);

    gettimeofday(&t2, NULL);
    timeuse = 1000000*(t2.tv_sec - t1.tv_sec) + (t2.tv_usec - t1.tv_usec);
    printf("preprocess time:  %.4f\n", timeuse/1000);

    return 0;
}


int TrtInfer::Inference()
{
    cudaEvent_t start, infer_end, copy_end;
    cudaEventCreate(&start);
    cudaEventCreate(&infer_end);
    cudaEventCreate(&copy_end);

    // 记录开始
    cudaEventRecord(start, stream_);

    // 推理
    ptr_context_->enqueueV2(buffers_, stream_, nullptr);

    // 记录推理完成事件
    cudaEventRecord(infer_end, stream_);

    // 输出拷贝
    for (int i = 1; i < buffers_data_size_.size(); i++)
    {
        auto outDims = ptr_context_->getBindingDimensions(i);
        size_t outputBytes = GetTotalBytes(outDims, ptr_engine_->getBindingDataType(i));
        cudaMemcpyAsync(output_data_[i-1], buffers_[i], outputBytes, cudaMemcpyDeviceToHost, stream_);
    }

    // 记录拷贝完成事件
    cudaEventRecord(copy_end, stream_);

    // 等待 GPU 完成
    cudaEventSynchronize(copy_end);

    // 计算时间
    float infer_ms = 0.0f, copy_ms = 0.0f;
    cudaEventElapsedTime(&infer_ms, start, infer_end);
    cudaEventElapsedTime(&copy_ms, infer_end, copy_end);

    printf("GPU 推理时间: %.4f ms\n", infer_ms);
    printf("D2H 拷贝时间: %.4f ms\n", copy_ms);

    // 销毁事件
    cudaEventDestroy(start);
    cudaEventDestroy(infer_end);
    cudaEventDestroy(copy_end);

    return 0;
}



int TrtInfer::Postprocess(std::vector<objinfo> &results)
{   
    struct  timeval t1, t2, t3;
    double timeuse;

    gettimeofday(&t1, NULL);
    
    // 数据拷贝已经在推理阶段完成，这里只需要等待最后的拷贝完成
    cudaStreamSynchronize(stream_);
 
    // results = Postprocess_1head();    
    results = Postprocess_decodePlugin();  
    // results = Postprocess_efficientNmsPlugin();  

    // 打印后处理后检测到的框数
    printf("[Debug] DetectiontRects_ size: %zu\n", results.size());

    gettimeofday(&t2,NULL);
    timeuse = 1000000*(t2.tv_sec - t1.tv_sec) + (t2.tv_usec - t1.tv_usec);
    printf("postprocess: %.4f\n", timeuse/1000);

    return 0;
}

std::vector<objinfo> TrtInfer::Postprocess_decodePlugin()
{
    std::vector<objinfo> boxes;
    std::vector<objinfo> DetectiontRects_;
    // 获取插件输出指针
    int* num_detections = static_cast<int*>(output_data_[0]);         // shape [1,1]
    float* boxes_data = static_cast<float*>(output_data_[1]);         // shape [1,N,4]
    float* scores_data = static_cast<float*>(output_data_[2]);        // shape [1,N]
    float* classes_data = static_cast<float*>(output_data_[3]);       // shape [1,N]

    int num = num_detections[0];  // 实际检测框个数

    for (int i = 0; i < num; ++i) {
        float score = scores_data[i];
        if (score < 0.25f) continue;

        float x1 = boxes_data[i * 4 + 0];
        float y1 = boxes_data[i * 4 + 1];
        float x2 = boxes_data[i * 4 + 2];
        float y2 = boxes_data[i * 4 + 3];
        int class_id = static_cast<int>(classes_data[i]);

        objinfo b;
        b.x1 = x1;
        b.y1 = y1;
        b.x2 = x2;
        b.y2 = y2;
        b.classNum = class_id;
        b.score = score;
        b.area = (x2 - x1) * (y2 - y1);

        boxes.push_back(b);
    }

    DetectiontRects_.clear();
    Nms(boxes, DetectiontRects_);

    return DetectiontRects_;
}

std::vector<objinfo> TrtInfer::Postprocess_1head()
{
    struct  timeval tstart,tend,tbuffer;
    double timeuse;
  
    std::vector <objinfo> boxes;
    std::vector<objinfo> DetectiontRects_;
    // float *output = OutputData_[0];
    float* output = static_cast<float*>(output_data_[0]);
    int g_all = this->class_num_ + 5;
    for (uint32_t i = 0; i < this->output_box_num_; i++) {
        float maxValue = 0;
        float maxIndex = 0;
        float cf = output[4 + i * g_all];
        if(cf >= 0.25)
        {
            float x = output[0 + i * g_all];
            float y = output[1 + i * g_all];
            float w = output[2 + i * g_all];
            float h = output[3 + i * g_all];

            for (uint32_t j = 5; j < g_all; ++j) {
                float value = output[i * g_all + j];
                if (value > maxValue) {
                    maxIndex = j - 5;
                    maxValue = value;
                }
            }

            objinfo b;
            b.x1 = x - w / 2;
            b.y1 = y - h / 2;
            b.x2 = x + w / 2;
            b.y2 = y + h / 2;
            b.score = cf;
            b.classNum = maxIndex;
            b.area = w * h;
            boxes.push_back(b);
            
        }
    }
    
    Nms(boxes, DetectiontRects_);


    return DetectiontRects_;
}


std::vector<objinfo> TrtInfer::Postprocess_efficientNmsPlugin()
{
    std::vector<objinfo> DetectiontRects_;
    // 1. 获取指针
    int32_t* num_detections = static_cast<int32_t*>(output_data_[0]);
    float* boxes_data = static_cast<float*>(output_data_[1]);
    float* scores_data = static_cast<float*>(output_data_[2]);
    int32_t* classes_data = static_cast<int32_t*>(output_data_[3]);
    
    int num = num_detections[0];  // 实际检测框个数
    
    for (int32_t i = 0; i < num; ++i) {
        float score = scores_data[i];
        int32_t class_id = classes_data[i];
        
        // 阈值过滤
        if (score < 0.25f)  continue;
        
        
     
        float xmin = boxes_data[i * 4 + 0];
        float ymin = boxes_data[i * 4 + 1]; 
        float xmax = boxes_data[i * 4 + 2];
        float ymax = boxes_data[i * 4 + 3];

        objinfo b;
        b.x1 = xmin;
        b.y1 = ymin;
        b.x2 = xmax;
        b.y2 = ymax;
        b.classNum = static_cast<int>(class_id);
        b.score = score;
        b.area = (xmax - xmin) * (ymax - ymin);

        DetectiontRects_.push_back(b);
    }
    
    return DetectiontRects_;
}


// 移除重复的NMS、IOU、SortScore实现，使用基类中的版本

