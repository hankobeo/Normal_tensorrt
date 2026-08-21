cmake_minimum_required(VERSION 3.5)
project(yolo_trt)

set(CMAKE_CXX_STANDARD 17)

# CUDA
find_package(CUDA REQUIRED)
# Opencv
set(OpenCV_DIR "/home/bingo/guide_work/1_AI/project/third_party/opencv/install/lib/cmake/opencv4")
find_package(OpenCV REQUIRED)

# TensorRT
set(TENSORRT_DIR /home/bingo/guide_work/1_AI/project/third_party/TensorRT-8.6.1.6.Linux.x86_64-gnu.cuda-12.0/TensorRT-8.6.1.6)
include_directories(${TENSORRT_DIR}/include)
link_directories(${TENSORRT_DIR}/lib)

include_directories(${CUDA_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR}/src/common ${CMAKE_SOURCE_DIR}/src/cuda)

# 插件库路径 - 必须在创建目标之前调用
link_directories(${CMAKE_SOURCE_DIR}/plugins)

# 使用CUDA编译器编译.cu文件
cuda_add_executable(yolo_demo main.cpp src/basic_infer.cpp src/trt_infer.cpp src/dnn_infer.cpp src/cuda/trt_preprocess.cu)


# 强制链接插件库，避免 REGISTER_TENSORRT_PLUGIN 被优化丢弃
target_link_libraries(yolo_demo 
    ${OpenCV_LIBS} 
    ${CUDA_LIBRARIES} 
    nvinfer 
    nvonnxparser 
    nvinfer_plugin
    -Wl,--no-as-needed trt_yolo_layer_decode_plugin -Wl,--as-needed
)
