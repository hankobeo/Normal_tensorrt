# TensorRT 推理工程架构分析与优化方案

## 一、工程现状分析

### 1.1 项目概述

这是一个基于 **TensorRT** 和 **OpenCV DNN** 的目标检测推理部署工程，支持 YOLO 系列模型的推理加速。

**支持的平台/后端：**
- TensorRT（GPU 加速，支持动态分辨率）
- OpenCV DNN（CPU/CUDA 后端）

**支持的输入格式：**
- NV12（视频处理常用格式）
- RGB888

---

### 1.2 当前架构设计

#### 1.2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────┐
│                      main.cpp                               │
│   (入口 + 图像格式转换 + 推理流程编排)                        │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                  InferBuilder (简单工厂)                     │
│   CreateInference("tensorrt"/"opencv")                       │
│   使用 if-else 判断创建对应推理引擎                            │
└─────────────────────────────────────────────────────────────┘
                              │
           ┌──────────────────┴──────────────────┐
           │                                     │
           ▼                                     ▼
┌─────────────────────┐               ┌─────────────────────┐
│     TrtInfer        │               │     DnnInfer        │
│   (TensorRT 后端)    │               │   (OpenCV DNN 后端)  │
│   - 动态分辨率支持    │               │   - CPU/CUDA 后端    │
│   - CUDA 预处理       │               │   - OpenCV 预处理    │
│   - 多种后处理插件    │               │   - 统一后处理       │
└─────────────────────┘               └─────────────────────┘
           │                                     │
           └──────────────────┬──────────────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │    BasicInfer       │
                   │   (抽象基类)         │
                   │   - Run() 模板方法   │
                   │   - NMS/IOU 公共实现  │
                   └─────────────────────┘
```

#### 1.2.2 文件结构

```
normal_tensorrt/
├── CMakeLists.txt              # 构建配置（单目标编译）
├── main.cpp                    # 程序入口
├── src/
│   ├── infer_builder.h         # 简单工厂类
│   ├── basic_infer.h/cpp       # 抽象基类 + 公共方法
│   ├── trt_infer.h/cpp         # TensorRT 推理实现
│   ├── dnn_infer.h/cpp         # OpenCV DNN 推理实现
│   ├── common/
│   │   ├── common.hpp          # TensorRT 工具（ONNX 转 Engine）
│   │   ├── logging.h           # TensorRT 日志
│   │   └── detection_type_api.h # 数据结构定义
│   └── cuda/
│       └── trt_preprocess.cu   # CUDA 预处理核函数
```

#### 1.2.3 当前设计模式使用

| 模式 | 位置 | 实现方式 |
|------|------|----------|
| **模板方法模式** | `BasicInfer::Run()` | 定义固定流程：Preprocess → Inference → Postprocess |
| **策略模式** | `TrtInfer`/`DnnInfer` | 不同推理引擎实现相同接口 |
| **简单工厂模式** | `InferBuilder` | if-else 创建不同引擎实例 |

---

### 1.3 核心代码分析

#### 1.3.1 抽象基类 (basic_infer.h)

```cpp
class BasicInfer
{
public:
    virtual ~BasicInfer() = default;

    // 三个纯虚函数 - 子类必须实现
    virtual int Preprocess(ImgMat &input_img) = 0;
    virtual int Inference() = 0;
    virtual int Postprocess(std::vector<objinfo> &results) = 0;

    // 统一接口 - 模板方法
    int Run(ImgMat &input_img, std::vector<objinfo> &results);

protected:
    void Nms(std::vector<objinfo> &boxes, ...);   // 公共 NMS
    float Iou(const objinfo &b1, const objinfo &b2);  // 公共 IOU
    static bool SortScore(const objinfo &box1, const objinfo &box2);
};
```

**优点：**
- 定义了清晰的接口规范
- 公共算法（NMS/IOU）复用，避免重复实现

#### 1.3.2 工厂类 (infer_builder.h)

```cpp
class InferBuilder {
public:
    static std::unique_ptr<BasicInfer> CreateInference(
        const std::string& engine_name,
        const std::string& model_path,
        const std::string& engine_path = "")
    {
        std::string name = engine_name;
        std::transform(name.begin(), name.end(), name.begin(), ::tolower);

        if (name == "tensorrt" || name == "trt") {
            return std::make_unique<TrtInfer>(model_path, engine_path);
        }
        else if (name == "opencv" || name == "dnn") {
            return std::make_unique<DnnInfer>(model_path);
        }
    }
};
```

**问题：**
- 新增平台需要修改工厂代码（违反开闭原则）
- 所有平台头文件必须包含在工厂头文件中
- 无法实现运行时动态扩展

#### 1.3.3 平台对比

| 特性 | TensorRT (`TrtInfer`) | OpenCV DNN (`DnnInfer`) |
|------|----------------------|------------------------|
| 模型加载 | ONNX → Engine 序列化 | 直接读取 ONNX |
| 预处理 | CUDA Kernel（NV12/RGB → NCHW） | cv::dnn::blobFromImage |
| 推理后端 | ICudaEngine + IExecutionContext | cv::dnn::Net |
| 后处理 | 3 种方式可选 | 统一解析 |
| 动态分辨率 | 支持（OptimizationProfile） | 不支持 |
| 硬件后端 | GPU | CPU / CUDA（可选） |

---

## 二、存在的问题

### 2.1 架构层面

| 问题 | 描述 | 影响 |
|------|------|------|
| **工厂扩展性差** | 新增平台需修改 `infer_builder.h` | 违反开闭原则，增加维护成本 |
| **编译耦合** | 所有平台代码编译到同一目标 | 即使只用 OpenCV 也要链接 TensorRT 库 |
| **头文件依赖** | 工厂头文件包含所有实现头文件 | 修改任一实现文件会导致整个项目重编 |
| **缺少配置化** | 平台选择硬编码在代码中 | 无法通过配置文件切换后端 |

### 2.2 代码层面

| 问题 | 描述 |
|------|------|
| 后处理逻辑固化 | `TrtInfer` 中有 3 个后处理函数，通过注释切换，不够灵活 |
| 初始化状态管理 | 没有统一的初始化状态检查接口 |
| 错误处理缺失 | 函数返回值多为 `int`，缺少错误码定义和异常处理 |
| 日志系统不统一 | 使用 `printf`，没有统一日志级别和输出控制 |

### 2.3 构建层面

当前 `CMakeLists.txt` 问题分析：

```cmake
# 问题 1: 所有源文件编译到单一目标
cuda_add_executable(yolo_demo
    main.cpp
    src/basic_infer.cpp
    src/trt_infer.cpp
    src/dnn_infer.cpp
    src/cuda/trt_preprocess.cu
)

# 问题 2: 硬编码 TensorRT 路径
set(TENSORRT_DIR /home/bingo/.../TensorRT-8.6.1.6)

# 问题 3: 即使只用 OpenCV 也要链接 TensorRT
target_link_libraries(yolo_demo
    ${OpenCV_LIBS}
    nvinfer
    nvonnxparser
    nvinfer_plugin
)
```

---

## 三、优化方案

### 3.1 优化目标

1. **解耦** - 各平台独立编译，按需链接
2. **扩展** - 新增平台无需修改现有代码
3. **配置** - 支持配置文件/环境变量选择后端
4. **规范** - 统一接口、日志、错误处理

---

### 3.2 方案一：自动注册工厂模式（推荐）

#### 3.2.1 核心思路

使用 **静态注册机制**，各平台在编译时自动注册到工厂，无需修改工厂代码。

```cpp
// infer_interface.h - 新的抽象接口
class IInference {
public:
    virtual ~IInference() = default;
    virtual std::string GetName() const = 0;
    virtual int Preprocess(ImgMat& input_img) = 0;
    virtual int Inference() = 0;
    virtual int Postprocess(std::vector<objinfo>& results) = 0;
    int Run(ImgMat& input_img, std::vector<objinfo>& results);
    virtual bool IsInitialized() const = 0;
};

class InferFactory {
public:
    using CreatorFunc = std::function<std::unique_ptr<IInference>(
        const std::string&, const std::string&)>;

    static InferFactory& Instance();
    void Register(const std::string& name, CreatorFunc creator);
    std::unique_ptr<IInference> Create(const std::string& name, ...);
};

// 自动注册辅助类
template<typename T>
class InferRegistrar {
public:
    InferRegistrar(const std::string& name) {
        InferFactory::Instance().Register(name, /* 创建器 */);
    }
};

#define REGISTER_INFER_ENGINE(EngineClass, name) \
    static InferRegistrar<EngineClass> g_##EngineClass##_registrar(name)
```

#### 3.2.2 各平台实现

```cpp
// trt_infer.cpp
#include "infer_interface.h"

class TrtInfer : public IInference {
    // ... 实现
};

// 自动注册
REGISTER_INFER_ENGINE(TrtInfer, "tensorrt");
REGISTER_INFER_ENGINE(TrtInfer, "trt");
```

```cpp
// dnn_infer.cpp
#include "infer_interface.h"

class DnnInfer : public IInference {
    // ... 实现
};

// 自动注册
REGISTER_INFER_ENGINE(DnnInfer, "opencv");
REGISTER_INFER_ENGINE(DnnInfer, "dnn");
```

#### 3.2.3 使用方式

```cpp
// main.cpp
#include "infer_interface.h"

int main() {
    // 获取所有已注册的引擎
    auto names = InferFactory::Instance().GetRegisteredNames();
    // names = ["tensorrt", "trt", "opencv", "dnn"]

    // 创建推理引擎
    auto engine = InferFactory::Instance().Create("tensorrt",
                                                   onnx_path,
                                                   engine_path);
    if (!engine) {
        // 处理错误
    }

    engine->Run(input_img, results);
}
```

---

### 3.3 方案二：库分离 + 插件化

#### 3.3.1 CMakeLists 重构

```cmake
cmake_minimum_required(VERSION 3.5)
project(yolo_trt)

set(CMAKE_CXX_STANDARD 17)

# =================== 公共接口层 ===================
# 头文件库，定义抽象接口
add_library(infer_interface INTERFACE)
target_include_directories(infer_interface INTERFACE
    ${CMAKE_SOURCE_DIR}/src/interface
)
target_link_libraries(infer_interface INTERFACE
    ${OpenCV_LIBS}
)

# =================== TensorRT 实现 ===================
if(USE_TENSORRT)
    add_library(infer_trt STATIC
        src/trt_infer.cpp
        src/cuda/trt_preprocess.cu
    )
    target_include_directories(infer_trt PUBLIC
        ${TENSORRT_DIR}/include
        ${CUDA_INCLUDE_DIRS}
    )
    target_link_libraries(infer_trt PUBLIC
        infer_interface
        nvinfer
        nvonnxparser
        nvinfer_plugin
        ${CUDA_LIBRARIES}
    )
    target_compile_definitions(infer_trt PUBLIC USE_TENSORRT)
endif()

# =================== OpenCV DNN 实现 ===================
add_library(infer_dnn STATIC
    src/dnn_infer.cpp
)
target_link_libraries(infer_dnn PUBLIC
    infer_interface
    ${OpenCV_LIBS}
)

# =================== 自动注册工厂 ===================
add_library(infer_factory INTERFACE)
target_include_directories(infer_factory INTERFACE
    ${CMAKE_SOURCE_DIR}/src/factory
)

# =================== 主程序 ===================
add_executable(yolo_demo main.cpp)
target_link_libraries(yolo_demo
    infer_factory
    infer_dnn
    $<$<BOOL:${USE_TENSORRT}>:infer_trt>
)
```

#### 3.3.2 目录结构优化

```
normal_tensorrt/
├── CMakeLists.txt
├── main.cpp
├── src/
│   ├── interface/                 # 新增：统一接口层
│   │   ├── infer_interface.h      # IInference 抽象类
│   │   └── infer_factory.h        # 自动注册工厂
│   ├── trt/                       # 新增：TensorRT 独立模块
│   │   ├── trt_infer.h/cpp
│   │   └── cuda/
│   │       └── trt_preprocess.cu
│   ├── dnn/                       # 新增：OpenCV DNN 独立模块
│   │   └── dnn_infer.h/cpp
│   └── common/
│       ├── common.hpp
│       ├── logging.h
│       └── detection_type_api.h
```

---

### 3.4 方案对比

| 特性 | 当前架构 | 优化后架构 |
|------|----------|------------|
| 新增平台 | 修改工厂代码 | 新增文件 + 一行注册宏 |
| 编译依赖 | 全部耦合 | 按平台解耦 |
| 链接依赖 | 必须链接所有库 | 按需链接 |
| 头文件依赖 | 工厂包含所有实现 | 只依赖接口头文件 |
| 配置化 | 硬编码 | 支持 CMake 选项/配置文件 |
| 运行时扩展 | 不支持 | 可支持动态库插件 |

---

## 四、实施步骤

### 第一阶段：接口层重构

1. 创建 `infer_interface.h`，定义新的抽象接口
2. 保留 `BasicInfer` 中的公共方法（NMS/IOU）
3. 添加 `IsInitialized()` 状态检查接口

### 第二阶段：工厂模式升级

1. 实现 `InferFactory` 单例 + 注册机制
2. 实现 `InferRegistrar` 模板类
3. 在各平台实现文件中添加注册宏

### 第三阶段：CMake 重构

1. 拆分 `infer_trt` 和 `infer_dnn` 库
2. 添加 `USE_TENSORRT` 编译选项
3. 按需链接平台库

### 第四阶段：代码优化（可选）

1. 统一日志系统（替换 printf）
2. 添加错误码枚举和异常处理
3. 后处理策略化（支持配置选择）

---

## 五、预期效果

### 5.1 新增平台示例

假设要添加 **ONNX Runtime** 后端：

```cpp
// src/onnx/onnx_infer.h/cpp
#include "infer_interface.h"

class OnnxInfer : public IInference {
    // ... 实现
};

// 注册
REGISTER_INFER_ENGINE(OnnxInfer, "onnxruntime");
```

```cmake
# CMakeLists.txt
add_library(infer_onnx STATIC src/onnx/onnx_infer.cpp)
target_link_libraries(infer_onnx PUBLIC infer_interface onnxruntime)
```

**无需修改任何现有代码！**

---

### 5.2 编译灵活性

```bash
# 只编译 OpenCV DNN 版本（无 TensorRT 依赖）
cmake -DUSE_TENSORRT=OFF ..

# 编译 TensorRT + OpenCV 版本
cmake -DUSE_TENSORRT=ON ..
```

---

## 六、总结

### 当前架构优点

- 已经有抽象基类和工厂模式的雏形
- 公共方法（NMS/IOU）复用良好
- 模板方法模式使用正确

### 需要改进的核心问题

1. **工厂扩展性** - 从 if-else 升级为自动注册
2. **编译解耦** - 从单目标拆分为多库
3. **配置化** - 支持 CMake 选项和配置文件

### 推荐实施顺序

1. 先实现自动注册工厂（代码改动最小）
2. 再重构 CMake（编译解耦）
3. 最后优化代码细节（日志、错误处理）

---

**文档版本:** 1.0
**创建日期:** 2026-03-19
