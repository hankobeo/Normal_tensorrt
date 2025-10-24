#ifndef PREPROCESS_H
#define PREPROCESS_H

#include <cuda_runtime.h>
#include "detection_type_api.h"

using namespace AIGO;

// 声明CUDA预处理函数
void Cuda_preprocess(const ImgMat &SrcImage, void *d_nchw, cudaStream_t stream);

#endif // PREPROCESS_H 