#include <cuda_runtime.h>
#include "trt_preprocess.h"

__device__ inline void yuvToBgrNormalized(
    uint8_t Y, uint8_t U, uint8_t V,
    float& b, float& g, float& r
) {
    // 限幅（video range）BT.601 + 等比例缩放
    float yf = (float(Y) - 16.0f) * 1.164f;
    float uf = float(U) - 128.0f;
    float vf = float(V) - 128.0f;
    float rf = yf + 1.596f * vf;
    float gf = yf - 0.391f * uf - 0.813f * vf;
    float bf = yf + 2.018f * uf;
    r = min(max(rf / 255.0f, 0.0f), 1.0f);
    g = min(max(gf / 255.0f, 0.0f), 1.0f);
    b = min(max(bf / 255.0f, 0.0f), 1.0f);
}

__global__ void nv12ToNchwKernel(
    const uint8_t* __restrict__ nv12, float* __restrict__ nchw,
    int width, int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int yIdx   = y * width + x;
    int uvRow  = width * height + (y / 2) * width;
    int uvIdx  = uvRow + (x & ~1);

    uint8_t Yv = nv12[yIdx];
    uint8_t Uv = nv12[uvIdx];
    uint8_t Vv = nv12[uvIdx + 1];

    float b, g, r;
    yuvToBgrNormalized(Yv, Uv, Vv, b, g, r);

    int idx = y * width + x;
    nchw[0 * width * height + idx] = r;  // B
    nchw[1 * width * height + idx] = g;  // G
    nchw[2 * width * height + idx] = b;  // R
}


__global__ void rgbToNchwKernel(
    const uint8_t* __restrict__ rgb, float* __restrict__ nchw,
    int width, int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx_rgb = (y * width + x) * 3;  // RGB888
    uint8_t R = rgb[idx_rgb + 0];
    uint8_t G = rgb[idx_rgb + 1];
    uint8_t B = rgb[idx_rgb + 2];

    float r = R / 255.0f;
    float g = G / 255.0f;
    float b = B / 255.0f;

    int idx = y * width + x;
    nchw[0 * width * height + idx] = r;  // R
    nchw[1 * width * height + idx] = g;  // G
    nchw[2 * width * height + idx] = b;  // B
}


void Cuda_preprocess(const ImgMat &SrcImage, void *d_nchw, cudaStream_t stream) {
    int width = SrcImage.width;
    int height = SrcImage.height;

    // Launch the kernel
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    if(SrcImage.inlayout == NV12) {
        size_t nv12Size = height * width * 3 / 2; // NV12 size: Y + UV
        // Allocate device memory for NV12 input
        uint8_t* d_nv12;
        cudaMalloc(&d_nv12, nv12Size);
        cudaMemcpyAsync(d_nv12, SrcImage.data, nv12Size, cudaMemcpyHostToDevice, stream);
        nv12ToNchwKernel<<<grid, block, 0, stream>>>(d_nv12, static_cast<float*>(d_nchw), width, height);
        cudaFree(d_nv12);
    }
    else if(SrcImage.inlayout == RGB) {
        size_t rgbSize = height * width * 3;
        uint8_t* d_rgb;

        cudaMalloc(&d_rgb, rgbSize);
        cudaMemcpyAsync(d_rgb, SrcImage.data, rgbSize, cudaMemcpyHostToDevice, stream);
        rgbToNchwKernel<<<grid, block, 0, stream>>>(d_rgb, static_cast<float*>(d_nchw), width, height);
        cudaFree(d_rgb);
    }
    
    // Optional: Synchronize stream if needed before inference
    // cudaStreamSynchronize(Stream_);
}