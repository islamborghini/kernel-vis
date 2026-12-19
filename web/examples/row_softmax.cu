#include <math_constants.h>

extern "C" __global__ void row_softmax(
    const float* input, float* output, int width) {
    __shared__ float tile[256];

    int lane = threadIdx.x;
    int row = blockIdx.x * width;
    float peak = -CUDART_INF_F;
    for (int x = lane; x < width; x += blockDim.x)
        peak = fmaxf(peak, input[row + x]);
    tile[lane] = peak;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride)
            tile[lane] = fmaxf(tile[lane], tile[lane + stride]);
        __syncthreads();
    }
    peak = tile[0];
    __syncthreads();

    float sum = 0.0f;
    for (int x = lane; x < width; x += blockDim.x)
        sum += expf(input[row + x] - peak);
    tile[lane] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride)
            tile[lane] += tile[lane + stride];
        __syncthreads();
    }
    sum = tile[0];

    for (int x = lane; x < width; x += blockDim.x)
        output[row + x] = expf(input[row + x] - peak) / sum;
}
