extern "C" __global__ void block_reduce(
    const float* input, float* partial, int n) {
    __shared__ float tile[256];

    int lane = threadIdx.x;
    int i = blockIdx.x * blockDim.x + lane;
    tile[lane] = i < n ? input[i] : 0.0f;
    __syncthreads();

    // Each pass halves the active threads.
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride)
            tile[lane] += tile[lane + stride];
        __syncthreads();
    }

    if (lane == 0)
        partial[blockIdx.x] = tile[0];
}
