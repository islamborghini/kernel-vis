#define TILE_DIM 32
#define BLOCK_ROWS 8

extern "C" __global__ void transpose(
    const float* input, float* output,
    int width, int height) {
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < width && y + j < height)
            output[x * height + y + j] =
                input[(y + j) * width + x];
    }
}
