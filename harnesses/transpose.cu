#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

extern "C" __global__ void transpose(const float* input, float* output, int width, int height);

namespace {
constexpr int tile = 32;
constexpr int block_rows = 8;
constexpr int warmups = 10;
constexpr int sample_count = 15;
constexpr int launches_per_sample = 20;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
        std::exit(2);
    }
}

__global__ void baseline_transpose(const float* input, float* output, int width, int height) {
    const int x = blockIdx.x * tile + threadIdx.x;
    const int row = blockIdx.y * tile + threadIdx.y;
    for (int offset = 0; offset < tile; offset += block_rows) {
        const int y = row + offset;
        if (x < width && y < height) {
            output[x * height + y] = input[y * width + x];
        }
    }
}

struct Case {
    Case(int width, int height, unsigned seed = 0)
        : width(width), height(height), input(width * height), output(input.size()),
          bytes(input.size() * sizeof(float)) {
        std::mt19937 values(seed);
        std::generate(input.begin(), input.end(), [&] {
            return static_cast<float>(values() & 0x00ffffffu) - 0x00800000;
        });
        check(cudaMalloc(reinterpret_cast<void**>(&device_input), bytes), "Allocate input");
        check(cudaMalloc(reinterpret_cast<void**>(&device_output), bytes), "Allocate output");
        check(cudaMemcpy(device_input, input.data(), bytes, cudaMemcpyHostToDevice), "Copy input");
    }

    ~Case() {
        check(cudaFree(device_output), "Free output");
        check(cudaFree(device_input), "Free input");
    }

    Case(const Case&) = delete;
    Case& operator=(const Case&) = delete;

    void launch(bool baseline) const {
        const dim3 threads(tile, block_rows);
        const dim3 blocks((width + tile - 1) / tile, (height + tile - 1) / tile);
        if (baseline) {
            baseline_transpose<<<blocks, threads>>>(device_input, device_output, width, height);
        } else {
            transpose<<<blocks, threads>>>(device_input, device_output, width, height);
        }
    }

    bool verify(bool baseline) {
        check(cudaMemcpy(device_input, input.data(), bytes, cudaMemcpyHostToDevice), "Reset input");
        check(cudaMemset(device_output, 0xff, bytes), "Reset output");
        launch(baseline);
        check(cudaGetLastError(), "Launch transpose");
        check(cudaMemcpy(output.data(), device_output, bytes, cudaMemcpyDeviceToHost), "Copy output");
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                if (output[x * height + y] != input[y * width + x]) {
                    std::cerr << (baseline ? "Baseline" : "Candidate") << " mismatch at ("
                              << x << ", " << y << ") for " << width << " x " << height << '\n';
                    return false;
                }
            }
        }
        return true;
    }

    int width;
    int height;
    std::vector<float> input;
    std::vector<float> output;
    std::size_t bytes;
    float* device_input = nullptr;
    float* device_output = nullptr;
};

float measure(const Case& data, bool baseline, cudaEvent_t start, cudaEvent_t stop) {
    check(cudaEventRecord(start), "Start timer");
    for (int i = 0; i < launches_per_sample; ++i) {
        data.launch(baseline);
    }
    check(cudaGetLastError(), "Launch timed transpose");
    check(cudaEventRecord(stop), "Stop timer");
    check(cudaEventSynchronize(stop), "Synchronize timer");
    float milliseconds = 0.0f;
    check(cudaEventElapsedTime(&milliseconds, start, stop), "Read timer");
    const float microseconds = milliseconds * 1000.0f / launches_per_sample;
    if (!std::isfinite(microseconds) || microseconds <= 0.0f) {
        std::cerr << "The CUDA event measurement must be finite and positive.\n";
        std::exit(2);
    }
    return microseconds;
}

void write_samples(const std::vector<float>& samples) {
    std::cout << '[';
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (i != 0) {
            std::cout << ',';
        }
        std::cout << samples[i];
    }
    std::cout << ']';
}
}  // namespace

int main() {
    int device_id = 0;
    cudaDeviceProp device{};
    check(cudaGetDevice(&device_id), "Select CUDA device");
    check(cudaGetDeviceProperties(&device, device_id), "Read CUDA device properties");

    bool correct = true;
    constexpr std::array<std::array<int, 3>, 4> edges{{{1, 1, 0}, {31, 33, 0}, {31, 33, 1}, {257, 129, 0}}};
    for (const auto& [width, height, seed] : edges) {
        Case edge(width, height, seed);
        correct = edge.verify(false) && correct;
        if (!edge.verify(true)) {
            return 2;
        }
    }

    Case timed(4096, 2048);
    correct = timed.verify(false) && correct;
    if (!timed.verify(true)) {
        return 2;
    }

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "Create start event");
    check(cudaEventCreate(&stop), "Create stop event");
    for (int i = 0; i < warmups; ++i) {
        if (correct) {
            timed.launch(false);
        }
        timed.launch(true);
    }
    check(cudaGetLastError(), "Launch warmup transpose");
    check(cudaDeviceSynchronize(), "Synchronize warmups");

    std::vector<float> samples, baseline;
    for (int i = 0; i < sample_count; ++i) {
        if (correct && i % 2 == 0) {
            samples.push_back(measure(timed, false, start, stop));
        }
        baseline.push_back(measure(timed, true, start, stop));
        if (correct && i % 2 != 0) {
            samples.push_back(measure(timed, false, start, stop));
        }
    }
    check(cudaEventDestroy(start), "Destroy start event");
    check(cudaEventDestroy(stop), "Destroy stop event");

    std::cout << std::boolalpha << std::setprecision(9)
              << R"({"gpu":)" << std::quoted(device.name)
              << R"(,"shape":"4096 × 2048","dtype":"FP32","correct":)" << correct
              << R"(,"samplesUs":)";
    write_samples(samples);
    std::cout << R"(,"baselineName":"Naive transpose","baselineUs":)";
    write_samples(baseline);
    std::cout << "}\n";
}
