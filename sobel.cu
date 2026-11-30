
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>
#include <cmath>

__device__ unsigned char getGray(
    unsigned char* input,
    int x,
    int y,
    int width,
    int height) {

    x = max(0, min(x, width - 1));
    y = max(0, min(y, height - 1));

    int idx = (y * width + x) * 3;

    float b = input[idx];
    float g = input[idx + 1];
    float r = input[idx + 2];

    return static_cast<unsigned char>(
        0.114f * b + 0.587f * g + 0.299f * r
    );
}

__global__ void sobelKernel(
    unsigned char* input,
    unsigned char* output,
    int width,
    int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int gx =
        -getGray(input, x - 1, y - 1, width, height)
        +getGray(input, x + 1, y - 1, width, height)
        -2 * getGray(input, x - 1, y, width, height)
        +2 * getGray(input, x + 1, y, width, height)
        -getGray(input, x - 1, y + 1, width, height)
        +getGray(input, x + 1, y + 1, width, height);

    int gy =
        -getGray(input, x - 1, y - 1, width, height)
        -2 * getGray(input, x, y - 1, width, height)
        -getGray(input, x + 1, y - 1, width, height)
        +getGray(input, x - 1, y + 1, width, height)
        +2 * getGray(input, x, y + 1, width, height)
        +getGray(input, x + 1, y + 1, width, height);

    float magnitude = sqrtf(float(gx * gx + gy * gy));

    output[y * width + x] =
        static_cast<unsigned char>(fminf(magnitude, 255.0f));
}

int main() {

    cv::Mat image = cv::imread(
        "GPU-Accelerated-Image-Processing/data/input.jpg"
    );

    if (image.empty()) {
        std::cout << "Image loading failed!" << std::endl;
        return 1;
    }

    int width = image.cols;
    int height = image.rows;

    size_t inputSize = image.total() * image.elemSize();
    size_t outputSize = width * height;

    cv::Mat output(height, width, CV_8UC1);

    unsigned char *d_input, *d_output;

    cudaMalloc(&d_input, inputSize);
    cudaMalloc(&d_output, outputSize);

    cudaMemcpy(
        d_input, image.data, inputSize,
        cudaMemcpyHostToDevice
    );

    dim3 threads(16, 16);
    dim3 blocks(
        (width + 15) / 16,
        (height + 15) / 16
    );

    // Warm-up
    for (int i = 0; i < 5; i++) {
        sobelKernel<<<blocks, threads>>>(
            d_input, d_output, width, height
        );
    }

    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const int iterations = 50;

    cudaEventRecord(start);

    for (int i = 0; i < iterations; i++) {
        sobelKernel<<<blocks, threads>>>(
            d_input, d_output, width, height
        );
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float totalTime = 0.0f;
    cudaEventElapsedTime(&totalTime, start, stop);

    float averageTime = totalTime / iterations;

    cudaMemcpy(
        output.data, d_output, outputSize,
        cudaMemcpyDeviceToHost
    );

    cv::imwrite(
        "GPU-Accelerated-Image-Processing/output/edges/sobel.jpg",
        output
    );

    std::cout << "GPU Sobel completed successfully!" << std::endl;
    std::cout << "Image Size: " << width << " x " << height << std::endl;
    std::cout << "GPU Kernel Average Time: "
              << averageTime << " ms" << std::endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
