
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>

__global__ void grayscaleKernel(
    unsigned char* input,
    unsigned char* output,
    int width,
    int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = (y * width + x) * 3;

        unsigned char b = input[idx];
        unsigned char g = input[idx + 1];
        unsigned char r = input[idx + 2];

        unsigned char gray =
            0.299f * r + 0.587f * g + 0.114f * b;

        output[idx]     = gray;
        output[idx + 1] = gray;
        output[idx + 2] = gray;
    }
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

    size_t size = image.total() * image.elemSize();

    cv::Mat output(height, width, CV_8UC3);

    unsigned char *d_input, *d_output;

    cudaMalloc(&d_input, size);
    cudaMalloc(&d_output, size);

    cudaMemcpy(
        d_input, image.data, size,
        cudaMemcpyHostToDevice
    );

    dim3 threads(16, 16);
    dim3 blocks(
        (width + 15) / 16,
        (height + 15) / 16
    );

    // Warm-up
    for (int i = 0; i < 5; i++) {
        grayscaleKernel<<<blocks, threads>>>(
            d_input, d_output, width, height
        );
    }

    cudaDeviceSynchronize();

    // CUDA events for benchmarking
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const int iterations = 50;

    cudaEventRecord(start);

    for (int i = 0; i < iterations; i++) {
        grayscaleKernel<<<blocks, threads>>>(
            d_input, d_output, width, height
        );
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float totalTime = 0.0f;

    cudaEventElapsedTime(&totalTime, start, stop);

    float averageTime = totalTime / iterations;

    // Copy processed image back to CPU
    cudaMemcpy(
        output.data, d_output, size,
        cudaMemcpyDeviceToHost
    );

    cv::imwrite(
        "GPU-Accelerated-Image-Processing/output/grayscale/grayscale.jpg",
        output
    );

    std::cout << "GPU Grayscale completed successfully!" << std::endl;
    std::cout << "Image Size: " << width << " x " << height << std::endl;
    std::cout << "GPU Kernel Average Time: "
              << averageTime << " ms" << std::endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
