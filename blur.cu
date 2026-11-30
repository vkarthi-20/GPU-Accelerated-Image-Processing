
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>

__global__ void gaussianBlurKernel(
    unsigned char* input,
    unsigned char* output,
    int width,
    int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int weights[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    int sumB = 0, sumG = 0, sumR = 0;

    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {

            int px = max(0, min(x + kx, width - 1));
            int py = max(0, min(y + ky, height - 1));

            int idx = (py * width + px) * 3;
            int w = weights[ky + 1][kx + 1];

            sumB += input[idx] * w;
            sumG += input[idx + 1] * w;
            sumR += input[idx + 2] * w;
        }
    }

    int outIdx = (y * width + x) * 3;

    output[outIdx]     = sumB / 16;
    output[outIdx + 1] = sumG / 16;
    output[outIdx + 2] = sumR / 16;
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
        gaussianBlurKernel<<<blocks, threads>>>(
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
        gaussianBlurKernel<<<blocks, threads>>>(
            d_input, d_output, width, height
        );
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float totalTime = 0.0f;
    cudaEventElapsedTime(&totalTime, start, stop);

    float averageTime = totalTime / iterations;

    cudaMemcpy(
        output.data, d_output, size,
        cudaMemcpyDeviceToHost
    );

    cv::imwrite(
        "GPU-Accelerated-Image-Processing/output/blur/blur.jpg",
        output
    );

    std::cout << "GPU Gaussian Blur completed successfully!" << std::endl;
    std::cout << "Image Size: " << width << " x " << height << std::endl;
    std::cout << "GPU Kernel Average Time: "
              << averageTime << " ms" << std::endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
