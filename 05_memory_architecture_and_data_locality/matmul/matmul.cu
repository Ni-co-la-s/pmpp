
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <time.h>

#define TILE_SIZE 32

// Exercise from chapter 5 from PMPP (matrix multiplication with tiling)
// Reused matmul without tiling from chapter 3 and compare (there might still be overhead from
// initialization of matrices in the measurement)

__global__ void matmulKernel(float *A_d, float *B_d, float *C_d, int m, int n, int p) {
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;

    __shared__ float A_s[TILE_SIZE][TILE_SIZE];
    __shared__ float B_s[TILE_SIZE][TILE_SIZE];

    float acc = 0.0f;

    for (int i = 0; i < (n + TILE_SIZE - 1) / TILE_SIZE; i++) {
        if (i * TILE_SIZE + tx < n && row < m) {
            A_s[ty][tx] = A_d[row * n + i * TILE_SIZE + tx];
        } else {
            A_s[ty][tx] = 0;
        }

        if (i * TILE_SIZE + ty < n && col < p) {
            B_s[ty][tx] = B_d[(i * TILE_SIZE + ty) * p + col];
        } else {
            B_s[ty][tx] = 0;
        }

        __syncthreads();

        for (int j = 0; j < TILE_SIZE; j++) {
            acc += A_s[ty][j] * B_s[j][tx];
        }

        __syncthreads();
    }

    if (row < m && col < p) {
        C_d[row * p + col] = acc;
    }
}

// Imported from matmul exercise in chapter 03 as based version
__global__ void matmulKernelBase(float *A, float *B, float *C, int m, int n, int p) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < p) {
        float s = 0;
        for (int k = 0; k < n; k++) {
            s += A[row * n + k] * B[k * p + col];
        }

        C[row * p + col] = s;
    }
}

void matmul(float *A_h, float *B_h, float *C_h, int m, int n, int p, bool tiled) {
    float *A_d, *B_d, *C_d;

    cudaMalloc((void **)&A_d, sizeof(float) * m * n);
    cudaMalloc((void **)&B_d, sizeof(float) * n * p);
    cudaMalloc((void **)&C_d, sizeof(float) * m * p);

    cudaMemcpy(A_d, A_h, sizeof(float) * m * n, cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B_h, sizeof(float) * n * p, cudaMemcpyHostToDevice);

    dim3 dimGrid(ceil(p / float(TILE_SIZE)), ceil(m / float(TILE_SIZE)), 1);
    dim3 dimBlock(TILE_SIZE, TILE_SIZE, 1);
    if (tiled) {
        matmulKernel<<<dimGrid, dimBlock>>>(A_d, B_d, C_d, m, n, p);
    } else {
        matmulKernelBase<<<dimGrid, dimBlock>>>(A_d, B_d, C_d, m, n, p);
    }

    cudaMemcpy(C_h, C_d, sizeof(float) * m * p, cudaMemcpyDeviceToHost);

    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
}

void timeFunctions(int m, int n, int p, bool tiled) {
    float *A_h = (float *)malloc(sizeof(float) * m * n);  // A_h (m,n)
    float *B_h = (float *)malloc(sizeof(float) * n * p);  // B_h (n,p)
    float *C_h = (float *)malloc(sizeof(float) * m * p);  // C_h (m,p)

    for (int i = 0; i < m * n; i++) {
        A_h[i] = 1;
    }
    for (int i = 0; i < n * p; i++) {
        B_h[i] = 1;
    }

    // Warmup
    matmul(A_h, B_h, C_h, m, n, p, tiled);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    float elapsedTime;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    matmul(A_h, B_h, C_h, m, n, p, tiled);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&elapsedTime, start, stop);

    printf("Config: m=%d, n=%d, p=%d, block_size=%d ", m, n, p, TILE_SIZE);
    if (tiled) {
        printf("optimized tiled version\n");
    } else {
        printf("suboptimal version\n");
    }

    printf("Operations took %f ms\n", elapsedTime);

    free(A_h);
    free(B_h);
    free(C_h);
}

int main() {
    timeFunctions(10000, 10000, 8000, true);
    timeFunctions(10000, 10000, 8000, false);

    return 0;
}
