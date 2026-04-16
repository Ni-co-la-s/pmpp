#include <math.h>
#include <stdio.h>

// Exercise from chapter 3 from PMPP (matrix multiplication)
// Modified so that it accepts arbitrary matrices (book version covered square matrices)
// Test with matrices with only 1 inside of it

__global__ void matmulKernel(float *A, float *B, float *C, int m, int n, int p) {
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

void matmul(float *A_h, float *B_h, float *C_h, int m, int n, int p) {
    float *A_d, *B_d, *C_d;
    cudaMalloc((void **)&A_d, sizeof(float) * m * n);
    cudaMalloc((void **)&B_d, sizeof(float) * n * p);
    cudaMalloc((void **)&C_d, sizeof(float) * m * p);

    cudaMemcpy(A_d, A_h, sizeof(float) * m * n, cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B_h, sizeof(float) * n * p, cudaMemcpyHostToDevice);

    dim3 dimGrid(ceil(p / 16.0), ceil(m / 16.0), 1);
    dim3 dimBlock(16, 16, 1);

    matmulKernel<<<dimGrid, dimBlock>>>(A_d, B_d, C_d, m, n, p);

    cudaMemcpy(C_h, C_d, sizeof(float) * m * p, cudaMemcpyDeviceToHost);

    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
}

int main() {
    int m = 200;
    int n = 300;
    int p = 1000;

    float *A_h = (float *)malloc(sizeof(float) * m * n);  // A_h (m,n)
    float *B_h = (float *)malloc(sizeof(float) * n * p);  // B_h (n,p)
    float *C_h = (float *)malloc(sizeof(float) * m * p);  // C_h (m,p)

    for (int i = 0; i < m * n; i++) {
        A_h[i] = 1;
    }
    for (int i = 0; i < n * p; i++) {
        B_h[i] = 1;
    }

    matmul(A_h, B_h, C_h, m, n, p);

    for (int i = 0; i < m * p; i++) {
        if (C_h[i] != (float)n) {
            printf("Wrong value at index %d: Expected %d and had %f\n", i, n, C_h[i]);
            return 1;
        }
    }
    printf("All values are correct\n");
    free(A_h);
    free(B_h);
    free(C_h);

    return 0;
}
