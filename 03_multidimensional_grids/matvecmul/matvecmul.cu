#include <stdio.h>
#include <math.h>
#include <cuda_runtime.h>

// Exercise 2 from chapter 3 from PMPP (matrix vector multiplication)
// Modified so that it accepts arbitrary matrices (book version was about square matrices)
// Test with matrices with only 1 inside of it


__global__ void matvecmulKernel(float* A, float* x, float* y, int m, int n){
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if(col<m){
        float s = 0;
        for(int k=0; k<n; k++){
            s += A[col * n + k];
        }
        y[col]=s;
    }
}


void matvecmul(float * A_h, float * x_h, float * y_h, int m, int n){
    float * A_d;
    float * x_d;
    float * y_d;

    cudaMalloc((void**)&A_d, sizeof(float)*m*n);
    cudaMalloc((void**)&x_d, sizeof(float)*n);
    cudaMalloc((void**)&y_d, sizeof(float)*m);

    cudaMemcpy(A_d, A_h, sizeof(float)*m*n, cudaMemcpyHostToDevice);
    cudaMemcpy(x_d, x_h, sizeof(float)*n, cudaMemcpyHostToDevice);

    matvecmulKernel<<<ceil(m/16.0f), 16>>>(A_d, x_d, y_d, m, n);

    cudaMemcpy(y_h, y_d, sizeof(float)*m, cudaMemcpyDeviceToHost);

    cudaFree(A_d);
    cudaFree(x_d);
    cudaFree(y_d);
    
}


int main(){
    int m = 10;
    int n = 2;

    float* A_h = (float *) malloc(sizeof(float)*m*n); //A_h of shape (m,n)
    float* x_h = (float *) malloc(sizeof(float)*n); //x_h of shape (n)
    float* y_h = (float *) malloc(sizeof(float)*m); //y_h of shape (m)

    for(int i=0; i<m*n; i++){
        A_h[i] = 1; 
    }

    for(int i=0; i<n; i++){
        x_h[i] = 1; 
    }
    
    matvecmul(A_h, x_h, y_h, m, n);

    for(int i=0; i<m; i++){
        if(y_h[i]!=n){
            printf("Error: y_h[%d]=%f (expected %d)\n", i, y_h[i], n);
            return 1;
        }
    }

    printf("All values are correct\n");

    free(A_h);
    free(x_h);
    free(y_h);

    return 0;

}
