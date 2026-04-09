#include <stdio.h>
#include <cuda_runtime.h>
#include <math.h>
#include <time.h>

// Exercise derived from Chapter 2 from PMPP.
// Uses __host__ __device__ function (mentioned but not developed yet) 
// Benchmarks speed of GPU vs CPU

__host__ __device__ void addition(float* A, float* B, float *C, int i){
    C[i] = A[i] + B[i];
}

__global__ void vecAddKernel(float* A, float* B, float *C, int n){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i<n){
        addition(A,B,C,i);
    }
}

void vecAddCpu(float* A, float* B, float *C, int n){
    for (int i=0; i<n; i++){
        addition(A,B,C,i);            
    }
    
}

void vecAdd (float* A_h, float* B_h, float* C_h, int n, int block_size, bool cpu){

    if (cpu == true){
        vecAddCpu(A_h, B_h, C_h, n);
        return;
    }

    int size = n*sizeof(float);
    float *A_d, *B_d, *C_d;
    cudaMalloc((void**) &A_d, size);
    cudaMalloc((void**) &B_d, size);
    cudaMalloc((void**) &C_d, size);

    cudaMemcpy(A_d, A_h, size, cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B_h, size, cudaMemcpyHostToDevice);
    
    vecAddKernel<<<ceil(n/float(block_size)), block_size>>>(A_d, B_d, C_d, n);
    cudaMemcpy(C_h, C_d, size, cudaMemcpyDeviceToHost);

    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
}


void timeFunctions(int n, int block_size, bool cpu){
    
    int size = n * sizeof(float);
    float* A = (float*)malloc(size);
    float* B = (float*)malloc(size);

    for (int i=0; i<n; i++){
        A[i] = i;
        B[i] = 2*i;
    }


    float* C = (float*)malloc(size);

    
    clock_t start = clock();
    
    vecAdd(A, B, C, n, block_size, cpu);

    cudaDeviceSynchronize();

    clock_t total = clock() - start;

    printf ("Config: n=%d, block_size=%d ", n, block_size);
    if(cpu == true){
        printf("cpu\n");
    }
    else{
        printf("gpu\n");
    }

    printf("C[10] = %f\n", C[10]);

    printf("Operations took %f seconds\n", float(total)/CLOCKS_PER_SEC);

    free(A);
    free(B);
    free(C);
}

int main(){

    timeFunctions(10000,256,false);
    timeFunctions(10000,256,true);

    timeFunctions(100000,256,false);
    timeFunctions(100000,256,true);

    timeFunctions(1000000,256,false);
    timeFunctions(1000000,256,true);

    timeFunctions(10000000,256,false);
    timeFunctions(10000000,256,true);

    return 0;
}
