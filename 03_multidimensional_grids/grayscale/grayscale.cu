#include <stdio.h>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <cuda_runtime.h>
#include <unistd.h>
#include <string.h>

// Exercise from chapter 3 from PMPP (grayscale)
// Modified so that it accepts a png path for the input and output and does the conversion

__global__ void convertGrayscaleKernel(unsigned char* in_d, unsigned char* out_d, int width, int height, int channels){
    int col = blockIdx.x * blockDim.x + threadIdx.x;    
    int row = blockIdx.y * blockDim.y + threadIdx.y;    

    if(col<width && row<height){
        int offset = row * width + col;

        unsigned char r = in_d[offset*channels];
        unsigned char g = in_d[offset*channels+1];
        unsigned char b = in_d[offset*channels+2];

        float ratio = 1.0f/3;

        out_d[offset] = r * ratio + b * ratio + g * ratio;
    }
}


void convertGrayscale(unsigned char* in_h, unsigned char * out_h, int width, int height, int channels){
 
    unsigned char *in_d, *out_d;
    size_t color_size = width*height*channels;
    size_t gray_size = width*height;
    cudaMalloc((void**) &in_d, sizeof(unsigned char) * color_size);
    cudaMalloc((void**) &out_d, sizeof(unsigned char) * gray_size);
    
    cudaMemcpy(in_d, in_h, color_size, cudaMemcpyHostToDevice);

    dim3 dimGrid(ceil(width/16.0), ceil(height/16.0), 1);

    dim3 dimBlock(16,16,1);

    convertGrayscaleKernel<<<dimGrid, dimBlock>>>(in_d, out_d, width, height, channels);

    cudaMemcpy(out_h, out_d, gray_size, cudaMemcpyDeviceToHost);

    cudaFree(in_d);
    cudaFree(out_d);

}


int main(int argc, char* argv[]){
    int opt;

    char * input_file = NULL;
    char * output_file = NULL;

    while ((opt = getopt(argc, argv, "i:o:")) != -1){
        switch (opt){
            case 'i' : 
                input_file = optarg;
                break;
            case 'o' : 
                output_file = optarg;
                break;
            default:
                printf("Usage: %s -i input_file -o output_file\n", argv[0]);
        }
    }

    if (input_file == NULL || output_file == NULL) {
            printf("Usage: %s -i input_file -o output_file\n", argv[0]);
                return 1;
                
    }
    
    if (strcmp(input_file + strlen(input_file) - 4, ".png") != 0) {
            printf("Error: input file must be a PNG\n");
                return 1;
                
    }

    int width, height, channels;
    unsigned char* in_h = stbi_load(input_file, &width, &height, &channels, 3); // Force 3 channels

    if (in_h == NULL){
        printf("Failed to load image: %s\n", stbi_failure_reason());
        return 1;
    }

    unsigned char* out_h = (unsigned char*) malloc(width*height*sizeof(unsigned char));

    convertGrayscale(in_h, out_h, width, height, channels);

    stbi_write_png(output_file, width, height, 1, out_h, width * 1);

    free(out_h);
    stbi_image_free(in_h);
    return 0;

}
