#include <stdio.h>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <cuda_runtime.h>
#include <unistd.h>
#include <string.h>

// Exercise from chapter 3 from PMPP (blurring)
// Modified so that it accepts a png path for the input and output, an uneven int for the blur kernel size, and does the conversion
// Kernels works only for colored images, unlike the book version which is grayscale only



__global__ void blurImageKernel(unsigned char* in_d, unsigned char* out_d, int width, int height, int channels, int kernel_size){
    int col = blockIdx.x * blockDim.x + threadIdx.x;    
    int row = blockIdx.y * blockDim.y + threadIdx.y;    

    if(col<width && row<height){

        int offset = row * width + col;
        int new_red = 0;
        int new_green = 0;
        int new_blue = 0;

        int nb_pixels = 0;
        

        for (int new_col = col - kernel_size/2; new_col<col+kernel_size/2+1; new_col++){
            for (int new_row = row - kernel_size/2; new_row<row+kernel_size/2+1; new_row++){
                if(!(new_col<width) || !(new_row<height) || !(new_col >= 0) || !(new_row >= 0)) {
                    continue;
                }
                int new_offset = new_row * width + new_col;
                new_red += in_d[new_offset*channels];
                new_green += in_d[new_offset*channels+1];
                new_blue += in_d[new_offset*channels+2];
                nb_pixels++;
            }
        }

        out_d[offset*channels] = new_red/float(nb_pixels);
        out_d[offset*channels+1] = new_green/float(nb_pixels);
        out_d[offset*channels+2] = new_blue/float(nb_pixels);
    }
}


void blurImage(unsigned char* in_h, unsigned char * out_h, int width, int height, int channels, int kernel_size){
 
    unsigned char *in_d, *out_d;
    size_t size = width*height*channels;
    cudaMalloc((void**) &in_d, sizeof(unsigned char) * size);
    cudaMalloc((void**) &out_d, sizeof(unsigned char) * size);
    
    cudaMemcpy(in_d, in_h, size, cudaMemcpyHostToDevice);

    dim3 dimGrid(ceil(width/16.0), ceil(height/16.0), 1);

    dim3 dimBlock(16,16,1);

    blurImageKernel<<<dimGrid, dimBlock>>>(in_d, out_d, width, height, channels, kernel_size);

    cudaMemcpy(out_h, out_d, size, cudaMemcpyDeviceToHost);

    cudaFree(in_d);
    cudaFree(out_d);

}


int main(int argc, char* argv[]){
    int opt;

    char * input_file = NULL;
    char * output_file = NULL;
    int kernel_size = 3;

    while ((opt = getopt(argc, argv, "i:o:k:")) != -1){
        switch (opt){
            case 'i' : 
                input_file = optarg;
                break;
            case 'o' : 
                output_file = optarg;
                break;
            case 'k':
                kernel_size = atoi(optarg);
                break;                    
            default:
                printf("Usage: %s -i input_file -o output_file\n", argv[0]);
        }
    }

    if (input_file == NULL || output_file == NULL) {
            printf("Usage: %s -i input_file -o output_file -k kernel_size\n", argv[0]);
                return 1;
                
    }
    
    if (strcmp(input_file + strlen(input_file) - 4, ".png") != 0) {
            printf("Error: input file must be a PNG\n");
                return 1; 
    }

    if (kernel_size <= 0){
        printf("Error: kernel size must be positive\n");
        return 1;
    }

    if (kernel_size%2 != 1){
        printf("Error: kernel size must be uneven\n");
        return 1;
    }

    int width, height, channels;
    unsigned char* in_h = stbi_load(input_file, &width, &height, &channels, 3); // Force 3 channels

    if (in_h == NULL){
        printf("Failed to load image: %s\n", stbi_failure_reason());
        return 1;
    }

    unsigned char* out_h = (unsigned char*) malloc(width*height*channels*sizeof(unsigned char));

    blurImage(in_h, out_h, width, height, channels, kernel_size);

    stbi_write_png(output_file, width, height, channels, out_h, width * channels);

    free(out_h);
    stbi_image_free(in_h);
    return 0;

}
