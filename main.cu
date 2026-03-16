__global__ void matrix_multiplication_kernel(float* Md, float* Nd, float* Pd, int width){
    // Thread indices
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    int tx = blockIdx.x * blockDim.x + threadIdx.x;

    float Pvalue = 0;

    // Pvalue computation
    for(int i = 0; i < width; i++)
        Pvalue += Md[ty * width + i] * Nd[i * width + tx];

    Pd[ty * width + tx] = Pvalue;
}

void matrix_multiplication(float* M, float* N, float* P, int width){
    float *Md, *Nd, *Pd;
    int size = width * width * sizeof(float);
    cudaMalloc((void**) &Md, size);
    cudaMalloc((void**) &Nd, size);
    cudaMalloc((void**) &Pd, size);

    cudaMemcpy(Md, M, size, cudaMemcpyHostToDevice);
    cudaMemcpy(Nd, N, size, cudaMemcpyHostToDevice);

    dim3 dimGrid(1, 1, 1);
    dim3 dimBlock(width, width, 1);
    matrix_multiplication_kernel<<<dimGrid, dimBlock>>>(Md, Nd, Pd, width);    

    cudaMemcpy(P, Pd, size, cudaMemcpyDeviceToHost);

    cudaFree(Md);
    cudaFree(Nd);
    cudaFree(Pd);
}