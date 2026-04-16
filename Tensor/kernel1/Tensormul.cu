// Tensor multiplication is element wise multiplication
#define BLOCK_SIZE 16

__global__ void tensor_multiplication_kernal(float* M, float* N, float* P, int size){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < size){
        P[idx] = M[idx] * N[idx];
    }
}

void tensor_multiplication(float* M, float* N, float* P, int ndims, int* dims){
    float *md, *nd, *pd;

    long long size = 1;
    for(int i = 0; i < ndims; i++){
        size *= dims[i];
    }
    cudaMalloc((void**)&md, sizeof(float) * size);
    cudaMalloc((void**)&nd, sizeof(float) * size);
    cudaMalloc((void**)&pd, sizeof(float) * size);

    cudaMemcpy(md, M, sizeof(float) * size, cudaMemcpyHostToDevice);
    cudaMemcpy(nd, N, sizeof(float) * size, cudaMemcpyHostToDevice);

    int grid_size = (size + BLOCK_SIZE - 1) / BLOCK_SIZE;
    tensor_multiplication_kernal<<<grid_size, BLOCK_SIZE>>>(md, nd, pd, size);
    
    cudaMemcpy(P, pd, sizeof(float) * size, cudaMemcpyDeviceToHost);

    cudaFree(md);
    cudaFree(nd);
    cudaFree(pd);
}