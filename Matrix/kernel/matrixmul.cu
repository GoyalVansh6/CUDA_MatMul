#ifndef MATRIXMUL_CU
#define MATRIXMUL_CU

#define TILE_WIDTH 16

#include <iostream>
#include <vector>

using namespace std;

void valid_dims(int M_rows, int M_cols, int N_rows, int N_cols) {
    if (M_rows <= 0 || M_cols <= 0 || N_rows <= 0 || N_cols <= 0) {
        std::cerr << "Error: Matrix dimensions must be positive." << std::endl;
        return;
    }
    if (M_cols != N_rows) {
        std::cerr << "Error: Inner dimensions do not match (" 
                  << M_cols << " != " << N_rows << ")." << std::endl;
        return;
    }
}

__global__ void matrix_multiplication_kernel(float* M, float* N, float* P, int M_rows, int N_cols, int common_dim){
    __shared__ float Mds[2][TILE_WIDTH][TILE_WIDTH];
    __shared__ float Nds[2][TILE_WIDTH][TILE_WIDTH];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int col = bx * TILE_WIDTH + tx;
    int row = by * TILE_WIDTH + ty;

    float Pvalue = 0;

    int numTiles = (common_dim + TILE_WIDTH - 1) / TILE_WIDTH;

    Mds[0][ty][tx] = (row < M_rows && tx < common_dim) ? M[row * common_dim + tx] : 0;
    Nds[0][ty][tx] = (ty < common_dim && col < N_cols) ? N[ty * N_cols + col] : 0;
    __syncthreads();

    for(size_t tile = 0; tile < numTiles; tile++){
        int curr = tile & 1;
        int next = 1 - curr;
        
        if(tile + 1 < numTiles){
            int mNextCol = (tile + 1) * TILE_WIDTH + tx;
            int nNextRow = (tile + 1) * TILE_WIDTH + ty;
            
            Mds[next][ty][tx] = (row < M_rows && mNextCol < common_dim) ? M[row * common_dim + mNextCol] : 0;
            Nds[next][ty][tx] = (nNextRow < common_dim && col < N_cols) ? N[nNextRow * N_cols + col] : 0;
        }
        
        #pragma unroll
        for (int k = 0; k < TILE_WIDTH; ++k) {
            Pvalue += Mds[curr][ty][k] * Nds[curr][k][tx];
        }
        __syncthreads();
    }

    if (row < M_rows && col < N_cols) {
        P[row * N_cols + col] = Pvalue;
    }
}
void matrix_multiplication(const vector<float>& M, const vector<float>& N, vector<float>& P, int M_rows, int M_cols, int N_rows, int N_cols){
    valid_dims(M_rows, M_cols, N_rows, N_cols);
    
    float *Md, *Nd, *Pd;
    int size_M = M_rows * M_cols * sizeof(float);
    int size_N = N_rows * N_cols * sizeof(float);
    int size_P = M_rows * N_cols * sizeof(float);

    cudaError_t err;

    err = cudaMalloc((void**) &Md, size_M);
    if (err != cudaSuccess) { cerr << "cudaMalloc Md failed: " << cudaGetErrorString(err) << endl; return; }
    err = cudaMalloc((void**) &Nd, size_N);
    if (err != cudaSuccess) { cerr << "cudaMalloc Nd failed: " << cudaGetErrorString(err) << endl; return; }
    err = cudaMalloc((void**) &Pd, size_P);
    if (err != cudaSuccess) { cerr << "cudaMalloc Pd failed: " << cudaGetErrorString(err) << endl; return; }

    err = cudaMemcpy(Md, M.data(), size_M, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { cerr << "cudaMemcpy M failed: " << cudaGetErrorString(err) << endl; return; }
    err = cudaMemcpy(Nd, N.data(), size_N, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { cerr << "cudaMemcpy N failed: " << cudaGetErrorString(err) << endl; return; }

    dim3 dimGrid((N_cols + TILE_WIDTH - 1) / TILE_WIDTH, (M_rows + TILE_WIDTH - 1) / TILE_WIDTH);
    dim3 dimBlock(TILE_WIDTH, TILE_WIDTH);

    matrix_multiplication_kernel<<<dimGrid, dimBlock>>>(Md, Nd, Pd, M_rows, N_cols, M_cols);
    err = cudaGetLastError();
    if (err != cudaSuccess) { cerr << "Kernel launch failed: " << cudaGetErrorString(err) << endl; return; }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { cerr << "cudaDeviceSynchronize failed: " << cudaGetErrorString(err) << endl; return; }

    err = cudaMemcpy(P.data(), Pd, size_P, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { cerr << "cudaMemcpy P failed: " << cudaGetErrorString(err) << endl; return; }

    cudaFree(Md);
    cudaFree(Nd);
    cudaFree(Pd);
}

#endif