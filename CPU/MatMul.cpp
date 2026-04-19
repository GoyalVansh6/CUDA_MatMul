#include <iostream>

void cpu_matrix_multiplication(const float* M, const float* N, float* P, int M_rows, int M_cols, int N_rows, int N_cols){
    if(M_cols != N_rows){
        std::cerr << "Error: Inner dimensions do not match." << std::endl;
        return;
    }
    for(int i = 0; i < M_rows; i++){
        for(int j = 0; j < N_cols; j++){
            float sum = 0;
            for(int k = 0; k < M_cols; k++){
                sum += M[i * M_cols + k] * N[k * N_cols + j];
            }
            P[i * N_cols + j] = sum;
        }
    }
}