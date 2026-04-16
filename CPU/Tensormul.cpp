#include <iostream>
#include <vector>

void cpu_tensor_multiplication(float* M, float* N, float* P, int ndims, int* dims) {
    long long size = 1;
    for (int i = 0; i < ndims; i++) {
        size *= dims[i];
    }

    for (int i = 0; i < size; i++) {
        P[i] = M[i] * N[i];
    }
}
