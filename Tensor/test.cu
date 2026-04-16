#include <iostream>
#include <vector>
#include "./kernel1/Tensormul.cu"
#include "../CPU/Tensormul.cpp"

int main() {
    int ndims = 2;
    int dims[] = {4, 4};
    int size = dims[0] * dims[1];

    std::vector<float> M(size);
    std::vector<float> N(size);
    std::vector<float> P_gpu(size);
    std::vector<float> P_cpu(size);

    for (int i = 0; i < size; i++) {
        M[i] = i + 1;
        N[i] = 2.0f;
    }

    std::cout << "Running GPU Tensor Multiplication..." << std::endl;
    tensor_multiplication(M.data(), N.data(), P_gpu.data(), ndims, dims);

    std::cout << "Running CPU Tensor Multiplication..." << std::endl;
    cpu_tensor_multiplication(M.data(), N.data(), P_cpu.data(), ndims, dims);

    bool success = true;
    for (int i = 0; i < size; i++) {
        if (P_gpu[i] != P_cpu[i]) {
            success = false;
            std::cout << "Mismatch at index " << i << ": GPU=" << P_gpu[i] << ", CPU=" << P_cpu[i] << std::endl;
        }
    }

    if (success) {
        std::cout << "TEST PASSED! GPU and CPU results match." << std::endl;
        std::cout << "Result Example (first 4 elements): ";
        for(int i=0; i<4; i++) std::cout << P_gpu[i] << " ";
        std::cout << std::endl;
    } else {
        std::cout << "TEST FAILED! GPU and CPU results differ." << std::endl;
    }

    return 0;
}
