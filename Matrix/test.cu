#include <iostream>
#include <vector>
#include "matrixmul.cu"

int main() {
    int width = 4;
    std::vector<float> M = {1, 2, 3, 4, 
                            5, 6, 7, 8, 
                            9, 10, 11, 12, 
                            13, 14, 15, 16};
    std::vector<float> N = {1, 2, 3, 4, 
                            5, 6, 7, 8, 
                            9, 10, 11, 12, 
                            13, 14, 15, 16};
    std::vector<float> P(width * width);

    matrix_multiplication(M, N, P, width, width, width, width);

    for(int i = 0; i < width; i++) {
        for(int j = 0; j < width; j++) {
            std::cout << P[i * width + j] << " ";
        }
        std::cout << std::endl;
    }
    return 0;
}