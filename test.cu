#include<iostream>
#include "main.cu"

int main(){
    int width = 4;
    float M[width * width] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    float N[width * width] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    float P[width * width];
    matrix_multiplication(M, N, P, width);
    for(int i = 0; i < width * width; i++){
        std::cout << P[i] << " ";
    }
    std::cout << std::endl;
    return 0;
}