# CUDA Matrix Multiplication

A simple CUDA implementation of matrix multiplication, demonstrating GPU-accelerated parallel computation using NVIDIA's CUDA programming model.

## How It Works

The project performs **C = A × B** for square matrices using CUDA:

1. **Host** allocates matrices and copies input data to the GPU
2. **Kernel** launches a 2D grid of threads — each thread computes one element of the output matrix by performing a dot product of a row from A and a column from B
3. **Result** is copied back from GPU to host memory

### Kernel Logic

Each thread at position `(ty, tx)` computes:

```
P[ty][tx] = Σ M[ty][i] * N[i][tx]   for i = 0..width-1
```

## Prerequisites

- NVIDIA GPU with CUDA support
- [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) installed
- `nvcc` compiler available in PATH

## Build & Run

```bash
# Compile (replace sm_89 with your GPU's compute capability)
nvcc -arch=sm_89 test.cu -o mat_mul

# Run
./mat_mul
```

### Finding Your Compute Capability

```bash
nvidia-smi --query-gpu=compute_cap --format=csv,noheader
```

Common values: `sm_75` (Turing), `sm_86` (Ampere), `sm_89` (Ada Lovelace)

## Sample Output

For two 4×4 matrices with values 1–16:

```
90 100 110 120 202 228 254 280 314 356 398 440 426 484 542 600
```

## Limitations

- Only supports **square matrices** (N×N)
- Matrix width is limited by the **max threads per block** (typically 1024, so max width = 32)
- No shared memory tiling — this is a naive implementation for learning purposes
