#ifndef GF2_GPU_REDUCE_H
#define GF2_GPU_REDUCE_H

#include "matrix.h"

// Expose a C ABI because nvcc compiles the CUDA translation unit
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    Matrix matrix;
    int rank;
    int repeat;
    float *elapsed_ms;
} GpuResult;

// Return one on success and zero on failure. The error buffer needs 256 bytes
int gpu_initialize(char *name, size_t name_size, char *error);
// Initialize result to zero. Call gpu_result_free after a successful call
// Use this function sequentially: the kernels share global device state
int gpu_reduce(const Matrix *input, int reduced, int repeat, GpuResult *result, char *error);
void gpu_result_free(GpuResult *result);

#ifdef __cplusplus
}
#endif
#endif
