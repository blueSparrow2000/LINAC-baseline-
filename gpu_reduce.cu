#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gpu_reduce.h"
#include "row_reduce_gf2.cuh"

// A single cleanup path releases resources after any CUDA error
#define CUDA_TRY(expression) do { \
    cudaError_t status_ = (expression); \
    if (status_ != cudaSuccess) { \
        snprintf(error, GF2_ERROR_SIZE, "%s at line %d: %s", #expression, __LINE__, cudaGetErrorString(status_)); \
        goto cleanup; \
    } \
} while (0)

static int compare_stage_time(const void *left, const void *right) {
    double a = *(const double*)left;
    double b = *(const double*)right;
    return (a > b) - (a < b);
}

// Each sample is one stage's cumulative event time over all matrix columns.
static double stage_median(double *samples, int repeat) {
    qsort(samples, (size_t)repeat, sizeof(double), compare_stage_time);
    return 0.5 * (samples[(repeat - 1) / 2] + samples[repeat / 2]);
}

int gpu_initialize(char *name, size_t name_size, char *error) {
    struct cudaDeviceProp properties;
    CUDA_TRY(cudaSetDevice(0));
    CUDA_TRY(cudaGetDeviceProperties(&properties, 0));
    snprintf(name, name_size, "%s", properties.name);
    return 1;
cleanup:
    return 0;
}

void gpu_result_free(GpuResult *result) {
    free(result->matrix.data);
    free(result->elapsed_ms);
    memset(result, 0, sizeof(*result));
}

int gpu_reduce(const Matrix *input, int reduced, int repeat, GpuResult *result, char *error) {
    // Declare resources before any error jump so cleanup is valid in nvcc
    struct cudaDeviceProp properties;
    index_type rows = 0, cols = 0, pitch = 0, folds = 0, column_blocks = 0;
    index_type rank = 0;
    const index_type zero = 0;
    const int no_pivot = 0;
    uint32_t *padded = NULL;
    uint32_t *device_data = NULL;
    index_type *device_candidates = NULL;
    cudaEvent_t start = NULL, stop = NULL;
    cudaEvent_t *stage_events = NULL;
    size_t stage_events_created = 0;
    double *stage_samples = NULL;
    double stage_medians[3] = {0.0, 0.0, 0.0};
    GpuResult output = {{0, 0, NULL}, 0, 0, NULL};
    size_t bytes = 0;
    int success = 0;

    if (input->rows < 1 || input->cols < 1 || !input->data || repeat < 1 || repeat > 10000 || (reduced != 0 && reduced != 1)) {
        snprintf(error, GF2_ERROR_SIZE, "Invalid GPU reduction arguments");
        goto cleanup;
    }
    rows = (index_type)input->rows;
    cols = (index_type)input->cols;
    pitch = (cols + 3) / 4 * 4;
    folds = (rows + 2 * THREADS - 1) / (2 * THREADS);
    column_blocks = (cols + THREADS - 1) / THREADS;
    CUDA_TRY(cudaGetDeviceProperties(&properties, 0));
    if (rows > (index_type)properties.maxGridSize[0] || column_blocks > (index_type)properties.maxGridSize[0] || properties.maxThreadsPerBlock < (int)THREADS) {
        snprintf(error, GF2_ERROR_SIZE, "Matrix exceeds supported launch dimensions");
        goto cleanup;
    }
    if (rows > SIZE_MAX / pitch / sizeof(uint32_t)) {
        snprintf(error, GF2_ERROR_SIZE, "Padded allocation size overflows size_t");
        goto cleanup;
    }
    bytes = (size_t)(rows * pitch) * sizeof(uint32_t);
    padded = (uint32_t*)calloc((size_t)(rows * pitch), sizeof(uint32_t));
    output.matrix.data = (uint32_t*)malloc((size_t)(rows * cols) * sizeof(uint32_t));
    output.elapsed_ms = (float*)malloc((size_t)repeat * sizeof(float));
    stage_samples = (double*)calloc((size_t)repeat * 3, sizeof(double));
    if ((size_t)cols > SIZE_MAX / 4 / sizeof(cudaEvent_t)) {
        snprintf(error, GF2_ERROR_SIZE, "Stage timer allocation size overflows size_t");
        goto cleanup;
    }
    stage_events = (cudaEvent_t*)calloc((size_t)cols * 4, sizeof(cudaEvent_t));
    if (!padded || !output.matrix.data || !output.elapsed_ms || !stage_samples || !stage_events) {
        snprintf(error, GF2_ERROR_SIZE, "Host memory allocation failed");
        goto cleanup;
    }
    output.matrix.rows = input->rows;
    output.matrix.cols = input->cols;
    output.repeat = repeat;
    for (index_type row = 0; row < rows; ++row) {
        memcpy(padded + row * pitch, input->data + row * cols, (size_t)cols * sizeof(uint32_t));
    }
    // cudaMalloc alignment and a multiple-of-four pitch align each uint4
    CUDA_TRY(cudaMalloc((void**)&device_data, bytes));
    CUDA_TRY(cudaMalloc((void**)&device_candidates, (size_t)folds * sizeof(index_type)));
    CUDA_TRY(cudaEventCreate(&start));
    CUDA_TRY(cudaEventCreate(&stop));
    // Create reusable boundary events outside every measured interval.
    for (size_t event = 0; event < (size_t)cols * 4; ++event) {
        CUDA_TRY(cudaEventCreate(&stage_events[event]));
        ++stage_events_created;
    }

    // Copy dimensions and the candidate pointer into the original device state.
    CUDA_TRY(cudaMemcpyToSymbol(NbrRows, &rows, sizeof(rows), 0, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpyToSymbol(NbrColumns, &pitch, sizeof(pitch), 0, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpyToSymbol(TrueNbrColumns, &cols, sizeof(cols), 0, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpyToSymbol(NbrRowFoldings, &folds, sizeof(folds), 0, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpyToSymbol(ReducedEchelon, &reduced, sizeof(reduced), 0, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpyToSymbol(IndicesOfMaxmiumCandidates, &device_candidates,
                                sizeof(device_candidates), 0, cudaMemcpyHostToDevice));

    printf("Stage 1: ThreadsReduceToMaxIndex\n");
    printf("Stage 2: BlocksReduceToMaxIndex + SwitchRows + CompareHeadToTolerance\n");
    printf("Stage 3: ConditionalRescaleRow + ConditionalRowReduce + IncrementCounters\n");

    // Run one warm-up, then measure repeat fresh reductions of the input
    for (int run = 0; run <= repeat; ++run) {
        float milliseconds = 0;
        CUDA_TRY(cudaMemcpy(device_data, padded, bytes, cudaMemcpyHostToDevice));
        CUDA_TRY(cudaMemcpyToSymbol(i, &zero, sizeof(zero), 0, cudaMemcpyHostToDevice));
        CUDA_TRY(cudaMemcpyToSymbol(j, &zero, sizeof(zero), 0, cudaMemcpyHostToDevice));
        CUDA_TRY(cudaMemcpyToSymbol(bHeadIsBiggerThanTolerance, &no_pivot, sizeof(no_pivot), 0, cudaMemcpyHostToDevice));
        CUDA_TRY(cudaDeviceSynchronize());
        CUDA_TRY(cudaEventRecord(start, 0));
        for (int col = 0; col < input->cols; ++col) {
            // Same-stream kernel boundaries provide global ordering of stages
            if (run > 0) CUDA_TRY(cudaEventRecord(stage_events[(size_t)col * 4], 0));
            ThreadsReduceToMaxIndex<<<(unsigned int)folds, THREADS>>>(device_data);
            CUDA_TRY(cudaGetLastError());
            if (run > 0) CUDA_TRY(cudaEventRecord(stage_events[(size_t)col * 4 + 1], 0));
            BlocksReduceToMaxIndex<<<1, THREADS>>>(device_data);
            CUDA_TRY(cudaGetLastError());
            SwitchRows<<<(unsigned int)column_blocks, THREADS>>>(device_data);
            CUDA_TRY(cudaGetLastError());
            CompareHeadToTolerance<<<1, 1>>>(device_data);
            CUDA_TRY(cudaGetLastError());
            if (run > 0) CUDA_TRY(cudaEventRecord(stage_events[(size_t)col * 4 + 2], 0));
            ConditionalRescaleRow<<<(unsigned int)column_blocks, THREADS>>>(device_data);
            CUDA_TRY(cudaGetLastError());
            ConditionalRowReduce<<<(unsigned int)rows, THREADS>>>(device_data);
            CUDA_TRY(cudaGetLastError());
            IncrementCounters<<<1, 1>>>();
            CUDA_TRY(cudaGetLastError());
            if (run > 0) CUDA_TRY(cudaEventRecord(stage_events[(size_t)col * 4 + 3], 0));
        }
        CUDA_TRY(cudaEventRecord(stop, 0));
        CUDA_TRY(cudaEventSynchronize(stop));
        CUDA_TRY(cudaEventElapsedTime(&milliseconds, start, stop));
        if (run > 0) {
            output.elapsed_ms[run - 1] = milliseconds;
            // The stop event already completed; never synchronize per column.
            for (int col = 0; col < input->cols; ++col) {
                for (int stage = 0; stage < 3; ++stage) {
                    float elapsed = 0.0f;
                    CUDA_TRY(cudaEventElapsedTime(&elapsed, stage_events[(size_t)col * 4 + stage], stage_events[(size_t)col * 4 + stage + 1]));
                    stage_samples[(size_t)stage * repeat + run - 1] += elapsed;
                }
            }
            printf("Stage trial %d: total=%.6f ms; stage1=%.6f ms; stage2=%.6f ms; stage3=%.6f ms\n", run, milliseconds, stage_samples[run - 1], stage_samples[(size_t)repeat + run - 1], stage_samples[(size_t)repeat * 2 + run - 1]);
        }
    }

    // Copying, removing padding, and checking results are outside the timer
    CUDA_TRY(cudaMemcpy(padded, device_data, bytes, cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpyFromSymbol(&rank, i, sizeof(rank), 0, cudaMemcpyDeviceToHost));
    if (rank > rows || rank > cols) {
        snprintf(error, GF2_ERROR_SIZE, "Invalid GPU rank");
        goto cleanup;
    }
    output.rank = (int)rank;
    for (index_type row = 0; row < rows; ++row) {
        memcpy(output.matrix.data + row * cols, padded + row * pitch, (size_t)cols * sizeof(uint32_t));
        for (index_type col = cols; col < pitch; ++col) {
            if (padded[row * pitch + col] != 0) {
                snprintf(error, GF2_ERROR_SIZE, "Padding was corrupted");
                goto cleanup;
            }
        }
    }
    for (int stage = 0; stage < 3; ++stage)
        stage_medians[stage] = stage_median(stage_samples + (size_t)stage * repeat, repeat);
    printf("Stage medians: stage1=%.6f ms; stage2=%.6f ms; stage3=%.6f ms\n", stage_medians[0], stage_medians[1], stage_medians[2]);
    printf("Stage times sum all n columns per run; warm-up is excluded.\n");
    printf("CUDA events add timing overhead; intervals can include device idle gaps. Independent medians need not add up.\n");
    printf("STAGE_MEDIANS_MS\t%.6f\t%.6f\t%.6f\n", stage_medians[0], stage_medians[1], stage_medians[2]);
    success = 1;
cleanup:
    // Cleanup is attempted even after an asynchronous CUDA failure
    if (stop) cudaEventDestroy(stop);
    if (start) cudaEventDestroy(start);
    for (size_t event = 0; event < stage_events_created; ++event)
        cudaEventDestroy(stage_events[event]);
    free(stage_events);
    free(stage_samples);
    if (device_candidates) cudaFree(device_candidates);
    if (device_data) cudaFree(device_data);
    free(padded);
    if (success) *result = output;
    else gpu_result_free(&output);
    return success;
}
