// Specialize for GF(2)
#ifndef LINAC_GF2_KERNELS_CUH
#define LINAC_GF2_KERNELS_CUH

#include <cuda_runtime.h>
#include <stdint.h>



typedef uint32_t matrix_type;
typedef unsigned long long index_type;
#define THREADS 256U
#define CHUNKSIZE 4U

// Pad each row to a multiple of four for aligned uint4 accesses
__device__ __constant__ index_type NbrRows;
__device__ __constant__ index_type NbrColumns;
__device__ __constant__ index_type TrueNbrColumns;
__device__ __constant__ index_type NbrRowFoldings;
__device__ __constant__ int ReducedEchelon;

// These device variables hold pivot state shared by sequential kernels
// The host resets this state before every matrix and timed repetition
__device__ index_type i;
__device__ index_type j;
__device__ index_type IndexOfMaximum;
__device__ int bHeadIsBiggerThanTolerance;
__device__ matrix_type PivotInverse;
__device__ index_type* IndicesOfMaxmiumCandidates;

// Keep the original modular operations and fix the field size at two
__device__ __forceinline__ matrix_type mul_mod(matrix_type a, matrix_type b) {
    return (matrix_type)(((uint64_t)a * b) % 2ULL);
}
__device__ __forceinline__ matrix_type sub_mod(matrix_type a, matrix_type b) {
    return (a < b) ? (a + 2U - b) : (a - b);
}

// Each thread reads two rows, then a block reduction selects a maximum
// In GF(2), a maximum value of one identifies a valid pivot
__global__ void ThreadsReduceToMaxIndex(matrix_type* Matrix) {
    __shared__ matrix_type values[THREADS];
    __shared__ index_type indices[THREADS];
    const unsigned int tid = threadIdx.x;
    values[tid] = 0;
    indices[tid] = NbrRows;
    const index_type row1 = i + tid + 2ULL * blockDim.x * blockIdx.x;
    const index_type row2 = row1 + blockDim.x;
    if (j < TrueNbrColumns && row2 < NbrRows) {
        const matrix_type value1 = Matrix[row1 * NbrColumns + j];
        const matrix_type value2 = Matrix[row2 * NbrColumns + j];
        // Match the original tie rule: select the second row on equal values
        indices[tid] = value1 > value2 ? row1 : row2;
        values[tid] = value1 > value2 ? value1 : value2;
    } else if (j < TrueNbrColumns && row1 < NbrRows) {
        indices[tid] = row1;
        values[tid] = Matrix[row1 * NbrColumns + j];
    }
    __syncthreads();
    // The host always launches this kernel with 256 threads
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride && indices[tid + stride] < NbrRows && values[tid] < values[tid + stride]) {
            indices[tid] = indices[tid + stride];
            values[tid] = values[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) IndicesOfMaxmiumCandidates[blockIdx.x] = indices[0];
}

// Reduce the first-stage block candidates using one block
__global__ void BlocksReduceToMaxIndex(matrix_type* Matrix) {
    __shared__ matrix_type values[THREADS];
    __shared__ index_type indices[THREADS];
    const unsigned int tid = threadIdx.x;
    values[tid] = 0;
    indices[tid] = NbrRows;
    for (index_type candidate = tid; candidate < NbrRowFoldings; candidate += blockDim.x) {
        const index_type row = IndicesOfMaxmiumCandidates[candidate];
        if (j < TrueNbrColumns && row >= i && row < NbrRows) {
            const matrix_type value = Matrix[row * NbrColumns + j];
            if (values[tid] <= value) {
                indices[tid] = row;
                values[tid] = value;
            }
        }
    }
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride && indices[tid + stride] < NbrRows && values[tid] < values[tid + stride]) {
            indices[tid] = indices[tid + stride];
            values[tid] = values[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) IndexOfMaximum = indices[0];
}

// Move the selected row to the pivot position without changing column order
__global__ void SwitchRows(matrix_type* Matrix) {
    if (i >= NbrRows || IndexOfMaximum >= NbrRows || i == IndexOfMaximum) return;
    const index_type col = (index_type)blockIdx.x * blockDim.x + threadIdx.x;
    if (col < TrueNbrColumns) {
        const index_type first = i * NbrColumns + col;
        const index_type second = IndexOfMaximum * NbrColumns + col;
        const matrix_type value = Matrix[first];
        Matrix[first] = Matrix[second];
        Matrix[second] = value;
    }
}

// A nonzero pivot and its inverse are both one in GF(2)
__global__ void CompareHeadToTolerance(matrix_type* Matrix) {
    bHeadIsBiggerThanTolerance = i < NbrRows && j < TrueNbrColumns && Matrix[i * NbrColumns + j] != 0;
    if (bHeadIsBiggerThanTolerance) PivotInverse = 1;
}

// Retain the normalization stage; it leaves GF(2) values unchanged
__global__ void ConditionalRescaleRow(matrix_type* Matrix) {
    if (!bHeadIsBiggerThanTolerance) return;
    const index_type col = (index_type)blockIdx.x * blockDim.x + threadIdx.x;
    if (col < TrueNbrColumns) {
        const index_type id = i * NbrColumns + col;
        Matrix[id] = mul_mod(Matrix[id], PivotInverse);
    }
}

// One block updates one row, with each thread handling uint4 elements
__global__ void ConditionalRowReduce(matrix_type* Matrix) {
    const index_type row = blockIdx.x;
    if (!bHeadIsBiggerThanTolerance || row >= NbrRows || row == i) return;
    // REF eliminates below the pivot; RREF eliminates above and below it
    if (!ReducedEchelon && row < i) return;

    // Read the head into shared memory before any thread writes a vector
    // Synchronization prevents overlap between a head load and a uint4 store
    __shared__ matrix_type head;
    if (threadIdx.x == 0) head = Matrix[row * NbrColumns + j];
    __syncthreads();
    if (head == 0) return;

    for (index_type idx = j / CHUNKSIZE + threadIdx.x;
         idx < NbrColumns / CHUNKSIZE; idx += blockDim.x) {
        const index_type id = row * (NbrColumns / CHUNKSIZE) + idx;
        const index_type pivot_id = i * (NbrColumns / CHUNKSIZE) + idx;
        uint4 result = ((uint4*)Matrix)[id];
        const uint4 pivot = ((const uint4*)Matrix)[pivot_id];
        // Preserve entries left of the pivot and keep zero padding unchanged
        if (idx * 4 > j) result.x = sub_mod(result.x, mul_mod(pivot.x, head));
        if (idx * 4 + 1 > j) result.y = sub_mod(result.y, mul_mod(pivot.y, head));
        if (idx * 4 + 2 > j) result.z = sub_mod(result.z, mul_mod(pivot.z, head));
        if (idx * 4 + 3 > j) result.w = sub_mod(result.w, mul_mod(pivot.w, head));
        ((uint4*)Matrix)[id] = result;
    }
    // Clear the head only after all vector stores have completed
    __syncthreads();
    if (threadIdx.x == 0) Matrix[row * NbrColumns + j] = 0;
}

// Increment the row only when a pivot exists 
__global__ void IncrementCounters(void) {
    if (bHeadIsBiggerThanTolerance) ++i;
    ++j; // Always increment column
}


#endif
