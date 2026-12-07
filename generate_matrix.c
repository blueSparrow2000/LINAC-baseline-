// Generate a reproducible dense binary matrix without external libraries
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include "matrix.h"
#include "random.h"

int main(int argc, char **argv) {
    uint32_t rows, cols, seed;
    Matrix matrix = {0, 0, NULL};
    Mt19937 random;
    char error[GF2_ERROR_SIZE];
    if (argc != 5 || !parse_u32(argv[1], &rows) || !parse_u32(argv[2], &cols) || rows < 1 || cols < 1 ||  rows > INT_MAX || cols > INT_MAX || !parse_u32(argv[3], &seed)) {
        fprintf(stderr, "Usage: %s rows cols seed output.txt\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (!matrix_create(&matrix, (int)rows, (int)cols, error)) {
        fprintf(stderr, "Error: %s\n", error);
        return EXIT_FAILURE;
    }
    mt_seed(&random, seed);
    for (size_t k = 0; k < (size_t)rows * cols; ++k) matrix.data[k] = mt_next(&random) & 1U;
    if (!matrix_write(argv[4], &matrix, error)) {
        fprintf(stderr, "Error: %s\n", error);
        matrix_free(&matrix);
        return EXIT_FAILURE;
    }
    matrix_free(&matrix);
    return EXIT_SUCCESS;
}
