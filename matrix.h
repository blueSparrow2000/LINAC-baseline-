// Matrix storage, text I/O, and exact GF(2) validation in ISO C11
#ifndef GF2_MATRIX_H
#define GF2_MATRIX_H
#include <stdint.h>
#include <stddef.h>
#define GF2_ERROR_SIZE 256

typedef struct {
    int rows;
    int cols;
    uint32_t *data;
} Matrix;

// Initialize each Matrix to {0, 0, NULL} before passing it as an output
// Successful output functions transfer ownership to the caller
int matrix_create(Matrix *out, int rows, int cols, char *error);
void matrix_free(Matrix *matrix);
int matrix_copy(Matrix *out, const Matrix *input, char *error);
int matrix_read(const char *path, Matrix *out, char *error);
int matrix_write(const char *path, const Matrix *matrix, char *error);
int matrix_equal(const Matrix *actual, const Matrix *expected, char *error);
int cpu_rref(Matrix *matrix);
int verify_result(const Matrix *input, const Matrix *output,
                  int gpu_rank, int reduced, char *error);
int parse_u32(const char *text, uint32_t *value);
#endif
