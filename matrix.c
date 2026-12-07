#include "matrix.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <ctype.h>
#include <errno.h>

int parse_u32(const char *text, uint32_t *value) {
    char *end = NULL;
    unsigned long long number;
    if (!text[0] || text[0] == '-') return 0;
    errno = 0;
    number = strtoull(text, &end, 10);
    if (errno || end == text || *end || number > UINT32_MAX) return 0;
    *value = (uint32_t)number;
    return 1;
}

int matrix_create(Matrix *out, int rows, int cols, char *error) {
    size_t count;
    if (rows <= 0 || cols <= 0 || (size_t)rows > SIZE_MAX / (size_t)cols / sizeof(uint32_t)) {
        snprintf(error, GF2_ERROR_SIZE, "Invalid matrix dimensions or allocation overflow");
        return 0;
    }
    count = (size_t)rows * (size_t)cols;
    out->data = (uint32_t *)calloc(count, sizeof(uint32_t));
    if (!out->data) {
        snprintf(error, GF2_ERROR_SIZE, "Cannot allocate %zu matrix entries", count);
        return 0;
    }
    out->rows = rows;
    out->cols = cols;
    return 1;
}

void matrix_free(Matrix *matrix) {
    free(matrix->data);
    matrix->data = NULL;
    matrix->rows = matrix->cols = 0;
}

int matrix_copy(Matrix *out, const Matrix *input, char *error) {
    if (!matrix_create(out, input->rows, input->cols, error)) return 0;
    memcpy(out->data, input->data, (size_t)input->rows * input->cols * sizeof(uint32_t));
    return 1;
}

// Consume a complete whitespace-delimited token and reject oversized tokens
static int read_token(FILE *file, char *token, size_t capacity) {
    int ch;
    size_t length = 0;
    int too_long = 0;
    do { ch = fgetc(file); } while (ch != EOF && isspace((unsigned char)ch));
    if (ch == EOF) return 0;
    do {
        if (length + 1 < capacity) token[length++] = (char)ch;
        else too_long = 1;
        ch = fgetc(file);
    } while (ch != EOF && !isspace((unsigned char)ch));
    token[length] = '\0';
    return too_long ? -1 : 1;
}

int matrix_read(const char *path, Matrix *out, char *error) {
    FILE *file = fopen(path, "r");
    Matrix result = {0, 0, NULL};
    char token[64];
    uint32_t rows, cols;
    size_t count;
    int ok = 0;
    if (!file) {
        snprintf(error, GF2_ERROR_SIZE, "Cannot open input %.180s", path);
        return 0;
    }
    if (read_token(file, token, sizeof(token)) != 1 || !parse_u32(token, &rows) ||
        read_token(file, token, sizeof(token)) != 1 || !parse_u32(token, &cols) ||
        rows == 0 || cols == 0 || rows > INT_MAX || cols > INT_MAX) {
        snprintf(error, GF2_ERROR_SIZE, "Invalid positive dimensions in %.160s", path);
        goto cleanup;
    }
    if (!matrix_create(&result, (int)rows, (int)cols, error)) goto cleanup;
    count = (size_t)rows * cols;
    for (size_t k = 0; k < count; ++k) {
        if (read_token(file, token, sizeof(token)) != 1 ||
            token[1] != '\0' || (token[0] != '0' && token[0] != '1')) {
            snprintf(error, GF2_ERROR_SIZE, "Expected 0 or 1 at entry %zu in %.120s", k, path);
            goto cleanup;
        }
        result.data[k] = (uint32_t)(token[0] - '0');
    }
    if (read_token(file, token, sizeof(token)) != 0 || ferror(file)) {
        snprintf(error, GF2_ERROR_SIZE, "Extra entries or read error in %.160s", path);
        goto cleanup;
    }
    *out = result;
    result.data = NULL;
    ok = 1;
cleanup:
    matrix_free(&result);
    fclose(file);
    return ok;
}

int matrix_write(const char *path, const Matrix *matrix, char *error) {
    FILE *file = fopen(path, "w");
    int failed;
    if (!file) {
        snprintf(error, GF2_ERROR_SIZE, "Cannot open output %.180s", path);
        return 0;
    }
    fprintf(file, "%d %d\n", matrix->rows, matrix->cols);
    for (int row = 0; row < matrix->rows; ++row) {
        for (int col = 0; col < matrix->cols; ++col) {
            fprintf(file, "%s%u", col ? " " : "", (unsigned)matrix->data[(size_t)row * matrix->cols + col]);
        }
        fputc('\n', file);
    }
    failed = ferror(file);
    if (fclose(file) != 0) failed = 1;
    if (failed) snprintf(error, GF2_ERROR_SIZE, "Error writing %.180s", path);
    return !failed;
}

// The CPU reference uses scalar XOR and the first available pivot row
int cpu_rref(Matrix *matrix) {
    int pivot_row = 0;
    for (int col = 0; col < matrix->cols && pivot_row < matrix->rows; ++col) {
        int selected = pivot_row;
        size_t pivot_base, selected_base;
        while (selected < matrix->rows && matrix->data[(size_t)selected * matrix->cols + col] == 0) ++selected;
        if (selected == matrix->rows) continue;
        pivot_base = (size_t)pivot_row * matrix->cols;
        selected_base = (size_t)selected * matrix->cols;
        for (int k = 0; k < matrix->cols; ++k) {
            uint32_t temp = matrix->data[pivot_base + k];
            matrix->data[pivot_base + k] = matrix->data[selected_base + k];
            matrix->data[selected_base + k] = temp;
        }
        for (int row = 0; row < matrix->rows; ++row) {
            size_t base = (size_t)row * matrix->cols;
            if (row == pivot_row || matrix->data[base + col] == 0) continue;
            for (int k = col; k < matrix->cols; ++k) matrix->data[base + k] ^= matrix->data[pivot_base + k];
        }
        ++pivot_row;
    }
    return pivot_row;
}

int matrix_equal(const Matrix *actual, const Matrix *expected, char *error) {
    if (actual->rows != expected->rows || actual->cols != expected->cols) {
        snprintf(error, GF2_ERROR_SIZE, "Matrix dimensions differ");
        return 0;
    }
    for (size_t k = 0; k < (size_t)actual->rows * actual->cols; ++k) {
        if (actual->data[k] != expected->data[k]) {
            snprintf(error, GF2_ERROR_SIZE, "Mismatch at row %zu, column %zu", k / actual->cols, k % actual->cols);
            return 0;
        }
    }
    return 1;
}

int verify_result(const Matrix *input, const Matrix *output, int gpu_rank, int reduced, char *error) {
    Matrix reference = {0, 0, NULL}, canonical = {0, 0, NULL};
    int previous_pivot = -1, counted_rank = 0, found_zero_row = 0;
    int ok = 0, cpu_rank;
    if (input->rows != output->rows || input->cols != output->cols) {
        snprintf(error, GF2_ERROR_SIZE, "Output dimensions differ from input");
        return 0;
    }
    for (int row = 0; row < output->rows; ++row) {
        int pivot = -1;
        size_t base = (size_t)row * output->cols;
        for (int col = 0; col < output->cols; ++col) {
            if (output->data[base + col] > 1) {
                snprintf(error, GF2_ERROR_SIZE, "Nonbinary output"); return 0;
            }
            if (pivot < 0 && output->data[base + col]) pivot = col;
        }
        if (pivot < 0) { found_zero_row = 1; continue; }
        if (found_zero_row || pivot <= previous_pivot) {
            snprintf(error, GF2_ERROR_SIZE, "Invalid echelon structure"); return 0;
        }
        if (reduced) {
            for (int other = 0; other < row; ++other) {
                if (output->data[(size_t)other * output->cols + pivot]) {
                    snprintf(error, GF2_ERROR_SIZE, "Nonzero above RREF pivot"); return 0;
                }
            }
        }
        previous_pivot = pivot;
        ++counted_rank;
    }
    if (!matrix_copy(&reference, input, error)) goto cleanup;
    cpu_rank = cpu_rref(&reference);
    if (gpu_rank != cpu_rank || gpu_rank != counted_rank) {
        snprintf(error, GF2_ERROR_SIZE, "Incorrect rank"); goto cleanup;
    }
    // Normalize REF before comparison because valid pivot choices may differ.
    if (!reduced) {
        if (!matrix_copy(&canonical, output, error)) goto cleanup;
        cpu_rref(&canonical);
        ok = matrix_equal(&canonical, &reference, error);
    } else ok = matrix_equal(output, &reference, error);
cleanup:
    matrix_free(&canonical);
    matrix_free(&reference);
    return ok;
}
