#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cases.h"

// Enumerate all row combinations: bit v marks vector v in the row space
// This small oracle uses no Gaussian elimination
static unsigned int row_span(const Matrix *matrix) {
    unsigned int space = 0;
    for (unsigned int combination = 0; combination < 8; ++combination) {
        unsigned int value = 0;
        for (unsigned int row = 0; row < 3; ++row) {
            if ((combination >> row) & 1U) {
                for (unsigned int col = 0; col < 3; ++col)
                    value ^= matrix->data[row * 3 + col] << col;
            }
        }
        space |= 1U << value;
    }
    return space;
}

static unsigned int bit_count(unsigned int value) {
    unsigned int count = 0;
    for (; value; value >>= 1) count += value & 1U;
    return count;
}

int main(void) {
    const char *fixtures[] = {"square", "singular", "zero", "rectangular", "tall", "wide"};
    const char *bad_inputs[] = {"0 1\n", "-1 2\n", "1 2\n0\n", "1 1\n2\n", "1 1\n1.0\n", "1 1\n0 1\n", "2147483648 1\n"};
    const char *temp_path = "tests/cpu_test_input.tmp";
    Matrix input = {0, 0, NULL}, output = {0, 0, NULL};
    char error[GF2_ERROR_SIZE] = "Test failed";
    char name[80], path[160];
    int status = EXIT_FAILURE;
    for (int number = 0; number < GF2_CASE_COUNT; ++number) {
        int rank;
        if (!make_test_case(number, &input, name, sizeof(name), error) || !matrix_copy(&output, &input, error)) goto cleanup;
        rank = cpu_rref(&output);
        if (!verify_result(&input, &output, rank, 1, error)) goto cleanup;
        if (number < 512 && (row_span(&input) != row_span(&output) || bit_count(row_span(&input)) != (1U << rank))) {
            snprintf(error, sizeof(error), "Exhaustive row-space oracle mismatch");
            goto cleanup;
        }
        matrix_free(&input);
        matrix_free(&output);
    }
    for (size_t k = 0; k < sizeof(fixtures) / sizeof(fixtures[0]); ++k) {
        snprintf(path, sizeof(path), "examples/%s.txt", fixtures[k]);
        if (!matrix_read(path, &input, error)) goto cleanup;
        cpu_rref(&input);
        snprintf(path, sizeof(path), "examples/%s_expected.txt", fixtures[k]);
        if (!matrix_read(path, &output, error) || !matrix_equal(&input, &output, error)) goto cleanup;
        matrix_free(&input);
        matrix_free(&output);
    }
    // Reject malformed input instead of silently reducing values modulo two
    for (size_t k = 0; k < sizeof(bad_inputs) / sizeof(bad_inputs[0]); ++k) {
        FILE *file = fopen(temp_path, "w");
        int failed;
        if (!file) { snprintf(error, sizeof(error), "Cannot create test file"); goto cleanup; }
        failed = fputs(bad_inputs[k], file) == EOF;
        if (fclose(file)) failed = 1;
        if (failed) { snprintf(error, sizeof(error), "Cannot write test file"); goto cleanup; }
        if (matrix_read(temp_path, &input, error)) {
            snprintf(error, sizeof(error), "Malformed input accepted");
            goto cleanup;
        }
    }
    printf("CPU TEST PASS: %d matrices, 512 exhaustive row-space checks, "
           "6 fixtures, 7 invalid inputs\n", GF2_CASE_COUNT);
    status = EXIT_SUCCESS;
cleanup:
    remove(temp_path);
    matrix_free(&input);
    matrix_free(&output);
    if (status != EXIT_SUCCESS) fprintf(stderr, "%s\n", error);
    return status;
}
