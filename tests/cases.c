// Deterministic exhaustive, random, singular, and boundary test matrices
#include "cases.h"
#include "../random.h"
#include <stdio.h>
#include <string.h>

int make_test_case(int number, Matrix *out, char *name, size_t name_size, char *error) {
    static const int sizes[11][2] = {{1,1},{1,33},{33,1},{31,33},{33,31},{64,65}, {129,131},{257,259},{7,4099},{513,5},{2051,7}};
    if (number < 0 || number >= GF2_CASE_COUNT) {
        snprintf(error, GF2_ERROR_SIZE, "Invalid test number"); return 0;
    }
    if (number < 512) {
        if (!matrix_create(out, 3, 3, error)) return 0;
        for (unsigned int bit = 0; bit < 9; ++bit) out->data[bit] = ((unsigned int)number >> bit) & 1U;
        snprintf(name, name_size, "exhaustive_%d", number);
    } else if (number < 534) {
        int shape = (number - 512) / 2;
        int deficient = (number - 512) % 2;
        Mt19937 random;
        mt_seed(&random, 20261201U);
        // Reproduce the previous corpus's continuous random sequence
        for (int prior = 0; prior < shape; ++prior)
            for (size_t k = 0; k < (size_t)sizes[prior][0] * sizes[prior][1]; ++k) (void)mt_next(&random);
        if (!matrix_create(out, sizes[shape][0], sizes[shape][1], error)) return 0;
        for (size_t k = 0; k < (size_t)out->rows * out->cols; ++k) out->data[k] = mt_next(&random) & 1U;
        if (deficient) {
            for (int row = 0; row < out->rows; ++row) out->data[(size_t)row * out->cols] = 0;
            if (out->rows > 1) memcpy(out->data + out->cols, out->data, (size_t)out->cols * sizeof(uint32_t));
            memset(out->data + (size_t)(out->rows - 1) * out->cols, 0, (size_t)out->cols * sizeof(uint32_t));
        }
        snprintf(name, name_size, "%s_%dx%d", deficient ? "deficient" : "random", out->rows, out->cols);
    } else if (number == 534) {
        if (!matrix_create(out, 2051, 5, error)) return 0;
        out->data[2050 * 5 + 4] = 1;
        snprintf(name, name_size, "late_pivot");
    } else {
        if (!matrix_create(out, 5, 1025, error)) return 0;
        snprintf(name, name_size, "zero_wide");
    }
    return 1;
}
