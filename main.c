#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "matrix.h"
#include "gpu_reduce.h"
#include "tests/cases.h"

static void usage(const char *program) {
    printf("Usage: %s -i input.txt -o output.txt"
           " [--mode rref|ref] [--repeat N] [--check] [-e expected.txt]\n"
           "       %s --self-test\n", program, program);
}

static int compare_float(const void *left, const void *right) {
    float a = *(const float*)left;
    float b = *(const float*)right;
    return (a > b) - (a < b);
}

// Generate one case at a time and validate both REF and RREF on the GPU
static int self_test(char *error) {
    int passed = 0;
    for (int number = 0; number < GF2_CASE_COUNT; ++number) {
        Matrix input = {0, 0, NULL};
        char name[80];
        if (!make_test_case(number, &input, name, sizeof(name), error)) return 0;
        for (int reduced = 0; reduced <= 1; ++reduced) {
            GpuResult result = {{0, 0, NULL}, 0, 0, NULL};
            int ok = gpu_reduce(&input, reduced, 1, &result, error);
            if (ok) ok = verify_result(&input, &result.matrix, result.rank, reduced, error);
            gpu_result_free(&result);
            if (!ok) {
                char detail[GF2_ERROR_SIZE];
                snprintf(detail, sizeof(detail), "%s", error);
                snprintf(error, GF2_ERROR_SIZE, "%.79s %s: %.160s", name, reduced ? "RREF" : "REF", detail);
                matrix_free(&input);
                return 0;
            }
            ++passed;
        }
        matrix_free(&input);
        if (passed % 128 == 0) printf("Verified %d cases\n", passed);
    }
    printf("GPU SELF-TEST PASS: %d mode/case combinations\n", passed);
    return 1;
}

int main(int argc, char **argv) {
    const char *input_path = NULL, *output_path = NULL, *expected_path = NULL;
    int reduced = 1, check = 0, run_self_test = 0, repeat = 5;
    int status = EXIT_FAILURE;
    char error[GF2_ERROR_SIZE] = "Unspecified error";
    char gpu_name[256];
    Matrix input = {0, 0, NULL}, expected = {0, 0, NULL};
    GpuResult result = {{0, 0, NULL}, 0, 0, NULL};

    for (int argument = 1; argument < argc; ++argument) {
        const char *option = argv[argument];
        const char *value;
        if (!strcmp(option, "--help") || !strcmp(option, "-h")) {
            usage(argv[0]);
            return EXIT_SUCCESS;
        }
        if (!strcmp(option, "--check")) { check = 1; continue; }
        if (!strcmp(option, "--self-test")) { run_self_test = 1; continue; }
        if ((strcmp(option, "-i") && strcmp(option, "-o") && strcmp(option, "-e") && strcmp(option, "--mode") && strcmp(option, "--repeat")) || argument + 1 >= argc) {
            snprintf(error, sizeof(error), "Invalid or incomplete option: %s", option);
            goto cleanup;
        }
        value = argv[++argument];
        if (!strcmp(option, "-i")) input_path = value;
        if (!strcmp(option, "-o")) output_path = value;
        if (!strcmp(option, "-e")) expected_path = value;
        if (!strcmp(option, "--mode")) {
            if (strcmp(value, "ref") && strcmp(value, "rref")) {
                snprintf(error, sizeof(error), "Mode must be rref or ref");
                goto cleanup;
            }
            reduced = !strcmp(value, "rref");
        }
        if (!strcmp(option, "--repeat")) {
            uint32_t parsed;
            if (!parse_u32(value, &parsed) || parsed < 1 || parsed > 10000) {
                snprintf(error, sizeof(error), "Repeat must be an integer in 1..10000");
                goto cleanup;
            }
            repeat = (int)parsed;
        }
    }
    if (!run_self_test && (!input_path || !output_path)) {
        usage(argv[0]);
        snprintf(error, sizeof(error), "Both -i and -o are required");
        goto cleanup;
    }
    if (run_self_test && (input_path || output_path || expected_path)) {
        snprintf(error, sizeof(error), "Use --self-test by itself");
        goto cleanup;
    }
    if (!run_self_test && (!strcmp(input_path, output_path) || (expected_path && !strcmp(output_path, expected_path)))) {
        snprintf(error, sizeof(error), "Use a distinct output path");
        goto cleanup;
    }
    if (!gpu_initialize(gpu_name, sizeof(gpu_name), error)) goto cleanup;
    printf("GPU: %s\n", gpu_name);
    if (run_self_test) {
        if (!self_test(error)) goto cleanup;
        status = EXIT_SUCCESS;
        goto cleanup;
    }
    if (!matrix_read(input_path, &input, error)) goto cleanup;
    if (expected_path && !matrix_read(expected_path, &expected, error)) goto cleanup;
    if (!gpu_reduce(&input, reduced, repeat, &result, error)) goto cleanup;
    // CPU verification runs only when requested and never enters the timer.
    if (check) {
        if (!verify_result(&input, &result.matrix, result.rank, reduced, error)) goto cleanup;
        printf("CPU reference + structure + rank: PASS\n");
    }
    if (expected_path) {
        if (!matrix_equal(&result.matrix, &expected, error)) goto cleanup;
        printf("Expected matrix: PASS\n");
    }
    if (!matrix_write(output_path, &result.matrix, error)) goto cleanup;
    {
        double sum = 0;
        float median;
        for (int run = 0; run < repeat; ++run) sum += result.elapsed_ms[run];
        qsort(result.elapsed_ms, (size_t)repeat, sizeof(float), compare_float);
        median = (result.elapsed_ms[(repeat - 1) / 2] + result.elapsed_ms[repeat / 2]) / 2;
        printf("Mode: %s, rank: %d\n", reduced ? "RREF" : "REF", result.rank);
        printf("Warm-up: 1, measured repetitions: %d\n", repeat);
        printf("CUDA event interval ms, median: %.6f, mean: %.6f, min: %.6f\n", median, sum / repeat, result.elapsed_ms[0]);
        // Stable fields for test.sh; reduction, verification, and timing are unchanged.
        printf("RESULT_TSV\t%d\t%d\t%d\t%d\t%.6f\t%.6f\t%.6f\n", input.rows, input.cols, result.rank, repeat, median, sum / repeat, result.elapsed_ms[0]);
    }
    if (check || expected_path) printf("Solution is correct\n");
    status = EXIT_SUCCESS;
cleanup:
    if (status != EXIT_SUCCESS) fprintf(stderr, "Error: %s\n", error);
    gpu_result_free(&result);
    matrix_free(&input);
    matrix_free(&expected);
    return status;
}
