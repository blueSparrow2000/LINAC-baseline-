// Generate one test matrix at a time 
#ifndef GF2_TEST_CASES_H
#define GF2_TEST_CASES_H
#include "../matrix.h"
#define GF2_CASE_COUNT 536
int make_test_case(int number, Matrix *out, char *name, size_t name_size, char *error);
#endif
