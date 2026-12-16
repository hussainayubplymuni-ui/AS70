/*
 * Assessment 2 Question 3
 * multiplies  two     matrices using  threads
 * you    give N and    the number of threads    when you  run it
 */
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <limits.h>
#include <omp.h>
#define MIN_TOTAL_SECONDS 3.0
static void MMM(const float *A, const float *B, float *C, int N)
{
#pragma omp parallel for collapse(2) schedule(static)
    for (int row = 0; row < N; row++) {
        for (int col = 0; col < N; col++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                sum += A[row * N + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }
    }
}
/* checks    the input  is  a      positive number */
static int parse_positive_int(const char *text, int *value)
{
    char *end;
    long result;
    errno = 0;
    result = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' ||
        result <= 0 || result > INT_MAX) {
        return 0;
    }
    *value = (int)result;
    return 1;
}