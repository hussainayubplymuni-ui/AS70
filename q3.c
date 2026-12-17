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
int main(int argc, char *argv[])
{
    int N;
    int Num_Threads;
    if (argc != 3) {
        fprintf(stderr, "Usage: %s N Num_Threads\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (!parse_positive_int(argv[1], &N) ||
        !parse_positive_int(argv[2], &Num_Threads)) {
        fprintf(stderr, "N and Num_Threads must be positive integers.\n");
        return EXIT_FAILURE;
    }
    omp_set_num_threads(Num_Threads);
    size_t elements = (size_t)N * (size_t)N;
    float *A = (float *)malloc(elements * sizeof(float));
    float *B = (float *)malloc(elements * sizeof(float));
    float *C = (float *)malloc(elements * sizeof(float));
    if (A == NULL || B == NULL || C == NULL) {
        fprintf(stderr, "Could not allocate matrix memory.\n");
        free(A);
        free(B);
        free(C);
        return EXIT_FAILURE;
    }
    /* fill the   matrices  Before the   timing */
    for (size_t i = 0; i < elements; i++) {
        A[i] = 1.0f;
        B[i] = 1.0f;
        C[i] = 0.0f;
    }