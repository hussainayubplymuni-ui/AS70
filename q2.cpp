/*
 * COMP1001 Computer Systems - Assessment 2, Question 2 starter code
 *
 * The scalar routines are supplied as reference implementations.
 * Complete q1_vec(), q2_vec() and q3_vec() using SIMD intrinsics.
 * Each vector routine must also process any remaining elements when N is
 * not an exact multiple of the chosen vector width.
 *
 * Example Linux compile command (AVX2 and FMA):
 * g++ -O2 -std=c++11 -mavx2 -mfma q2.cpp -o q2
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>

void q1(const float *A, const float *B, float *C, int N);
void q2(const float *A, const float *B, float *C, int N);
float q3(const float *A, const float *B, int N);

void q1_vec(const float *A, const float *B, float *C, int N);
void q2_vec(const float *A, const float *B, float *C, int N);
float q3_vec(const float *A, const float *B, int N);

static bool close_enough(float x, float y)
{
    const float tolerance = 1.0e-4f;
    const float scale = fmaxf(1.0f, fmaxf(fabsf(x), fabsf(y)));
    return fabsf(x - y) <= tolerance * scale;
}

int main(int argc, char *argv[])
{
    int N = 1003; // Not divisible by common SIMD widths; change to try other sizes.

    if (argc > 1) {
        char *end = NULL;
        long supplied_size = strtol(argv[1], &end, 10);
        if (end == argv[1] || *end != '\0' || supplied_size <= 0 ||
            supplied_size > 10000000) {
            std::fprintf(stderr, "Usage: %s [positive N]\n", argv[0]);
            return EXIT_FAILURE;
        }
        N = static_cast<int>(supplied_size);
    }

    float *A = static_cast<float *>(std::malloc(sizeof(float) * N));
    float *B = static_cast<float *>(std::malloc(sizeof(float) * N));
    float *C_scalar = static_cast<float *>(std::malloc(sizeof(float) * N));
    float *C_vector = static_cast<float *>(std::malloc(sizeof(float) * N));

    if (A == NULL || B == NULL || C_scalar == NULL || C_vector == NULL) {
        std::fprintf(stderr, "Could not allocate arrays.\n");
        std::free(A);
        std::free(B);
        std::free(C_scalar);
        std::free(C_vector);
        return EXIT_FAILURE;
    }

    for (int i = 0; i < N; i++) {
        A[i] = static_cast<float>((i % 97) - 48) * 0.125f;
        B[i] = static_cast<float>((i % 53) - 26) * 0.25f;
    }

    q1(A, B, C_scalar, N);
    q1_vec(A, B, C_vector, N);
    bool q1_ok = true;
    for (int i = 0; i < N; i++) {
        if (!close_enough(C_scalar[i], C_vector[i])) {
            q1_ok = false;
            break;
        }
    }
    std::printf("q1_vec: %s\n", q1_ok ? "PASS" : "CHECK RESULTS");

    q2(A, B, C_scalar, N);
    q2_vec(A, B, C_vector, N);
    bool q2_ok = true;
    for (int i = 0; i < N; i++) {
        if (!close_enough(C_scalar[i], C_vector[i])) {
            q2_ok = false;
            break;
        }
    }
    std::printf("q2_vec: %s\n", q2_ok ? "PASS" : "CHECK RESULTS");

    float scalar_sum = q3(A, B, N);
    float vector_sum = q3_vec(A, B, N);
    std::printf("q3_vec: %s (scalar=%g, vector=%g)\n",
                close_enough(scalar_sum, vector_sum) ? "PASS" : "CHECK RESULTS",
                scalar_sum, vector_sum);

    std::free(A);
    std::free(B);
    std::free(C_scalar);
    std::free(C_vector);
    return EXIT_SUCCESS;
}

/* Scalar reference routines: keep these unchanged for comparison. */
void q1(const float *A, const float *B, float *C, int N)
{
    for (int i = 0; i < N; i++) {
        C[i] = A[i] * 2.0f + B[i];
    }
}

void q2(const float *A, const float *B, float *C, int N)
{
    for (int i = 0; i < N; i++) {
        C[i] = A[i] * 3.0f + B[i] * 2.0f;
    }
}

float q3(const float *A, const float *B, int N)
{
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum = sum + A[i] * B[i];
    }
    return sum;
}

/* Q2A: C[i] = A[i] * 2 + B[i] using AVX.
   8 floats are done at once with a fused multiply-add.
   Any leftover elements are done with a normal loop. */
void q1_vec(const float *A, const float *B, float *C, int N)
{
    __m256 two = _mm256_set1_ps(2.0f);   // 2.0 in all 8 slots
    int i = 0;

    for (; i + 8 <= N; i += 8) {
        __m256 a = _mm256_loadu_ps(&A[i]);
        __m256 b = _mm256_loadu_ps(&B[i]);
        __m256 c = _mm256_fmadd_ps(a, two, b);   // a * 2 + b
        _mm256_storeu_ps(&C[i], c);
    }

    // leftover elements when N is not a multiple of 8
    for (; i < N; i++) {
        C[i] = A[i] * 2.0f + B[i];
    }
}

/* Q2B: C[i] = A[i] * 3 + B[i] * 2 using AVX.
   B * 2 is worked out first, then a fused multiply-add does A * 3 + that.
   Any leftover elements are done with a normal loop. */
void q2_vec(const float *A, const float *B, float *C, int N)
{
    __m256 three = _mm256_set1_ps(3.0f);   // 3.0 in all 8 slots
    __m256 two = _mm256_set1_ps(2.0f);     // 2.0 in all 8 slots
    int i = 0;

    for (; i + 8 <= N; i += 8) {
        __m256 a = _mm256_loadu_ps(&A[i]);
        __m256 b = _mm256_loadu_ps(&B[i]);
        __m256 b2 = _mm256_mul_ps(b, two);         // b * 2
        __m256 c = _mm256_fmadd_ps(a, three, b2);  // a * 3 + b * 2
        _mm256_storeu_ps(&C[i], c);
    }

    // leftover elements when N is not a multiple of 8
    for (; i < N; i++) {
        C[i] = A[i] * 3.0f + B[i] * 2.0f;
    }
}

/* Q2C: sum of A[i] * B[i] using AVX.
   8 products are added into a vector sum at once with a fused multiply-add.
   The 8 parts of the vector sum are then added together into one number,
   and any leftover elements are added with a normal loop. */
float q3_vec(const float *A, const float *B, int N)
{
    __m256 vsum = _mm256_setzero_ps();   // 8 running sums, all start at 0
    int i = 0;

    for (; i + 8 <= N; i += 8) {
        __m256 a = _mm256_loadu_ps(&A[i]);
        __m256 b = _mm256_loadu_ps(&B[i]);
        vsum = _mm256_fmadd_ps(a, b, vsum);   // vsum = a * b + vsum
    }

    // add the 8 parts of vsum together
    __m128 low = _mm256_castps256_ps128(vsum);     // first 4
    __m128 high = _mm256_extractf128_ps(vsum, 1);  // last 4
    __m128 s4 = _mm_add_ps(low, high);             // 4 sums
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));      // 2 sums
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));  // 1 sum
    float sum = _mm_cvtss_f32(s1);

    // leftover elements when N is not a multiple of 8
    for (; i < N; i++) {
        sum = sum + A[i] * B[i];
    }
    return sum;
}
