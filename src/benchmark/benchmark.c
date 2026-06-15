/**
 * benchmark.c — Dense matrix multiplication benchmark with OpenMP
 *
 * Paper: "Amdahl na Prática: Avaliação de Sobrecarga de Sincronização
 *         e Eficiência de SMT em Ambientes Virtualizados (WSL2)"
 * Author: Diego Magnata – CESAR School
 *
 * Compile:
 *   gcc -O3 -march=native -fopenmp benchmark.c -o benchmark -lm
 *
 * Usage:
 *   ./benchmark <num_threads> <repetition_index>
 *
 * Output (stdout):
 *   <num_threads>,<repetition_index>,<time_seconds>,<seed>
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>

#define N 1200  /* Matrix dimension: 1200x1200 */

/* Global matrices — heap-allocated */
static double *A, *B, *C;

/**
 * Initialize matrices A and B with pseudo-random values in [0, 10),
 * and zero-fill C.
 *
 * @param seed  Deterministic seed for reproducibility (42 + repetition_index)
 */
static void init_matrices(unsigned int seed) {
    srand(seed);
    for (int i = 0; i < N * N; i++) {
        A[i] = (double)rand() / RAND_MAX * 10.0;
        B[i] = (double)rand() / RAND_MAX * 10.0;
    }
    memset(C, 0, sizeof(double) * N * N);
}

/**
 * Perform dense matrix multiplication C = A * B using OpenMP.
 * The entire timed region is a single parallel-for with static schedule;
 * there is no explicit serial section within the measured window.
 *
 * @param num_threads  Number of OpenMP threads to use
 */
static void multiply(int num_threads) {
    int i, j, k;
    double soma;

    omp_set_num_threads(num_threads);

    #pragma omp parallel for schedule(static) private(j, k, soma)
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            soma = 0.0;
            for (k = 0; k < N; k++) {
                soma += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = soma;
        }
    }
}

/**
 * Get monotonic wall-clock time in seconds.
 */
static double get_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char *argv[]) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <num_threads> <repetition_index>\n", argv[0]);
        return 1;
    }

    int num_threads = atoi(argv[1]);
    int rep_index   = atoi(argv[2]);
    unsigned int seed = 42 + (unsigned int)rep_index;

    if (num_threads < 1 || num_threads > 256) {
        fprintf(stderr, "Error: num_threads must be between 1 and 256\n");
        return 1;
    }

    /* Allocate matrices on the heap */
    A = (double *)malloc(sizeof(double) * N * N);
    B = (double *)malloc(sizeof(double) * N * N);
    C = (double *)malloc(sizeof(double) * N * N);

    if (!A || !B || !C) {
        fprintf(stderr, "Error: failed to allocate matrices (%d x %d)\n", N, N);
        return 1;
    }

    /* Initialize with deterministic seed */
    init_matrices(seed);

    /* Warm-up: 2 un-timed executions to trigger frequency boost */
    for (int w = 0; w < 2; w++) {
        multiply(num_threads);
        memset(C, 0, sizeof(double) * N * N);
    }

    /* Re-initialize C for the measured run */
    memset(C, 0, sizeof(double) * N * N);

    /* Timed execution */
    double t_start = get_time();
    multiply(num_threads);
    double t_end = get_time();

    double elapsed = t_end - t_start;

    /* Output: threads, repetition, time, seed */
    printf("%d,%d,%.6f,%u\n", num_threads, rep_index, elapsed, seed);

    free(A);
    free(B);
    free(C);

    return 0;
}
