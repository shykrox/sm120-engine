#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MIB (1024UL * 1024UL)
#define CACHE_LINE 64UL
#define SAMPLES 7

static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t) != 0) {
        perror("clock_gettime");
        exit(1);
    }
    return (double)t.tv_sec + (double)t.tv_nsec * 1.0e-9;
}

static void *checked_alloc(size_t bytes) {
    void *p = aligned_alloc(CACHE_LINE, bytes);
    if (!p) {
        perror("aligned_alloc");
        exit(1);
    }
    return p;
}

static uint64_t random_word(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return *state = x;
}

static void latency(size_t bytes) {
    const uint32_t count = (uint32_t)(bytes / CACHE_LINE);
    const size_t stride = CACHE_LINE / sizeof(uint32_t);
    uint32_t *next = checked_alloc(bytes);
    uint32_t *order = checked_alloc((count * sizeof(*order) + CACHE_LINE - 1) & ~(CACHE_LINE - 1));
    const uint64_t seed = UINT64_C(0x5080135);
    uint64_t rng = seed;
    for (uint32_t i = 0; i < count; ++i) order[i] = i;
    for (uint32_t i = count - 1; i; --i) {
        uint32_t j = (uint32_t)(random_word(&rng) % (i + 1));
        uint32_t swap = order[i];
        order[i] = order[j];
        order[j] = swap;
    }
    for (uint32_t i = 0; i < count; ++i) next[order[i] * stride] = order[(i + 1) % count];
    uint32_t index = order[0];
    for (uint32_t i = 0; i < count; ++i) index = next[index * stride];
    if (index != order[0]) exit(2);
    const uint64_t iterations = count > 1000000 ? count : 1000000;
    for (int repeat = 0; repeat < SAMPLES; ++repeat) {
        double start = now();
        for (uint64_t i = 0; i < iterations; ++i) index = next[index * stride];
        double elapsed = now() - start;
        printf("chase,%zu,1,%d,%" PRIu64 ",%u,%.9g,%.6f,,%" PRIu64 ",%u\n",
               bytes, repeat, iterations, count, elapsed, elapsed * 1.0e9 / iterations, seed, index);
    }
    free(order);
    free(next);
}

static void bandwidth(size_t bytes) {
    unsigned char *src = checked_alloc(bytes);
    unsigned char *dst = checked_alloc(bytes);
    const int iterations = 5;
    int threads = 0;
    double start = 0.0;
    double elapsed[SAMPLES];
    #pragma omp parallel shared(src, dst, start, threads, elapsed)
    {
        const int tid = omp_get_thread_num();
        const int count = omp_get_num_threads();
        const size_t first = ((bytes / CACHE_LINE) * tid / count) * CACHE_LINE;
        const size_t last = ((bytes / CACHE_LINE) * (tid + 1) / count) * CACHE_LINE;
        #pragma omp single
        threads = count;
        memset(src + first, 17 + (tid % 239), last - first);
        memset(dst + first, 0, last - first);
        memcpy(dst + first, src + first, last - first);
        for (int repeat = 0; repeat < SAMPLES; ++repeat) {
            #pragma omp barrier
            #pragma omp single
            start = now();
            for (int step = 0; step < iterations; ++step) memcpy(dst + first, src + first, last - first);
            #pragma omp barrier
            #pragma omp single
            elapsed[repeat] = now() - start;
        }
    }
    if (memcmp(src, dst, bytes) != 0) exit(3);
    for (int repeat = 0; repeat < SAMPLES; ++repeat)
        printf("copy,%zu,%d,%d,%d,1,%.9g,,%.6f,0,1\n", bytes, threads, repeat, iterations,
               elapsed[repeat], 2.0 * bytes * iterations / elapsed[repeat] / 1.0e9);
    free(dst);
    free(src);
}

int main(int argc, char **argv) {
    if (argc != 2 || (strcmp(argv[1], "chase") && strcmp(argv[1], "copy"))) {
        fprintf(stderr, "usage: ram chase|copy\n");
        return 2;
    }
    puts("test,bytes,threads,sample,iterations,warmup_units,seconds,ns_per_access,logical_GBs,seed,check");
    if (strcmp(argv[1], "chase") == 0) {
        const size_t sizes[] = {64 * 1024UL, MIB, 16 * MIB, 64 * MIB, 128 * MIB, 256 * MIB};
        for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); ++i) latency(sizes[i]);
    } else {
        bandwidth(256 * MIB);
    }
    return 0;
}
