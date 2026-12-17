#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
#include "sha256_walk.cuh"

using u64 = unsigned long long;
constexpr u64 EMPTY = ~0ULL;
constexpr int THREADS = 256;
#ifndef BLOCKS_PER_SM
#define BLOCKS_PER_SM 16
#endif
#ifndef WALK_STEPS_PER_LAUNCH
#define WALK_STEPS_PER_LAUNCH 20000
#endif
#ifndef STOP_ON_INSERT_FAILURE
#define STOP_ON_INSERT_FAILURE 0
#endif
constexpr int STEPS_PER_LAUNCH = WALK_STEPS_PER_LAUNCH;
constexpr int MAX_PROBES = 256;

#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); std::exit(1); \
} } while (0)

struct State { u64 x, start; uint32_t length, restart; };

struct Table { u64 *key, *start; uint32_t *length; u64 mask; };

struct Merge { u64 start1, start2; uint32_t length1, length2; };

struct Answer { u64 a, b; int bits; };

__device__ __forceinline__ u64 mix(u64 x) {

    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void initialize(State *state, u64 base, uint32_t n) {
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < n) state[id] = {base + id, base + id, 0, 1};
}

__global__ void rate_kernel(u64 *sink) {

    u64 x = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < 512; ++i) x = walksha::next(x);
    if (x == EMPTY) *sink = x;
}

__global__ void walk(State *state, Table table, Merge *merges,
                     uint32_t *merge_count, uint32_t merge_capacity,
                     uint32_t *failed, u64 *dp_hits,
                     u64 base, int dbits, uint32_t max_length) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t nthreads = gridDim.x * blockDim.x;
    State s = state[id];
    u64 local_hits = 0;
    for (int step = 0; step < STEPS_PER_LAUNCH; ++step) {
        s.x = walksha::next(s.x);
        ++s.length;
        const bool is_dp = (s.x >> (64 - dbits)) == 0;
        if (is_dp) {
            ++local_hits;
            u64 slot = mix(s.x) & table.mask;
            bool handled = false;
            for (int probe = 0; probe < MAX_PROBES; ++probe) {

                u64 old = atomicCAS(&table.key[slot], EMPTY, s.x);
                if (old == EMPTY) {

                    table.start[slot] = s.start;
                    __threadfence();
                    table.length[slot] = s.length;
                    handled = true;
                    break;
                }
                if (old == s.x) {

                    uint32_t first_length = *(volatile uint32_t *)&table.length[slot];
                    if (first_length != 0) {
                        __threadfence();
                        u64 first_start = *(volatile u64 *)&table.start[slot];
                        uint32_t at = atomicAdd(merge_count, 1u);
                        if (at < merge_capacity)
                            merges[at] = {first_start, s.start, first_length, s.length};
                    }
                    handled = true;
                    break;
                }
                slot = (slot + 1) & table.mask;
            }
            if (!handled) atomicAdd(failed, 1u);
        }

        if (is_dp || s.length >= max_length) {
            s.start = base + id + u64(s.restart++) * nthreads;
            s.x = s.start;
            s.length = 0;
        }
    }
    state[id] = s;
    atomicAdd(dp_hits, local_hits);
}

__global__ void recover(const Merge *merges, Answer *answers, uint32_t count) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    Merge m = merges[id];
    u64 x = m.start1, y = m.start2;
    if (m.length1 < m.length2) {

        u64 tmp = x; x = y; y = tmp;
        uint32_t t = m.length1; m.length1 = m.length2; m.length2 = t;
    }
    for (uint32_t i = 0; i < m.length1 - m.length2; ++i) x = walksha::next(x);
    for (uint32_t i = 0; i <= m.length2; ++i) {
        if (x == y) return;
        u64 nx = walksha::next(x), ny = walksha::next(y);
        if (nx == ny) {

            uint32_t hx[8], hy[8];
            walksha::digest(x, hx); walksha::digest(y, hy);
            answers[id] = {x, y, walksha::common_prefix(hx, hy)};
            return;
        }
        x = nx; y = ny;
    }
}

double seconds_since(std::chrono::steady_clock::time_point start) {

    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

int main(int argc, char **argv) {

    if (argc < 6 || argc > 7) {
        std::fprintf(stderr, "Usage: %s <prefix> <seconds> <base_nonce> <answer_path> <dbits> [table_log2]\n", argv[0]);
        return 1;
    }
    auto process_start = std::chrono::steady_clock::now();
    const char *prefix = argv[1], *answer_path = argv[4];
    const double deadline = std::atof(argv[2]);
    const u64 base = std::strtoull(argv[3], nullptr, 10);
    const int dbits = std::atoi(argv[5]);
    if (deadline <= 0 || dbits < 1 || dbits > 27) {
        std::fprintf(stderr, "seconds must be positive and dbits must be 1..27\n");
        return 1;
    }

    uint32_t words[16]; int nonce_word, nonce_shift;
    if (!walksha::prepare(prefix, words, nonce_word, nonce_shift)) {
        std::fprintf(stderr, "prefix must be at most 47 bytes\n");
        return 1;
    }
    CUDA(cudaSetDevice(0));

    CUDA(cudaMemcpyToSymbol(walksha::base_words, words, sizeof(words)));
    CUDA(cudaMemcpyToSymbol(walksha::nonce_word, &nonce_word, sizeof(int)));
    CUDA(cudaMemcpyToSymbol(walksha::nonce_shift, &nonce_shift, sizeof(int)));
    cudaDeviceProp gpu; CUDA(cudaGetDeviceProperties(&gpu, 0));
    const int blocks = gpu.multiProcessorCount * BLOCKS_PER_SM;
    const uint32_t nthreads = blocks * THREADS;

    u64 *sink; CUDA(cudaMalloc(&sink, sizeof(u64)));
    rate_kernel<<<blocks, THREADS>>>(sink); CUDA(cudaDeviceSynchronize());
    auto calibration_start = std::chrono::steady_clock::now();
    uint64_t calibration_hashes = 0;
    while (seconds_since(calibration_start) < 1.0) {
        rate_kernel<<<blocks, THREADS>>>(sink); CUDA(cudaDeviceSynchronize());
        calibration_hashes += uint64_t(nthreads) * 512;
    }
    const double rate = calibration_hashes / seconds_since(calibration_start);
    CUDA(cudaFree(sink));

    size_t free_bytes, total_bytes; CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    u64 slots = 1024;
    if (argc == 7) {
        const int exponent = std::atoi(argv[6]);
        if (exponent < 10 || exponent > 34) {
            std::fprintf(stderr, "table_log2 must be 10..34\n"); return 1;
        }
        slots = 1ULL << exponent;
    } else {
        const double wanted = rate * deadline / double(1u << dbits) / 0.70;
        while (slots < wanted && slots < (1ULL << 34)) slots <<= 1;

        while (slots > 1024 && double(slots) * 20 > double(free_bytes) * 0.75) slots >>= 1;
    }
    if (double(slots) * 20 > double(free_bytes) * 0.75) {
        std::fprintf(stderr, "requested table leaves too little GPU memory\n"); return 1;
    }

    const double expected_merges = std::pow(rate * deadline, 2) / std::ldexp(1.0, 65);
    uint32_t merge_capacity = 1u << 16;
    while (merge_capacity < 4 * expected_merges && merge_capacity < (1u << 24))
        merge_capacity <<= 1;

    Table table{}; table.mask = slots - 1;

    CUDA(cudaMalloc(&table.key, slots * sizeof(u64)));
    CUDA(cudaMalloc(&table.start, slots * sizeof(u64)));
    CUDA(cudaMalloc(&table.length, slots * sizeof(uint32_t)));

    CUDA(cudaMemset(table.key, 0xff, slots * sizeof(u64)));
    CUDA(cudaMemset(table.length, 0, slots * sizeof(uint32_t)));

    State *state; Merge *merges; Answer *answers;
    uint32_t *merge_count, *failed; u64 *dp_hits;
    CUDA(cudaMalloc(&state, nthreads * sizeof(State)));
    CUDA(cudaMalloc(&merges, merge_capacity * sizeof(Merge)));
    CUDA(cudaMalloc(&merge_count, sizeof(uint32_t)));
    CUDA(cudaMalloc(&failed, sizeof(uint32_t)));
    CUDA(cudaMalloc(&dp_hits, sizeof(u64)));
    CUDA(cudaMemset(merge_count, 0, sizeof(uint32_t)));
    CUDA(cudaMemset(failed, 0, sizeof(uint32_t)));
    CUDA(cudaMemset(dp_hits, 0, sizeof(u64)));
    initialize<<<(nthreads + 255) / 256, 256>>>(state, base, nthreads);
    CUDA(cudaDeviceSynchronize());

    int resident_blocks;
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident_blocks, walk, THREADS, 0));
    std::printf("GPU=%s SMs=%d blocks_per_sm=%d free_vram_bytes=%llu total_vram_bytes=%llu table_slots=%llu table_bytes=%llu estimated_rate=%.3f GH/s\n",
                gpu.name, gpu.multiProcessorCount, BLOCKS_PER_SM,
                u64(free_bytes), u64(total_bytes), slots, slots * 20, rate / 1e9);
    std::printf("predicted_resident_blocks_per_SM=%d theoretical_occupancy=%.1f%%\n",
                resident_blocks, 100.0 * resident_blocks * THREADS / gpu.maxThreadsPerMultiProcessor);
    std::printf("merge_capacity=%u dbits=%d steps_per_launch=%d stop_on_insert_failure=%d\n",
                merge_capacity, dbits, STEPS_PER_LAUNCH, STOP_ON_INSERT_FAILURE);
    std::fflush(stdout);

    const uint32_t max_length = 20u << dbits;
    auto search_start = std::chrono::steady_clock::now();
    uint64_t walk_hashes = 0;
    bool stopped_on_failure = false;
    while (seconds_since(search_start) < deadline) {

        walk<<<blocks, THREADS>>>(state, table, merges, merge_count,
                                  merge_capacity, failed, dp_hits,
                                  base, dbits, max_length);
        CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize());
        walk_hashes += uint64_t(nthreads) * STEPS_PER_LAUNCH;
#if STOP_ON_INSERT_FAILURE
        uint32_t current_failures;
        CUDA(cudaMemcpy(&current_failures, failed, sizeof(current_failures), cudaMemcpyDeviceToHost));
        if (current_failures != 0) { stopped_on_failure = true; break; }
#endif
    }
    const double walk_seconds = seconds_since(search_start);

    uint32_t total_merges, lost; u64 total_dp;
    CUDA(cudaMemcpy(&total_merges, merge_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&lost, failed, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&total_dp, dp_hits, sizeof(u64), cudaMemcpyDeviceToHost));
    const uint32_t recover_count = std::min(total_merges, merge_capacity);
    answers = nullptr;
    if (recover_count) {
        CUDA(cudaMalloc(&answers, recover_count * sizeof(Answer)));
        CUDA(cudaMemset(answers, 0, recover_count * sizeof(Answer)));
        recover<<<(recover_count + 127) / 128, 128>>>(merges, answers, recover_count);
        CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize());
    }
    std::vector<Answer> found(recover_count);
    if (recover_count)
        CUDA(cudaMemcpy(found.data(), answers, recover_count * sizeof(Answer), cudaMemcpyDeviceToHost));
    Answer best{};
    for (const Answer &a : found) if (a.bits > best.bits) best = a;

    std::vector<std::pair<u64, u64>> distinct_pairs;
    for (const Answer &a : found)
        if (a.bits > 0) distinct_pairs.emplace_back(std::min(a.a, a.b), std::max(a.a, a.b));
    std::sort(distinct_pairs.begin(), distinct_pairs.end());
    distinct_pairs.erase(std::unique(distinct_pairs.begin(), distinct_pairs.end()), distinct_pairs.end());
    const double search_seconds = seconds_since(search_start);
    const double process_seconds = seconds_since(process_start);
    std::printf("DP hits=%llu, handled DP hits=%llu (includes repeated endpoints)\n",
                total_dp, total_dp - lost);
    std::printf("DP insert failures=%u, merge buffer overflow=%u\n",
                lost, total_merges - recover_count);
    std::printf("stopped_on_insert_failure=%d\n", int(stopped_on_failure));
    std::printf("merges=%u valid_candidates=%u unique_candidates=%u best=%d bits walk_seconds=%.3f\n",
                total_merges, uint32_t(std::count_if(found.begin(), found.end(),
                [](const Answer &a) { return a.bits > 0; })),
                uint32_t(distinct_pairs.size()), best.bits, walk_seconds);

    std::printf("METRIC hashes=%llu search_seconds=%.6f process_seconds=%.6f\n",
                u64(walk_hashes), search_seconds, process_seconds);
    if (best.bits) {

        std::printf("nonce_a=%llu nonce_b=%llu bits=%d\n", best.a, best.b, best.bits);
        char partial[1024]; std::snprintf(partial, sizeof(partial), "%s_g0.csv", answer_path);
        const char *paths[] = {answer_path, partial};
        for (const char *path : paths) {
            FILE *fp = std::fopen(path, "w");
            if (fp) { std::fprintf(fp, "%llu,%llu,%d\n", best.a, best.b, best.bits); std::fclose(fp); }
        }
    }

    CUDA(cudaFree(answers)); CUDA(cudaFree(dp_hits)); CUDA(cudaFree(failed));
    CUDA(cudaFree(merge_count)); CUDA(cudaFree(merges)); CUDA(cudaFree(state));
    CUDA(cudaFree(table.length)); CUDA(cudaFree(table.start)); CUDA(cudaFree(table.key));
    return 0;
}
