// dp_v3: dp_v2 + three ablation knobs for the paper's rebuttal-level experiments.
//   --ilp K      : K in {1,2,4} independent chains per thread (hashes computed back-to-back
//                  so the compiler can interleave them); in-flight chains become K*threads.
//   --drain 0|1  : at the deadline, stop restarting chains and keep walking the in-flight
//                  chains until each reaches a DP (or the 20*2^d cap); measures drain cost.
//   --route online|batched (shared table only):
//                  online  = GPU-initiated system-scope peer atomics into the owner shard (dp_v2)
//                  batched = remote DPs are appended to per-destination outboxes; after each
//                            launch all GPUs barrier and every owner inserts its inbound batch
//                            with device-scope atomics (bulk-synchronous routing).
// With --ilp 1 --drain 0 --route online the kernel is the same algorithm as dp_v2.
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <utility>
#include <vector>
#include "sha256_walk.cuh"
#ifdef FAST_SHA
#include "sha256_fast.cuh"
#define WALK_NEXT walkfast::next
#else
#define WALK_NEXT walksha::next
#endif

using u64 = unsigned long long;
constexpr u64 EMPTY = ~0ULL;
constexpr int THREADS = 256;
constexpr int MAX_GPUS = 8;
constexpr int STEPS_PER_LAUNCH = 20000;
constexpr int MAX_PROBES = 256;
constexpr uint32_t PENDING_CAPACITY = 1u << 18;
constexpr u64 GPU_BASE_STRIDE = 1ULL << 60;
constexpr uint32_t DONE = 0xffffffffu;

#define CUDA(call) do { cudaError_t error_ = (call); if (error_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error_)); std::exit(1); \
} } while (0)

struct State { u64 x, start; uint32_t length, restart; };
struct Table { u64 *key, *start; uint32_t *length; u64 mask; };
struct Shards { Table table[MAX_GPUS]; int count, shared, log2p, all_remote, batched; };
struct Merge { u64 start1, start2; uint32_t length1, length2; };
struct Pending { u64 slot, start2; uint32_t length2, owner; };
struct Answer { u64 a, b; int bits, cross_gpu; };
struct Route { u64 x, start; uint32_t length, pad; };
struct Outbox { Route *buf[MAX_GPUS]; uint32_t *count[MAX_GPUS]; uint32_t capacity; };

__device__ __forceinline__ u64 mix(u64 x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void initialize(State *state, u64 base, uint32_t n) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < n) state[id] = {base + id, base + id, 0, 1};
}

__global__ void rate_kernel(u64 *sink) {
    u64 x = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < 512; ++i) x = WALK_NEXT(x);
    if (x == EMPTY) *sink = x;
}

__device__ __forceinline__ void publish_length(Table table, u64 slot, uint32_t length, bool sys) {
    if (sys) {
        __threadfence_system();
        cuda::atomic_ref<uint32_t, cuda::thread_scope_system> ready(table.length[slot]);
        ready.store(length, cuda::memory_order_release);
    } else {
        __threadfence();
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ready(table.length[slot]);
        ready.store(length, cuda::memory_order_release);
    }
}

__device__ __forceinline__ uint32_t read_length(Table table, u64 slot, bool sys) {
    if (sys) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_system> ready(table.length[slot]);
        return ready.load(cuda::memory_order_acquire);
    }
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ready(table.length[slot]);
    return ready.load(cuda::memory_order_acquire);
}

__device__ __forceinline__ void push_merge(Merge *merges, uint32_t *count,
                                           uint32_t capacity, Merge merge) {
    const uint32_t at = atomicAdd(count, 1u);
    if (at < capacity) merges[at] = merge;
}

struct Sinks {
    Merge *merges; uint32_t *merge_count; uint32_t merge_capacity;
    Pending *pending; uint32_t *pending_count; uint32_t *failed;
};

// Insert one DP into table `owner`; sys = system-scope atomics (online remote sharing).
__device__ __forceinline__ void insert_dp(const Shards &shards, int owner, bool sys,
                                          u64 x, u64 start, uint32_t length, const Sinks &k) {
    const Table table = shards.table[owner];
    u64 slot = mix(x) & table.mask;
    for (int probe = 0; probe < MAX_PROBES; ++probe) {
        const u64 old = sys ? atomicCAS_system(&table.key[slot], EMPTY, x)
                            : atomicCAS(&table.key[slot], EMPTY, x);
        if (old == EMPTY) {
            table.start[slot] = start;
            publish_length(table, slot, length, sys);
            return;
        }
        if (old == x) {
            const uint32_t first_length = read_length(table, slot, sys);
            if (first_length) {
                push_merge(k.merges, k.merge_count, k.merge_capacity,
                           {table.start[slot], start, first_length, length});
            } else {   // claimer not yet published (may be a lane of this warp): defer
                const uint32_t at = atomicAdd(k.pending_count, 1u);
                if (at < PENDING_CAPACITY) k.pending[at] = {slot, start, length, uint32_t(owner)};
            }
            return;
        }
        slot = (slot + 1) & table.mask;
    }
    atomicAdd(k.failed, 1u);
}

struct WalkArgs {
    State *state; Shards shards; Sinks sinks; Outbox outbox;
    u64 *dp_hits, *remote_hits, *abandoned_steps, *drain_hashes;
    uint32_t *alive, *route_overflow;
    u64 base; int device, dbits, drain;
    uint32_t max_length, steps, active_threads;
};

template <int K>
__global__ void __launch_bounds__(THREADS) walk(WalkArgs a) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= a.active_threads) return;
    const uint32_t nthreads = gridDim.x * blockDim.x;
    const uint32_t nchains = nthreads * K;
    const bool sys = a.shards.shared && !a.shards.batched;
    State s[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        s[j] = a.state[j * nthreads + id];
        if (a.drain && s[j].length == 0) s[j].restart = DONE;   // nothing in flight
    }
    u64 local_hits = 0, local_remote = 0, local_abandoned = 0, local_drain = 0;
    for (uint32_t step = 0; step < a.steps; ++step) {
        if (a.drain) {
            bool any = false;
#pragma unroll
            for (int j = 0; j < K; ++j) any |= s[j].restart != DONE;
            if (!any) break;
        }
        u64 nx[K];
#pragma unroll
        for (int j = 0; j < K; ++j) nx[j] = WALK_NEXT(s[j].x);   // K independent hashes (ILP)
#pragma unroll
        for (int j = 0; j < K; ++j) {
            if (a.drain && s[j].restart == DONE) continue;
            s[j].x = nx[j];
            ++s[j].length;
            if (a.drain) ++local_drain;
            const bool is_dp = (s[j].x >> (64 - a.dbits)) == 0;
            if (is_dp) {
                ++local_hits;
                int owner = a.device;
                if (a.shards.shared && a.shards.count > 1) {
                    const u64 mixed = mix(s[j].x);
                    if (a.shards.all_remote)
                        owner = (a.device + 1 + int((mixed >> 58) % u64(a.shards.count - 1))) % a.shards.count;
                    else owner = int(mixed >> (64 - a.shards.log2p));
                }
                if (owner != a.device) {
                    ++local_remote;
                    if (a.shards.batched) {
                        const uint32_t at = atomicAdd(a.outbox.count[owner], 1u);
                        if (at < a.outbox.capacity)
                            a.outbox.buf[owner][at] = {s[j].x, s[j].start, s[j].length, 0};
                        else atomicAdd(a.route_overflow, 1u);
                    } else {
                        insert_dp(a.shards, owner, sys, s[j].x, s[j].start, s[j].length, a.sinks);
                    }
                } else {
                    insert_dp(a.shards, owner, sys, s[j].x, s[j].start, s[j].length, a.sinks);
                }
            }
            if (!is_dp && s[j].length >= a.max_length) local_abandoned += s[j].length;
            if (is_dp || s[j].length >= a.max_length) {
                if (a.drain) {
                    s[j].length = 0; s[j].restart = DONE;
                } else {
                    const uint32_t c = j * nthreads + id;
                    s[j].start = a.base + c + u64(s[j].restart++) * nchains;
                    s[j].x = s[j].start;
                    s[j].length = 0;
                }
            }
        }
    }
    uint32_t still = 0;
#pragma unroll
    for (int j = 0; j < K; ++j) {
        a.state[j * nthreads + id] = s[j];
        if (a.drain && s[j].restart != DONE) ++still;
    }
    if (local_hits) atomicAdd(a.dp_hits, local_hits);
    if (local_remote) atomicAdd(a.remote_hits, local_remote);
    if (local_abandoned) atomicAdd(a.abandoned_steps, local_abandoned);
    if (local_drain) atomicAdd(a.drain_hashes, local_drain);
    if (still) atomicAdd(a.alive, still);
}

// Batched routing: owner `device` inserts the DPs that GPU `src` routed to it.
__global__ void insert_routes(const Route *in, const uint32_t *count_ptr, uint32_t capacity,
                              Shards shards, int device, Sinks sinks) {
    const uint32_t n = min(*count_ptr, capacity);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const Route r = in[i];
        insert_dp(shards, device, false, r.x, r.start, r.length, sinks);
    }
}

__global__ void resolve_pending(const Pending *pending, uint32_t count, Shards shards,
                                Merge *merges, uint32_t *merge_count,
                                uint32_t *unresolved, uint32_t merge_capacity) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const Pending p = pending[id];
    const Table table = shards.table[p.owner];
    const uint32_t first_length = read_length(table, p.slot, shards.shared);
    if (!first_length) { atomicAdd(unresolved, 1u); return; }
    push_merge(merges, merge_count, merge_capacity,
               {table.start[p.slot], p.start2, first_length, p.length2});
}

__global__ void recover(const Merge *merges, Answer *answers, uint32_t count, u64 base0,
                        unsigned long long *redundant) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    Merge m = merges[id];
    const int cross_gpu = ((m.start1 - base0) >> 60) != ((m.start2 - base0) >> 60);
    u64 x = m.start1, y = m.start2;
    if (m.length1 < m.length2) {
        u64 t = x; x = y; y = t;
        uint32_t n = m.length1; m.length1 = m.length2; m.length2 = n;
    }
    for (uint32_t i = 0; i < m.length1 - m.length2; ++i) x = WALK_NEXT(x);
    for (uint32_t i = 0; i <= m.length2; ++i) {
        if (x == y) return;
        u64 nx = WALK_NEXT(x), ny = WALK_NEXT(y);
        if (nx == ny) {
            // common suffix from the merge point to the DP: points re-visited by the later walk
            atomicAdd(redundant, (unsigned long long)(m.length2 - i));
            uint32_t hx[8], hy[8];
            walksha::digest(x, hx); walksha::digest(y, hy);
            answers[id] = {x, y, walksha::common_prefix(hx, hy), cross_gpu};
            return;
        }
        x = nx; y = ny;
    }
}

// Divergence-free recovery: persistent lanes, one hash per lane per iteration, each lane refills
// itself from a shared counter when its merge is done. Same answers as `recover`.
constexpr uint32_t NO_MERGE = 0xffffffffu;
__global__ void __launch_bounds__(128) recover_refill(const Merge *merges, Answer *answers, uint32_t count,
                                                      u64 base0, unsigned long long *redundant, uint32_t *next) {
    uint32_t id = NO_MERGE, skip = 0, i = 0, len2 = 0;
    u64 x = 0, y = 0, nx = 0; int turn = 0, cross = 0;
    while (true) {
        if (id == NO_MERGE) {
            id = atomicAdd(next, 1u);
            if (id >= count) break;
            const Merge m = merges[id];
            cross = ((m.start1 - base0) >> 60) != ((m.start2 - base0) >> 60);
            x = m.start1; y = m.start2;
            uint32_t l1 = m.length1, l2 = m.length2;
            if (l1 < l2) { const u64 t = x; x = y; y = t; const uint32_t n = l1; l1 = l2; l2 = n; }
            skip = l1 - l2; len2 = l2; i = 0; turn = 0;
            continue;
        }
        const u64 in = (skip || turn == 0) ? x : y;
        const u64 out = WALK_NEXT(in);                 // the only hash in the loop body
        if (skip) { x = out; --skip; continue; }
        if (turn == 0) {
            if (x == y) { id = NO_MERGE; continue; }   // one start lies on the other walk: no pair
            nx = out; turn = 1; continue;
        }
        if (nx == out) {
            atomicAdd(redundant, (unsigned long long)(len2 - i));
            uint32_t hx[8], hy[8];
            walksha::digest(x, hx); walksha::digest(y, hy);
            answers[id] = {x, y, walksha::common_prefix(hx, hy), cross};
            id = NO_MERGE; continue;
        }
        x = nx; y = out; turn = 0;
        if (++i > len2) id = NO_MERGE;
    }
}

struct ByWorkDesc {   // longest-processing-time-first order for the refill kernel
    __host__ __device__ bool operator()(const Merge &a, const Merge &b) const {
        return u64(a.length1) + a.length2 > u64(b.length1) + b.length2;
    }
};

// End-of-run exchange baseline: GPU `mine` scans peer table `other` (read-only over NVSwitch)
// and looks every key up in its own table; a hit is a cross-GPU DP shared by both tables.
__global__ void exchange_join(Table mine, Table other, u64 other_slots, Merge *merges,
                              uint32_t *merge_count, uint32_t merge_capacity) {
    for (u64 i = blockIdx.x * u64(blockDim.x) + threadIdx.x; i < other_slots; i += u64(gridDim.x) * blockDim.x) {
        const u64 key = other.key[i];
        if (key == EMPTY) continue;
        u64 slot = mix(key) & mine.mask;
        for (int probe = 0; probe < MAX_PROBES; ++probe) {
            const u64 k = mine.key[slot];
            if (k == EMPTY) break;
            if (k == key) {
                push_merge(merges, merge_count, merge_capacity,
                           {mine.start[slot], other.start[i], mine.length[slot], other.length[i]});
                break;
            }
            slot = (slot + 1) & mine.mask;
        }
    }
}

struct ByMaxLength {
    __host__ __device__ bool operator()(const Merge &a, const Merge &b) const {
        const uint32_t ma = a.length1 > a.length2 ? a.length1 : a.length2;
        const uint32_t mb = b.length1 > b.length2 ? b.length1 : b.length2;
        return ma < mb;
    }
};

enum class StopMode { wall, total, per_gpu };
struct Config {
    std::string prefix, output, table_mode, route = "online", recover = "old";
    int gpus = 0, dbits = 0, table_log2 = 0, blocks_per_sm = 16, merge_log2 = 20;
    int all_remote = 0, calibrate = 1, ilp = 1, drain = 0, route_log2 = 22, sort_recover = 0;
    u64 base = 0, hashes = 0;
    double seconds = 0;
    StopMode stop = StopMode::wall;
    int stop_count = 0;
};

[[noreturn]] void usage(const char *program) {
    std::fprintf(stderr,
        "Usage: %s --prefix PP2026 --dbits 8 --gpus 1|2|4|8 --table independent|shared|exchange [--sort-recover 0|1] [--recover old|refill|both] "
        "[--blocks-per-sm 16] [--merge-log2 20] [--all-remote 0|1] [--calibrate 1|0] "
        "[--ilp 1|2|4] [--drain 0|1] [--route online|batched] [--route-log2 22] "
        "--table-log2 TOTAL_LOG2 --base-nonce N --output PATH "
        "(--seconds-wall S | --hashes-total N | --hashes-per-gpu N)\n", program);
    std::exit(2);
}

Config parse(int argc, char **argv) {
    Config cfg;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) usage(argv[0]);
        const std::string flag = argv[i];
        const char *value = argv[i + 1];
        if (flag == "--prefix") cfg.prefix = value;
        else if (flag == "--output") cfg.output = value;
        else if (flag == "--table") cfg.table_mode = value;
        else if (flag == "--route") cfg.route = value;
        else if (flag == "--gpus") cfg.gpus = std::atoi(value);
        else if (flag == "--dbits") cfg.dbits = std::atoi(value);
        else if (flag == "--table-log2") cfg.table_log2 = std::atoi(value);
        else if (flag == "--base-nonce") cfg.base = std::strtoull(value, nullptr, 10);
        else if (flag == "--blocks-per-sm") cfg.blocks_per_sm = std::atoi(value);
        else if (flag == "--merge-log2") cfg.merge_log2 = std::atoi(value);
        else if (flag == "--route-log2") cfg.route_log2 = std::atoi(value);
        else if (flag == "--all-remote") cfg.all_remote = std::atoi(value);
        else if (flag == "--calibrate") cfg.calibrate = std::atoi(value);
        else if (flag == "--ilp") cfg.ilp = std::atoi(value);
        else if (flag == "--drain") cfg.drain = std::atoi(value);
        else if (flag == "--sort-recover") cfg.sort_recover = std::atoi(value);
        else if (flag == "--recover") cfg.recover = value;
        else if (flag == "--seconds-wall") {
            cfg.stop = StopMode::wall; cfg.seconds = std::atof(value); ++cfg.stop_count;
        } else if (flag == "--hashes-total") {
            cfg.stop = StopMode::total; cfg.hashes = std::strtoull(value, nullptr, 10); ++cfg.stop_count;
        } else if (flag == "--hashes-per-gpu") {
            cfg.stop = StopMode::per_gpu; cfg.hashes = std::strtoull(value, nullptr, 10); ++cfg.stop_count;
        } else usage(argv[0]);
    }
    if (cfg.prefix.empty() || cfg.output.empty() ||
        (cfg.table_mode != "independent" && cfg.table_mode != "shared" && cfg.table_mode != "exchange") ||
        (cfg.table_mode == "exchange" && cfg.gpus < 2) ||
        (cfg.recover != "old" && cfg.recover != "refill" && cfg.recover != "both") || (cfg.sort_recover != 0 && cfg.sort_recover != 1) ||
        (cfg.route != "online" && cfg.route != "batched") ||
        (cfg.route == "batched" && (cfg.table_mode != "shared" || cfg.gpus < 2)) ||
        (cfg.gpus != 1 && cfg.gpus != 2 && cfg.gpus != 4 && cfg.gpus != 8) ||
        (cfg.ilp != 1 && cfg.ilp != 2 && cfg.ilp != 4) || (cfg.drain != 0 && cfg.drain != 1) ||
        cfg.dbits < 1 || cfg.dbits > 27 ||
        cfg.table_log2 < 13 || cfg.table_log2 > 36 || cfg.route_log2 < 16 || cfg.route_log2 > 28 ||
        cfg.blocks_per_sm < 1 || cfg.blocks_per_sm > 64 || cfg.merge_log2 < 10 || cfg.merge_log2 > 29 ||
        (cfg.all_remote && (cfg.gpus < 2 || cfg.table_mode != "shared")) ||
        cfg.stop_count != 1 || (cfg.stop == StopMode::wall ? cfg.seconds <= 0 : cfg.hashes == 0) ||
        cfg.base > EMPTY - GPU_BASE_STRIDE * u64(cfg.gpus - 1)) usage(argv[0]);
    return cfg;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

struct Barrier {
    std::mutex m; std::condition_variable cv; int n = 0, count = 0; long gen = 0;
    void wait() {
        std::unique_lock<std::mutex> lock(m);
        const long g = gen;
        if (++count == n) { count = 0; ++gen; cv.notify_all(); }
        else cv.wait(lock, [&] { return gen != g; });
    }
};

struct DeviceRun {
    int id = 0, blocks = 0;
    uint32_t nthreads = 0, nchains = 0, merges_count = 0, pending_count_value = 0;
    uint32_t failed_count = 0, unresolved_count = 0, merge_capacity = 0, route_overflow_count = 0;
    u64 base = 0, hashes = 0, dp_hits_count = 0, remote_hits_count = 0, rounds = 0;
    u64 abandoned_count = 0, inflight_chains = 0, inflight_steps = 0, drain_count = 0;
    u64 table_bytes = 0, free_bytes = 0;
    int resident = 0, sms = 0; std::string name;
    double calibration_gh_s = 0, walk_seconds = 0, drain_seconds = 0, route_seconds = 0;
    State *state = nullptr;
    Merge *merges = nullptr;
    Pending *pending = nullptr;
    uint32_t *merge_count = nullptr, *pending_count = nullptr;
    uint32_t *failed = nullptr, *unresolved = nullptr, *alive = nullptr, *route_overflow = nullptr;
    u64 *dp_hits = nullptr, *remote_hits = nullptr, *abandoned = nullptr, *drain_hashes = nullptr;
    Route *outbox[MAX_GPUS] = {};          // outbox[dest] lives on this GPU
    uint32_t *outbox_count = nullptr;      // MAX_GPUS counters on this GPU
    Answer *answers = nullptr;
    std::vector<Answer> found;
    Answer best{};
    uint32_t recover_count = 0;
    unsigned long long *redundant = nullptr; u64 redundant_steps = 0, exchange_merges = 0;
    uint32_t *next = nullptr; std::vector<Answer> found_old; u64 redundant_old = 0; int ab_match = -1;
};

void set_prefix_on_device(int device, const uint32_t words[16], int word, int shift) {
    CUDA(cudaSetDevice(device));
    CUDA(cudaMemcpyToSymbol(walksha::base_words, words, 16 * sizeof(uint32_t)));
    CUDA(cudaMemcpyToSymbol(walksha::nonce_word, &word, sizeof(word)));
    CUDA(cudaMemcpyToSymbol(walksha::nonce_shift, &shift, sizeof(shift)));
}

double calibrate(DeviceRun &run) {
    CUDA(cudaSetDevice(run.id));
    u64 *sink;
    CUDA(cudaMalloc(&sink, sizeof(u64)));
    rate_kernel<<<run.blocks, THREADS>>>(sink);
    CUDA(cudaDeviceSynchronize());
    auto start = std::chrono::steady_clock::now();
    u64 count = 0;
    while (seconds_since(start) < 1.0) {
        rate_kernel<<<run.blocks, THREADS>>>(sink);
        CUDA(cudaDeviceSynchronize());
        count += u64(run.nthreads) * 512;
    }
    const double gh_s = count / seconds_since(start) / 1e9;
    CUDA(cudaFree(sink));
    return gh_s;
}

void allocate_table(Table &table, u64 slots) {
    table.mask = slots - 1;
    CUDA(cudaMalloc(&table.key, slots * sizeof(u64)));
    CUDA(cudaMalloc(&table.start, slots * sizeof(u64)));
    CUDA(cudaMalloc(&table.length, slots * sizeof(uint32_t)));
    CUDA(cudaMemset(table.key, 0xff, slots * sizeof(u64)));
    CUDA(cudaMemset(table.length, 0, slots * sizeof(uint32_t)));
}

template <typename T> T *zalloc(size_t n = 1) {
    T *p; CUDA(cudaMalloc(&p, n * sizeof(T))); CUDA(cudaMemset(p, 0, n * sizeof(T))); return p;
}

void allocate_run(DeviceRun &run, const Config &cfg, bool batched) {
    CUDA(cudaMalloc(&run.state, u64(run.nchains) * sizeof(State)));
    CUDA(cudaMalloc(&run.merges, u64(run.merge_capacity) * sizeof(Merge)));
    CUDA(cudaMalloc(&run.pending, PENDING_CAPACITY * sizeof(Pending)));
    run.merge_count = zalloc<uint32_t>(); run.pending_count = zalloc<uint32_t>();
    run.failed = zalloc<uint32_t>(); run.unresolved = zalloc<uint32_t>();
    run.alive = zalloc<uint32_t>(); run.route_overflow = zalloc<uint32_t>();
    run.dp_hits = zalloc<u64>(); run.remote_hits = zalloc<u64>();
    run.abandoned = zalloc<u64>(); run.drain_hashes = zalloc<u64>();
    run.outbox_count = zalloc<uint32_t>(MAX_GPUS);
    run.redundant = zalloc<unsigned long long>(); run.next = zalloc<uint32_t>();
    if (batched)
        for (int d = 0; d < cfg.gpus; ++d) if (d != run.id)
            CUDA(cudaMalloc(&run.outbox[d], (u64(1) << cfg.route_log2) * sizeof(Route)));
    initialize<<<(run.nchains + THREADS - 1) / THREADS, THREADS>>>(run.state, run.base, run.nchains);
    CUDA(cudaDeviceSynchronize());
}

WalkArgs make_args(DeviceRun &run, const Shards &shards, const Config &cfg, int drain,
                   uint32_t steps, uint32_t active) {
    WalkArgs a{};
    a.state = run.state; a.shards = shards;
    a.sinks = {run.merges, run.merge_count, run.merge_capacity, run.pending, run.pending_count, run.failed};
    for (int d = 0; d < MAX_GPUS; ++d) { a.outbox.buf[d] = run.outbox[d]; a.outbox.count[d] = run.outbox_count + d; }
    a.outbox.capacity = 1u << cfg.route_log2;
    a.dp_hits = run.dp_hits; a.remote_hits = run.remote_hits; a.abandoned_steps = run.abandoned;
    a.drain_hashes = run.drain_hashes; a.alive = run.alive; a.route_overflow = run.route_overflow;
    a.base = run.base; a.device = run.id; a.dbits = cfg.dbits; a.drain = drain;
    a.max_length = 20u << cfg.dbits; a.steps = steps; a.active_threads = active;
    return a;
}

void launch_walk(DeviceRun &run, const WalkArgs &a, int ilp) {
    if (ilp == 1) walk<1><<<run.blocks, THREADS>>>(a);
    else if (ilp == 2) walk<2><<<run.blocks, THREADS>>>(a);
    else walk<4><<<run.blocks, THREADS>>>(a);
    CUDA(cudaGetLastError());
}

struct Shared {
    Barrier barrier; std::vector<char> done; DeviceRun *runs = nullptr;
};

void do_walk(DeviceRun &run, Shards shards, const Config &cfg,
             const std::chrono::steady_clock::time_point &start,
             std::atomic<int> &ready, std::atomic<bool> &go, Shared &sh) {
    CUDA(cudaSetDevice(run.id));
    const u64 per_launch = u64(run.nchains);   // hashes per step across the grid
    const u64 target = cfg.stop == StopMode::total
        ? cfg.hashes / cfg.gpus + (run.id == 0 ? cfg.hashes % cfg.gpus : 0)
        : cfg.hashes;
    // batched routing: bound the per-launch batch so outboxes never overflow on average
    uint32_t max_steps = STEPS_PER_LAUNCH;
    if (shards.batched) {
        const double dps_per_step_per_dest = double(per_launch) / std::ldexp(1.0, cfg.dbits) /
                                             (cfg.all_remote ? (cfg.gpus - 1) : cfg.gpus);
        const double cap = 0.5 * double(1u << cfg.route_log2);
        max_steps = uint32_t(std::max(1.0, std::min<double>(STEPS_PER_LAUNCH, cap / dps_per_step_per_dest)));
    }
    ready.fetch_add(1, std::memory_order_release);
    while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
    auto keep_going = [&] {
        return cfg.stop == StopMode::wall ? seconds_since(start) < cfg.seconds : run.hashes < target;
    };
    while (true) {
        const bool mine = keep_going();
        if (mine) {
            const u64 remaining = cfg.stop == StopMode::wall ? ~0ULL : target - run.hashes;
            u64 steps = std::min<u64>(max_steps, std::max<u64>(1, remaining / per_launch));
            uint32_t active = run.nthreads;
            if (cfg.stop != StopMode::wall && remaining < per_launch) {   // final partial step
                steps = 1; active = uint32_t(std::max<u64>(1, remaining / cfg.ilp));
            }
            launch_walk(run, make_args(run, shards, cfg, 0, uint32_t(steps), active), cfg.ilp);
            CUDA(cudaDeviceSynchronize());
            run.hashes += steps * u64(active) * cfg.ilp;
        }
        if (!shards.batched) { if (!mine) break; continue; }
        // ---- bulk-synchronous routing round ----
        sh.done[run.id] = !mine;
        sh.barrier.wait();                                  // all outboxes for this round complete
        const auto r0 = std::chrono::steady_clock::now();
        const auto sinks = Sinks{run.merges, run.merge_count, run.merge_capacity,
                                 run.pending, run.pending_count, run.failed};
        for (int src = 0; src < cfg.gpus; ++src) if (src != run.id) {
            const DeviceRun &s = sh.runs[src];
            insert_routes<<<run.sms * 4, THREADS>>>(s.outbox[run.id], s.outbox_count + run.id,
                                                    1u << cfg.route_log2, shards, run.id, sinks);
            CUDA(cudaGetLastError());
        }
        CUDA(cudaDeviceSynchronize());
        sh.barrier.wait();                                  // everyone has read my outboxes
        CUDA(cudaMemset(run.outbox_count, 0, MAX_GPUS * sizeof(uint32_t)));
        CUDA(cudaDeviceSynchronize());
        run.route_seconds += seconds_since(r0);
        ++run.rounds;
        bool all_done = true;
        for (int g = 0; g < cfg.gpus; ++g) all_done &= bool(sh.done[g]);
        sh.barrier.wait();                                  // flags read before next round
        if (all_done) break;
    }
    run.walk_seconds = seconds_since(start);
    if (cfg.drain) {   // finish every in-flight chain (no restarts), measure its cost
        const auto d0 = std::chrono::steady_clock::now();
        while (true) {
            CUDA(cudaMemset(run.alive, 0, sizeof(uint32_t)));
            launch_walk(run, make_args(run, shards, cfg, 1, STEPS_PER_LAUNCH, run.nthreads), cfg.ilp);
            CUDA(cudaDeviceSynchronize());
            uint32_t alive = 0;
            CUDA(cudaMemcpy(&alive, run.alive, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (!alive) break;
        }
        run.drain_seconds = seconds_since(d0);
    }
}

void launch_resolve(DeviceRun &run, Shards shards) {
    CUDA(cudaSetDevice(run.id));
    CUDA(cudaMemcpy(&run.pending_count_value, run.pending_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    const uint32_t count = std::min(run.pending_count_value, PENDING_CAPACITY);
    if (count) {
        resolve_pending<<<(count + 127) / 128, 128>>>(run.pending, count, shards, run.merges,
                                                      run.merge_count, run.unresolved, run.merge_capacity);
        CUDA(cudaGetLastError());
    }
}

void launch_recover(DeviceRun &run, u64 base0, int sort_recover) {
    CUDA(cudaSetDevice(run.id));
    CUDA(cudaMemcpy(&run.merges_count, run.merge_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&run.failed_count, run.failed, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&run.unresolved_count, run.unresolved, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&run.route_overflow_count, run.route_overflow, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&run.dp_hits_count, run.dp_hits, sizeof(u64), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&run.remote_hits_count, run.remote_hits, sizeof(u64), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&run.abandoned_count, run.abandoned, sizeof(u64), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&run.drain_count, run.drain_hashes, sizeof(u64), cudaMemcpyDeviceToHost));
    {
        std::vector<State> st(run.nchains);
        CUDA(cudaMemcpy(st.data(), run.state, u64(run.nchains) * sizeof(State), cudaMemcpyDeviceToHost));
        for (const State &x : st) if (x.length) { ++run.inflight_chains; run.inflight_steps += x.length; }
    }
    run.recover_count = std::min(run.merges_count, run.merge_capacity);
    if (!run.recover_count) return;
    CUDA(cudaMalloc(&run.answers, u64(run.recover_count) * sizeof(Answer)));
    CUDA(cudaMemset(run.answers, 0, u64(run.recover_count) * sizeof(Answer)));
    if (sort_recover)   // group merges of similar length into the same warps (less divergence)
        thrust::sort(thrust::device, run.merges, run.merges + run.recover_count, ByMaxLength());
}

void start_recover_kernel(DeviceRun &run, u64 base0, bool refill) {
    CUDA(cudaSetDevice(run.id));
    if (!run.recover_count) return;
    if (!refill) {
        recover<<<(run.recover_count + 127) / 128, 128>>>(run.merges, run.answers, run.recover_count, base0,
                                                           run.redundant);
    } else {
        thrust::sort(thrust::device, run.merges, run.merges + run.recover_count, ByWorkDesc());
        CUDA(cudaMemset(run.next, 0, sizeof(uint32_t)));
        int per_sm = 0;
        CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, recover_refill, 128, 0));
        const uint32_t blocks = uint32_t(std::max(1, per_sm)) * run.sms;
        recover_refill<<<blocks, 128>>>(run.merges, run.answers, run.recover_count, base0, run.redundant, run.next);
    }
    CUDA(cudaGetLastError());
}

void reset_answers(DeviceRun &run) {
    CUDA(cudaSetDevice(run.id));
    if (run.recover_count) CUDA(cudaMemset(run.answers, 0, u64(run.recover_count) * sizeof(Answer)));
    CUDA(cudaMemset(run.redundant, 0, sizeof(unsigned long long)));
    run.best = Answer{};
}

void collect_recover(DeviceRun &run) {
    CUDA(cudaSetDevice(run.id));
    CUDA(cudaDeviceSynchronize());
    run.found.resize(run.recover_count);
    if (run.recover_count)
        CUDA(cudaMemcpy(run.found.data(), run.answers, u64(run.recover_count) * sizeof(Answer),
                        cudaMemcpyDeviceToHost));
    for (const Answer &answer : run.found)
        if (answer.bits > run.best.bits) run.best = answer;
    unsigned long long red = 0;
    CUDA(cudaMemcpy(&red, run.redundant, sizeof(red), cudaMemcpyDeviceToHost));
    run.redundant_steps = red;
}

void write_answer(const std::string &path, Answer answer) {
    FILE *file = std::fopen(path.c_str(), "w");
    if (!file) { std::perror(path.c_str()); std::exit(1); }
    if (answer.bits > 0) std::fprintf(file, "%llu,%llu,%d\n", answer.a, answer.b, answer.bits);
    std::fclose(file);
}

void require_peer_access(int p, bool need_atomics) {
    for (int from = 0; from < p; ++from) for (int to = 0; to < p; ++to) if (from != to) {
        int access = 0, native = 0;
        CUDA(cudaDeviceCanAccessPeer(&access, from, to));
        if (access) CUDA(cudaDeviceGetP2PAttribute(&native, cudaDevP2PAttrNativeAtomicSupported, from, to));
        if (!access || (need_atomics && !native)) {
            std::fprintf(stderr, "peer %d->%d access=%d native_atomic=%d\n", from, to, access, native);
            std::exit(3);
        }
    }
    for (int from = 0; from < p; ++from) {
        CUDA(cudaSetDevice(from));
        for (int to = 0; to < p; ++to) if (from != to) CUDA(cudaDeviceEnablePeerAccess(to, 0));
    }
    std::printf("peer_access_pairs=%d native_atomics=%s\n", p * (p - 1), need_atomics ? "all" : "not_needed");
}

int main(int argc, char **argv) {
    const auto process_start = std::chrono::steady_clock::now();
    const Config cfg = parse(argc, argv);
    uint32_t words[16]; int nonce_word = 0, nonce_shift = 0;
    if (!walksha::prepare(cfg.prefix.c_str(), words, nonce_word, nonce_shift)) {
        std::fprintf(stderr, "prefix must be at most 47 bytes\n"); return 2;
    }
#ifdef FAST_CONST_PREFIX
    if (cfg.prefix != "PP2026") { std::fprintf(stderr, "binary built for prefix PP2026 only\n"); return 2; }
#elif defined(FAST_SHA)
    if (nonce_word != FAST_NONCE_WORD || nonce_shift != FAST_NONCE_SHIFT) {
        std::fprintf(stderr, "binary built for nonce word %d shift %d\n", FAST_NONCE_WORD, FAST_NONCE_SHIFT); return 2; }
#endif
    int visible = 0; CUDA(cudaGetDeviceCount(&visible));
    if (visible < cfg.gpus) { std::fprintf(stderr, "requested %d GPUs; only %d visible\n", cfg.gpus, visible); return 2; }
    const bool shared = cfg.table_mode == "shared" && cfg.gpus > 1;
    const bool batched = shared && cfg.route == "batched";
    int log2p = 0; while ((1 << log2p) < cfg.gpus) ++log2p;

    static DeviceRun runs[MAX_GPUS];
    Shards shards{};
    shards.count = cfg.gpus; shards.shared = shared; shards.log2p = log2p;
    shards.all_remote = cfg.all_remote; shards.batched = batched;
    const u64 total_slots = 1ULL << cfg.table_log2;
    const u64 slots_per_gpu = total_slots / cfg.gpus;
    std::printf("mode=%s route=%s gpus=%d dbits=%d table_slots_total=%llu slots_per_gpu=%llu "
                "steps_per_launch=%d blocks_per_sm=%d merge_capacity=%u all_remote=%d ilp=%d drain=%d\n",
                cfg.table_mode.c_str(), cfg.route.c_str(), cfg.gpus, cfg.dbits, total_slots, slots_per_gpu,
                STEPS_PER_LAUNCH, cfg.blocks_per_sm, 1u << cfg.merge_log2, cfg.all_remote, cfg.ilp, cfg.drain);
    std::vector<std::thread> setup;
    std::atomic<int> setup_error{0};
    for (int g = 0; g < cfg.gpus; ++g) setup.emplace_back([&, g] {
        DeviceRun &run = runs[g];
        run.id = g;
        run.base = cfg.base + u64(g) * GPU_BASE_STRIDE;
        run.merge_capacity = 1u << cfg.merge_log2;
        set_prefix_on_device(g, words, nonce_word, nonce_shift);
        cudaDeviceProp prop; CUDA(cudaGetDeviceProperties(&prop, g));
        run.name = prop.name; run.sms = prop.multiProcessorCount;
        run.blocks = prop.multiProcessorCount * cfg.blocks_per_sm;
        run.nthreads = uint32_t(run.blocks) * THREADS;
        run.nchains = run.nthreads * cfg.ilp;
        run.calibration_gh_s = cfg.calibrate ? calibrate(run) : 0.0;
        size_t free_bytes = 0, total_bytes = 0;
        CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
        run.free_bytes = free_bytes;
        run.table_bytes = slots_per_gpu * 20;
        const double extra = double(run.merge_capacity) * sizeof(Merge) * 2.0 +
                             (batched ? double(cfg.gpus) * sizeof(Route) * double(1u << cfg.route_log2) : 0.0);
        if (double(run.table_bytes) + extra > double(free_bytes) * 0.92) { setup_error = g + 1; return; }
        allocate_table(shards.table[g], slots_per_gpu);
        allocate_run(run, cfg, batched);
        if (cfg.ilp == 1) CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&run.resident, walk<1>, THREADS, 0));
        else if (cfg.ilp == 2) CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&run.resident, walk<2>, THREADS, 0));
        else CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&run.resident, walk<4>, THREADS, 0));
    });
    for (auto &t : setup) t.join();
    if (setup_error) { std::fprintf(stderr, "GPU %d: table/queues do not fit in free VRAM\n", setup_error - 1); return 2; }
    const bool exchange = cfg.table_mode == "exchange";
    if (shared) require_peer_access(cfg.gpus, !batched);
    if (exchange) require_peer_access(cfg.gpus, false);
    for (int g = 0; g < cfg.gpus; ++g) {
        const DeviceRun &run = runs[g];
        std::printf("GPU=%d name=%s SMs=%d blocks=%d threads=%u chains=%u predicted_resident_blocks_per_SM=%d "
                    "free_vram_bytes=%llu table_bytes=%llu sha_only_calibration_gh_s=%.3f base_nonce=%llu\n",
                    g, run.name.c_str(), run.sms, run.blocks, run.nthreads, run.nchains, run.resident,
                    run.free_bytes, run.table_bytes, run.calibration_gh_s, run.base);
    }
    std::fflush(stdout);
    const double setup_seconds = seconds_since(process_start);

    Shared sh; sh.barrier.n = cfg.gpus; sh.done.assign(cfg.gpus, 0); sh.runs = runs;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::chrono::steady_clock::time_point walk_start;
    std::vector<std::thread> workers;
    for (int g = 0; g < cfg.gpus; ++g)
        workers.emplace_back(do_walk, std::ref(runs[g]), shards, std::cref(cfg),
                             std::cref(walk_start), std::ref(ready), std::ref(go), std::ref(sh));
    while (ready.load(std::memory_order_acquire) < cfg.gpus) std::this_thread::yield();
    walk_start = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    for (auto &worker : workers) worker.join();
    const double walk_wall_seconds = seconds_since(walk_start);   // includes drain if enabled
    double walk_only = 0, drain_max = 0, route_max = 0;
    for (int g = 0; g < cfg.gpus; ++g) {
        walk_only = std::max(walk_only, runs[g].walk_seconds);
        drain_max = std::max(drain_max, runs[g].drain_seconds);
        route_max = std::max(route_max, runs[g].route_seconds);
    }

    for (int g = 0; g < cfg.gpus; ++g) launch_resolve(runs[g], shards);
    for (int g = 0; g < cfg.gpus; ++g) { CUDA(cudaSetDevice(g)); CUDA(cudaDeviceSynchronize()); }
    double exchange_seconds = 0;
    if (exchange) {   // pair (g, h) is joined once, on GPU g, for h = g+1..g+p/2 (mod p; ties to g<h)
        const auto x0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> before(cfg.gpus);
        for (int g = 0; g < cfg.gpus; ++g) {
            CUDA(cudaSetDevice(g));
            CUDA(cudaMemcpy(&before[g], runs[g].merge_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (int j = 1; j <= cfg.gpus / 2; ++j) {
                const int h = (g + j) % cfg.gpus;
                if (2 * j == cfg.gpus && h < g) continue;
                exchange_join<<<runs[g].sms * 8, THREADS>>>(shards.table[g], shards.table[h], slots_per_gpu,
                                                            runs[g].merges, runs[g].merge_count, runs[g].merge_capacity);
                CUDA(cudaGetLastError());
            }
        }
        for (int g = 0; g < cfg.gpus; ++g) {
            CUDA(cudaSetDevice(g)); CUDA(cudaDeviceSynchronize());
            uint32_t after = 0;
            CUDA(cudaMemcpy(&after, runs[g].merge_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            runs[g].exchange_merges = after - before[g];
        }
        exchange_seconds = seconds_since(x0);
    }
    for (int g = 0; g < cfg.gpus; ++g) launch_recover(runs[g], cfg.base, cfg.sort_recover);
    double recover_old_seconds = 0, recover_new_seconds = 0;
    int ab_match = -1;
    if (cfg.recover != "refill") {
        const auto t0 = std::chrono::steady_clock::now();
        for (int g = 0; g < cfg.gpus; ++g) start_recover_kernel(runs[g], cfg.base, false);
        for (int g = 0; g < cfg.gpus; ++g) collect_recover(runs[g]);
        recover_old_seconds = seconds_since(t0);
    }
    if (cfg.recover == "both")
        for (int g = 0; g < cfg.gpus; ++g) {
            runs[g].found_old = runs[g].found; runs[g].redundant_old = runs[g].redundant_steps; reset_answers(runs[g]);
        }
    if (cfg.recover != "old") {
        const auto t0 = std::chrono::steady_clock::now();
        for (int g = 0; g < cfg.gpus; ++g) start_recover_kernel(runs[g], cfg.base, true);
        for (int g = 0; g < cfg.gpus; ++g) collect_recover(runs[g]);
        recover_new_seconds = seconds_since(t0);
    }
    if (cfg.recover == "both") {   // the two kernels must return the same answer multiset
        ab_match = 1;
        auto norm = [](const std::vector<Answer> &v) {
            std::vector<std::tuple<u64, u64, int, int>> o;
            for (const Answer &a : v) if (a.bits > 0) o.emplace_back(std::min(a.a, a.b), std::max(a.a, a.b), a.bits, a.cross_gpu);
            std::sort(o.begin(), o.end()); return o;
        };
        for (int g = 0; g < cfg.gpus; ++g)
            if (norm(runs[g].found_old) != norm(runs[g].found) || runs[g].redundant_old != runs[g].redundant_steps) ab_match = 0;
    }
    const double search_seconds = seconds_since(walk_start);
    const double recover_seconds = search_seconds - walk_wall_seconds;

    Answer best{};
    std::vector<std::pair<u64, u64>> distinct_pairs;
    u64 total_hashes = 0, total_dp_hits = 0, total_remote_hits = 0, total_drain = 0, total_rounds = 0;
    u64 total_abandoned = 0, total_inflight_chains = 0, total_inflight_steps = 0, total_chains = 0;
    u64 total_merges = 0, total_valid = 0, total_cross_valid = 0, total_redundant = 0, total_exchange = 0;
    int cross_best_bits = 0;
    uint32_t total_failed = 0, total_pending_overflow = 0, total_route_overflow = 0;
    uint32_t total_unresolved = 0, total_merge_overflow = 0;
    for (int g = 0; g < cfg.gpus; ++g) {
        const DeviceRun &run = runs[g];
        total_hashes += run.hashes; total_dp_hits += run.dp_hits_count;
        total_remote_hits += run.remote_hits_count; total_abandoned += run.abandoned_count;
        total_inflight_chains += run.inflight_chains; total_inflight_steps += run.inflight_steps;
        total_chains += run.nchains; total_merges += run.merges_count; total_failed += run.failed_count;
        total_drain += run.drain_count; total_rounds = std::max(total_rounds, run.rounds);
        total_route_overflow += run.route_overflow_count;
        total_redundant += run.redundant_steps; total_exchange += run.exchange_merges;
        total_pending_overflow += run.pending_count_value - std::min(run.pending_count_value, PENDING_CAPACITY);
        total_unresolved += run.unresolved_count;
        total_merge_overflow += run.merges_count - run.recover_count;
        for (const Answer &a : run.found) if (a.bits > 0) {
            ++total_valid;
            if (a.cross_gpu) { ++total_cross_valid; cross_best_bits = std::max(cross_best_bits, a.bits); }
            distinct_pairs.emplace_back(std::min(a.a, a.b), std::max(a.a, a.b));
        }
        if (run.best.bits > best.bits) best = run.best;
        write_answer(cfg.output + "_g" + std::to_string(g) + ".csv", run.best);
    }
    std::sort(distinct_pairs.begin(), distinct_pairs.end());
    distinct_pairs.erase(std::unique(distinct_pairs.begin(), distinct_pairs.end()), distinct_pairs.end());
    write_answer(cfg.output + ".csv", best);
    const double process_seconds = seconds_since(process_start);

    const std::string histogram_path = cfg.output + "_bits_histogram.csv";
    FILE *histogram = std::fopen(histogram_path.c_str(), "w");
    if (!histogram) { std::perror(histogram_path.c_str()); return 1; }
    std::fprintf(histogram, "gpu,bits,candidates,cross_gpu_candidates\n");
    u64 all_bits[257] = {}, all_cross_bits[257] = {};
    for (int g = 0; g < cfg.gpus; ++g) {
        u64 bits_count[257] = {}, cross_count[257] = {};
        for (const Answer &a : runs[g].found) if (a.bits > 0) {
            ++bits_count[a.bits]; if (a.cross_gpu) ++cross_count[a.bits];
        }
        for (int bits = 1; bits <= 256; ++bits) if (bits_count[bits]) {
            std::fprintf(histogram, "%d,%d,%llu,%llu\n", g, bits, bits_count[bits], cross_count[bits]);
            all_bits[bits] += bits_count[bits]; all_cross_bits[bits] += cross_count[bits];
        }
    }
    for (int bits = 1; bits <= 256; ++bits) if (all_bits[bits])
        std::fprintf(histogram, "total,%d,%llu,%llu\n", bits, all_bits[bits], all_cross_bits[bits]);
    std::fclose(histogram);

    std::printf("METRIC hashes=%llu search_seconds=%.6f process_seconds=%.6f "
                "walk_seconds=%.6f dp_hits=%llu remote_hits=%llu best=%d "
                "cross_valid=%llu cross_best=%d "
                "insert_failures=%u pending_overflow=%u unresolved=%u merge_overflow=%u "
                "merges=%llu unique=%llu threads=%llu inflight_chains=%llu inflight_steps=%llu "
                "abandoned_steps=%llu setup_seconds=%.6f "
                "ilp=%d drain=%d drain_hashes=%llu drain_seconds=%.6f walk_only_seconds=%.6f "
                "route=%s rounds=%llu route_seconds=%.6f route_overflow=%u recover_seconds=%.6f valid=%llu "
                "redundant_steps=%llu exchange_merges=%llu exchange_seconds=%.6f sort_recover=%d "
                "recover_mode=%s recover_old_seconds=%.6f recover_new_seconds=%.6f ab_match=%d\n",
                total_hashes, search_seconds, process_seconds, walk_wall_seconds,
                total_dp_hits, total_remote_hits, best.bits, total_cross_valid, cross_best_bits,
                total_failed, total_pending_overflow, total_unresolved, total_merge_overflow,
                total_merges, u64(distinct_pairs.size()), total_chains, total_inflight_chains,
                total_inflight_steps, total_abandoned, setup_seconds,
                cfg.ilp, cfg.drain, total_drain, drain_max, walk_only,
                cfg.route.c_str(), total_rounds, route_max, total_route_overflow, recover_seconds, total_valid,
                total_redundant, total_exchange, exchange_seconds, cfg.sort_recover,
                cfg.recover.c_str(), recover_old_seconds, recover_new_seconds, ab_match);
    if (best.bits) std::printf("nonce_a=%llu nonce_b=%llu bits=%d\n", best.a, best.b, best.bits);
    std::fflush(stdout);
    return (total_failed || total_pending_overflow || total_unresolved || total_merge_overflow ||
            total_route_overflow || ab_match == 0) ? 4 : 0;
}
