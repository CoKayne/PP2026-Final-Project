// One/two-GPU SHA-256 distinguished-point search. dp_clean_one_card.cu is the single-GPU baseline.
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "sha256_walk.cuh"

using u64 = unsigned long long;
constexpr u64 EMPTY = ~0ULL;
constexpr int THREADS = 256;
constexpr int BLOCKS_PER_SM = 16;
constexpr int STEPS_PER_LAUNCH = 20000;
constexpr int MAX_PROBES = 256;
constexpr uint32_t MERGE_CAPACITY = 1u << 20;
constexpr uint32_t PENDING_CAPACITY = 1u << 18;
constexpr u64 GPU_BASE_STRIDE = 1ULL << 62;


#define CUDA(call) do { cudaError_t error_ = (call); if (error_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error_)); std::exit(1); \
} } while (0)

struct State { u64 x, start; uint32_t length, restart; };
struct Table { u64 *key, *start; uint32_t *length; u64 mask; };
struct Shards { Table table[2]; int count, shared; };
struct Merge { u64 start1, start2; uint32_t length1, length2; };
struct Pending { u64 slot, start2; uint32_t length2, owner; };
struct Answer { u64 a, b; int bits, cross_gpu; };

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
    for (int i = 0; i < 512; ++i) x = walksha::next(x);
    if (x == EMPTY) *sink = x;
}

// key is claimed first; length is the ready flag. Release/acquire publishes start.
__device__ __forceinline__ void publish_length(Table table, u64 slot,
                                                uint32_t length, bool shared) {
    if (shared) {
        __threadfence_system();
        cuda::atomic_ref<uint32_t, cuda::thread_scope_system> ready(table.length[slot]);
        ready.store(length, cuda::memory_order_release);
    } else {
        __threadfence();
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ready(table.length[slot]);
        ready.store(length, cuda::memory_order_release);
    }
}

__device__ __forceinline__ uint32_t read_length(Table table, u64 slot, bool shared) {
    if (shared) {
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

__global__ void walk(State *state, Shards shards, Merge *merges, uint32_t *merge_count,
                     Pending *pending, uint32_t *pending_count, uint32_t *failed,
                     u64 *dp_hits, u64 *remote_hits, u64 base, int device,
                     int dbits, uint32_t max_length, uint32_t steps, uint32_t active_threads) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= active_threads) return;
    const uint32_t nthreads = gridDim.x * blockDim.x;
    State s = state[id];
    u64 local_hits = 0, local_remote = 0;
    for (uint32_t step = 0; step < steps; ++step) {
        s.x = walksha::next(s.x);
        ++s.length;
        const bool is_dp = (s.x >> (64 - dbits)) == 0;
        if (is_dp) {
            ++local_hits;
            const u64 mixed = mix(s.x);
            const int owner = shards.shared && shards.count == 2 ? int(mixed >> 63) : device;
            if (owner != device) ++local_remote;
            const Table table = shards.table[owner];
            u64 slot = mixed & table.mask;
            bool handled = false;
            for (int probe = 0; probe < MAX_PROBES; ++probe) {
                const u64 old = shards.shared
                    ? atomicCAS_system(&table.key[slot], EMPTY, s.x)
                    : atomicCAS(&table.key[slot], EMPTY, s.x);
                if (old == EMPTY) {
                    table.start[slot] = s.start;
                    publish_length(table, slot, s.length, shards.shared);
                    handled = true;
                    break;
                }
                if (old == s.x) {
                    const uint32_t first_length = read_length(table, slot, shards.shared);
                    if (first_length) {
                        push_merge(merges, merge_count, MERGE_CAPACITY,
                                   {table.start[slot], s.start, first_length, s.length});
                    } else {
                        // Do not spin here: the claiming lane may be in the same divergent warp.
                        const uint32_t at = atomicAdd(pending_count, 1u);
                        if (at < PENDING_CAPACITY)
                            pending[at] = {slot, s.start, s.length, uint32_t(owner)};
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
    atomicAdd(remote_hits, local_remote);
}

// Called after both walk kernels have finished, so all claimed entries should be ready.
__global__ void resolve_pending(const Pending *pending, uint32_t count, Shards shards,
                                Merge *merges, uint32_t *merge_count,
                                uint32_t *unresolved) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const Pending p = pending[id];
    const Table table = shards.table[p.owner];
    const uint32_t first_length = read_length(table, p.slot, shards.shared);
    if (!first_length) { atomicAdd(unresolved, 1u); return; }
    push_merge(merges, merge_count, MERGE_CAPACITY,
               {table.start[p.slot], p.start2, first_length, p.length2});
}

__global__ void recover(const Merge *merges, Answer *answers, uint32_t count,
                        u64 gpu1_start) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    Merge m = merges[id];
    const int cross_gpu = (m.start1 >= gpu1_start) != (m.start2 >= gpu1_start);
    u64 x = m.start1, y = m.start2;
    if (m.length1 < m.length2) {
        u64 t = x; x = y; y = t;
        uint32_t n = m.length1; m.length1 = m.length2; m.length2 = n;
    }
    for (uint32_t i = 0; i < m.length1 - m.length2; ++i) x = walksha::next(x);
    for (uint32_t i = 0; i <= m.length2; ++i) {
        if (x == y) return;
        u64 nx = walksha::next(x), ny = walksha::next(y);
        if (nx == ny) {
            uint32_t hx[8], hy[8];
            walksha::digest(x, hx); walksha::digest(y, hy);
            answers[id] = {x, y, walksha::common_prefix(hx, hy), cross_gpu};
            return;
        }
        x = nx; y = ny;
    }
}

enum class StopMode { wall, total, per_gpu };
struct Config {
    std::string prefix, output, table_mode;
    int gpus = 0, dbits = 0, table_log2 = 0;
    u64 base = 0, hashes = 0;
    double seconds = 0;
    StopMode stop = StopMode::wall;
    int stop_count = 0;
};

[[noreturn]] void usage(const char *program) {
    std::fprintf(stderr,
        "Usage: %s --prefix PP2026 --dbits 8 --gpus 1|2 --table independent|shared "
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
        else if (flag == "--gpus") cfg.gpus = std::atoi(value);
        else if (flag == "--dbits") cfg.dbits = std::atoi(value);
        else if (flag == "--table-log2") cfg.table_log2 = std::atoi(value);
        else if (flag == "--base-nonce") cfg.base = std::strtoull(value, nullptr, 10);
        else if (flag == "--seconds-wall") {
            cfg.stop = StopMode::wall; cfg.seconds = std::atof(value); ++cfg.stop_count;
        } else if (flag == "--hashes-total") {
            cfg.stop = StopMode::total; cfg.hashes = std::strtoull(value, nullptr, 10);
            ++cfg.stop_count;
        } else if (flag == "--hashes-per-gpu") {
            cfg.stop = StopMode::per_gpu; cfg.hashes = std::strtoull(value, nullptr, 10);
            ++cfg.stop_count;
        } else usage(argv[0]);
    }
    if (cfg.prefix.empty() || cfg.output.empty() ||
        (cfg.table_mode != "independent" && cfg.table_mode != "shared") ||
        (cfg.gpus != 1 && cfg.gpus != 2) || cfg.dbits < 1 || cfg.dbits > 27 ||
        cfg.table_log2 < 10 + (cfg.gpus == 2) || cfg.table_log2 > 34 ||
        cfg.stop_count != 1 || (cfg.stop == StopMode::wall ? cfg.seconds <= 0 : cfg.hashes == 0) ||
        cfg.base > EMPTY - GPU_BASE_STRIDE * u64(cfg.gpus - 1)) usage(argv[0]);
    return cfg;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

struct DeviceRun {
    int id = 0, blocks = 0;
    uint32_t nthreads = 0, merges_count = 0, pending_count_value = 0;
    uint32_t failed_count = 0, unresolved_count = 0;
    u64 base = 0, hashes = 0, dp_hits_count = 0, remote_hits_count = 0;
    double calibration_gh_s = 0, walk_seconds = 0;
    State *state = nullptr;
    Merge *merges = nullptr;
    Pending *pending = nullptr;
    uint32_t *merge_count = nullptr, *pending_count = nullptr;
    uint32_t *failed = nullptr, *unresolved = nullptr;
    u64 *dp_hits = nullptr, *remote_hits = nullptr;
    Answer *answers = nullptr;
    std::vector<Answer> found;
    Answer best{};
    uint32_t recover_count = 0;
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

void allocate_run(DeviceRun &run) {
    CUDA(cudaMalloc(&run.state, run.nthreads * sizeof(State)));
    CUDA(cudaMalloc(&run.merges, MERGE_CAPACITY * sizeof(Merge)));
    CUDA(cudaMalloc(&run.pending, PENDING_CAPACITY * sizeof(Pending)));
    CUDA(cudaMalloc(&run.merge_count, sizeof(uint32_t)));
    CUDA(cudaMalloc(&run.pending_count, sizeof(uint32_t)));
    CUDA(cudaMalloc(&run.failed, sizeof(uint32_t)));
    CUDA(cudaMalloc(&run.unresolved, sizeof(uint32_t)));
    CUDA(cudaMalloc(&run.dp_hits, sizeof(u64)));
    CUDA(cudaMalloc(&run.remote_hits, sizeof(u64)));
    CUDA(cudaMemset(run.merge_count, 0, sizeof(uint32_t)));
    CUDA(cudaMemset(run.pending_count, 0, sizeof(uint32_t)));
    CUDA(cudaMemset(run.failed, 0, sizeof(uint32_t)));
    CUDA(cudaMemset(run.unresolved, 0, sizeof(uint32_t)));
    CUDA(cudaMemset(run.dp_hits, 0, sizeof(u64)));
    CUDA(cudaMemset(run.remote_hits, 0, sizeof(u64)));
    initialize<<<run.blocks, THREADS>>>(run.state, run.base, run.nthreads);
    CUDA(cudaDeviceSynchronize());
}

void do_walk(DeviceRun &run, Shards shards, const Config &cfg,
             const std::chrono::steady_clock::time_point &start,
             std::atomic<int> &ready, std::atomic<bool> &go) {
    CUDA(cudaSetDevice(run.id));
    const uint32_t max_length = 20u << cfg.dbits;
    const u64 target = cfg.stop == StopMode::total
        ? cfg.hashes / cfg.gpus + (run.id == 0 ? cfg.hashes % cfg.gpus : 0)
        : cfg.hashes;
    ready.fetch_add(1, std::memory_order_release);
    while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
    while (cfg.stop == StopMode::wall ? seconds_since(start) < cfg.seconds : run.hashes < target) {
        const u64 remaining = cfg.stop == StopMode::wall ? ~0ULL : target - run.hashes;
        const uint32_t steps = uint32_t(std::min<u64>(STEPS_PER_LAUNCH,
                                                      std::max<u64>(1, remaining / run.nthreads)));
        const uint32_t active = remaining >= run.nthreads ? run.nthreads : uint32_t(remaining);
        walk<<<run.blocks, THREADS>>>(run.state, shards, run.merges, run.merge_count,
                                     run.pending, run.pending_count, run.failed,
                                     run.dp_hits, run.remote_hits, run.base, run.id,
                                     cfg.dbits, max_length, steps, active);
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
        run.hashes += u64(steps) * active;
    }
    run.walk_seconds = seconds_since(start);
}

void launch_resolve(DeviceRun &run, Shards shards) {
    CUDA(cudaSetDevice(run.id));
    CUDA(cudaMemcpy(&run.pending_count_value, run.pending_count, sizeof(uint32_t),
                    cudaMemcpyDeviceToHost));
    const uint32_t count = std::min(run.pending_count_value, PENDING_CAPACITY);
    if (count) {
        resolve_pending<<<(count + 127) / 128, 128>>>(
            run.pending, count, shards, run.merges, run.merge_count, run.unresolved);
        CUDA(cudaGetLastError());
    }
}

void launch_recover(DeviceRun &run, u64 gpu1_start) {
    CUDA(cudaSetDevice(run.id));
    CUDA(cudaMemcpy(&run.merges_count, run.merge_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&run.failed_count, run.failed, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&run.unresolved_count, run.unresolved, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&run.dp_hits_count, run.dp_hits, sizeof(u64), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&run.remote_hits_count, run.remote_hits, sizeof(u64), cudaMemcpyDeviceToHost));
    run.recover_count = std::min(run.merges_count, MERGE_CAPACITY);
    if (!run.recover_count) return;
    CUDA(cudaMalloc(&run.answers, run.recover_count * sizeof(Answer)));
    CUDA(cudaMemset(run.answers, 0, run.recover_count * sizeof(Answer)));
    recover<<<(run.recover_count + 127) / 128, 128>>>(run.merges, run.answers,
                                                      run.recover_count, gpu1_start);
    CUDA(cudaGetLastError());
}

void collect_recover(DeviceRun &run) {
    CUDA(cudaSetDevice(run.id));
    CUDA(cudaDeviceSynchronize());
    run.found.resize(run.recover_count);
    if (run.recover_count)
        CUDA(cudaMemcpy(run.found.data(), run.answers, run.recover_count * sizeof(Answer),
                        cudaMemcpyDeviceToHost));
    for (const Answer &answer : run.found)
        if (answer.bits > run.best.bits) run.best = answer;
}

void write_answer(const std::string &path, Answer answer) {
    FILE *file = std::fopen(path.c_str(), "w");
    if (!file) { std::perror(path.c_str()); std::exit(1); }
    if (answer.bits > 0)
        std::fprintf(file, "%llu,%llu,%d\n", answer.a, answer.b, answer.bits);
    std::fclose(file);
}

void free_run(DeviceRun &run) {
    CUDA(cudaSetDevice(run.id));
    if (run.answers) CUDA(cudaFree(run.answers));
    CUDA(cudaFree(run.remote_hits)); CUDA(cudaFree(run.dp_hits));
    CUDA(cudaFree(run.unresolved)); CUDA(cudaFree(run.failed));
    CUDA(cudaFree(run.pending_count)); CUDA(cudaFree(run.merge_count));
    CUDA(cudaFree(run.pending)); CUDA(cudaFree(run.merges));
    CUDA(cudaFree(run.state));
}

void free_table(Table table, int owner) {
    CUDA(cudaSetDevice(owner));
    CUDA(cudaFree(table.length)); CUDA(cudaFree(table.start)); CUDA(cudaFree(table.key));
}

void require_peer_atomics() {
    for (int from = 0; from < 2; ++from) {
        const int to = 1 - from;
        int access = 0, native = 0;
        CUDA(cudaDeviceCanAccessPeer(&access, from, to));
        if (access)
            CUDA(cudaDeviceGetP2PAttribute(&native, cudaDevP2PAttrNativeAtomicSupported,
                                           from, to));
        std::printf("peer_from=%d peer_to=%d access=%d native_atomic=%d\n",
                    from, to, access, native);
        if (!access || !native) {
            std::fprintf(stderr, "shared table requires peer access and native peer atomics in both directions\n");
            std::exit(3);
        }
    }
    for (int from = 0; from < 2; ++from) {
        CUDA(cudaSetDevice(from));
        CUDA(cudaDeviceEnablePeerAccess(1 - from, 0));
    }
}

int main(int argc, char **argv) {
    const auto process_start = std::chrono::steady_clock::now();
    const Config cfg = parse(argc, argv);
    uint32_t words[16]; int nonce_word = 0, nonce_shift = 0;
    if (!walksha::prepare(cfg.prefix.c_str(), words, nonce_word, nonce_shift)) {
        std::fprintf(stderr, "prefix must be at most 47 bytes\n");
        return 2;
    }
    int visible = 0; CUDA(cudaGetDeviceCount(&visible));
    if (visible < cfg.gpus) {
        std::fprintf(stderr, "requested %d GPUs; only %d visible\n", cfg.gpus, visible);
        return 2;
    }
    const bool shared = cfg.table_mode == "shared" && cfg.gpus == 2;
    if (shared) require_peer_atomics();

    DeviceRun runs[2];
    Shards shards{};
    shards.count = cfg.gpus;
    shards.shared = shared;
    const u64 total_slots = 1ULL << cfg.table_log2;
    const u64 slots_per_gpu = total_slots / cfg.gpus;
    std::printf("mode=%s gpus=%d dbits=%d table_slots_total=%llu slots_per_gpu=%llu "
                "steps_per_launch=%d\n",
                cfg.table_mode.c_str(), cfg.gpus, cfg.dbits, total_slots,
                slots_per_gpu, STEPS_PER_LAUNCH);
    for (int g = 0; g < cfg.gpus; ++g) {
        DeviceRun &run = runs[g];
        run.id = g;
        run.base = cfg.base + u64(g) * GPU_BASE_STRIDE;
        set_prefix_on_device(g, words, nonce_word, nonce_shift);
        cudaDeviceProp prop; CUDA(cudaGetDeviceProperties(&prop, g));
        run.blocks = prop.multiProcessorCount * BLOCKS_PER_SM;
        run.nthreads = uint32_t(run.blocks) * THREADS;
        run.calibration_gh_s = calibrate(run);
        size_t free_bytes = 0, total_bytes = 0;
        CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
        const u64 table_bytes = slots_per_gpu * 20;
        if (double(table_bytes) > double(free_bytes) * 0.75) {
            std::fprintf(stderr, "GPU %d: table needs %llu bytes, free VRAM %llu bytes\n",
                         g, table_bytes, u64(free_bytes));
            return 2;
        }
        allocate_table(shards.table[g], slots_per_gpu);
        allocate_run(run);
        int resident = 0;
        CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, walk, THREADS, 0));
        std::printf("GPU=%d name=%s SMs=%d blocks=%d predicted_resident_blocks_per_SM=%d "
                    "free_vram_bytes=%llu total_vram_bytes=%llu table_bytes=%llu "
                    "sha_only_calibration_gh_s=%.3f base_nonce=%llu\n",
                    g, prop.name, prop.multiProcessorCount, run.blocks, resident,
                    u64(free_bytes), u64(total_bytes), table_bytes,
                    run.calibration_gh_s, run.base);
    }
    const double setup_seconds = seconds_since(process_start);

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::chrono::steady_clock::time_point walk_start;
    std::vector<std::thread> workers;
    for (int g = 0; g < cfg.gpus; ++g)
        workers.emplace_back(do_walk, std::ref(runs[g]), shards, std::cref(cfg),
                             std::cref(walk_start), std::ref(ready), std::ref(go));
    while (ready.load(std::memory_order_acquire) < cfg.gpus) std::this_thread::yield();
    walk_start = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    for (auto &worker : workers) worker.join();
    const double walk_wall_seconds = seconds_since(walk_start);

    for (int g = 0; g < cfg.gpus; ++g) launch_resolve(runs[g], shards);
    for (int g = 0; g < cfg.gpus; ++g) {
        CUDA(cudaSetDevice(g)); CUDA(cudaDeviceSynchronize());
    }
    const u64 gpu1_start = cfg.gpus == 2 ? cfg.base + GPU_BASE_STRIDE : EMPTY;
    for (int g = 0; g < cfg.gpus; ++g) launch_recover(runs[g], gpu1_start);
    for (int g = 0; g < cfg.gpus; ++g) collect_recover(runs[g]);
    const double search_seconds = seconds_since(walk_start);
    const double recover_seconds = search_seconds - walk_wall_seconds;

    Answer best{};
    std::vector<std::pair<u64, u64>> distinct_pairs;
    u64 total_hashes = 0, total_dp_hits = 0, total_remote_hits = 0;
    u64 total_merges = 0, total_valid = 0, total_cross_valid = 0;
    int cross_best_bits = 0;
    uint32_t total_failed = 0, total_pending_overflow = 0;
    uint32_t total_unresolved = 0, total_merge_overflow = 0;
    for (int g = 0; g < cfg.gpus; ++g) {
        const DeviceRun &run = runs[g];
        total_hashes += run.hashes;
        total_dp_hits += run.dp_hits_count;
        total_remote_hits += run.remote_hits_count;
        total_merges += run.merges_count;
        total_failed += run.failed_count;
        total_pending_overflow += run.pending_count_value - std::min(run.pending_count_value, PENDING_CAPACITY);
        total_unresolved += run.unresolved_count;
        total_merge_overflow += run.merges_count - run.recover_count;
        for (const Answer &a : run.found) if (a.bits > 0) {
            ++total_valid;
            if (a.cross_gpu) {
                ++total_cross_valid;
                cross_best_bits = std::max(cross_best_bits, a.bits);
            }
            distinct_pairs.emplace_back(std::min(a.a, a.b), std::max(a.a, a.b));
        }
        if (run.best.bits > best.bits) best = run.best;
        write_answer(cfg.output + "_g" + std::to_string(g) + ".csv", run.best);
    }
    std::sort(distinct_pairs.begin(), distinct_pairs.end());
    distinct_pairs.erase(std::unique(distinct_pairs.begin(), distinct_pairs.end()), distinct_pairs.end());
    write_answer(cfg.output + ".csv", best);
    const double process_seconds = seconds_since(process_start);

    const std::string summary_path = cfg.output + "_summary.csv";
    FILE *summary = std::fopen(summary_path.c_str(), "w");
    if (!summary) { std::perror(summary_path.c_str()); return 1; }
    std::fprintf(summary, "gpu,mode,stop_mode,dbits,slots,base_nonce,hashes,dp_hits,remote_hits,"
                 "failed,pending_overflow,unresolved,merges,merge_overflow,valid_candidates,"
                 "unique_candidates,best_bits,cross_valid_candidates,cross_best_bits,"
                 "sha_only_gh_s,walk_seconds,walk_wall_seconds,"
                 "search_seconds,recover_seconds,setup_seconds,process_seconds,"
                 "table_bytes,merge_queue_bytes,pending_queue_bytes\n");
    const char *stop = cfg.stop == StopMode::wall ? "wall" :
                       cfg.stop == StopMode::total ? "total" : "per_gpu";
    for (int g = 0; g < cfg.gpus; ++g) {
        const DeviceRun &run = runs[g];
        u64 valid = 0, cross_valid = 0;
        int cross_best = 0;
        for (const Answer &a : run.found) if (a.bits > 0) {
            ++valid;
            if (a.cross_gpu) {
                ++cross_valid;
                cross_best = std::max(cross_best, a.bits);
            }
        }
        std::fprintf(summary, "%d,%s,%s,%d,%llu,%llu,%llu,%llu,%llu,%u,%u,%u,%u,%u,%llu,,%d,%llu,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%llu,%llu,%llu\n",
                     g, cfg.table_mode.c_str(), stop, cfg.dbits, slots_per_gpu, run.base,
                     run.hashes, run.dp_hits_count, run.remote_hits_count, run.failed_count,
                     run.pending_count_value - std::min(run.pending_count_value, PENDING_CAPACITY),
                     run.unresolved_count, run.merges_count,
                     run.merges_count - run.recover_count, valid, run.best.bits,
                     cross_valid, cross_best,
                     run.calibration_gh_s, run.walk_seconds, walk_wall_seconds,
                     search_seconds, recover_seconds, setup_seconds, process_seconds,
                     slots_per_gpu * 20, u64(MERGE_CAPACITY) * sizeof(Merge),
                     u64(PENDING_CAPACITY) * sizeof(Pending));
    }
    std::fprintf(summary, "total,%s,%s,%d,%llu,,%llu,%llu,%llu,%u,%u,%u,%llu,%u,%llu,%llu,%d,%llu,%d,,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%llu,%llu,%llu\n",
                 cfg.table_mode.c_str(), stop, cfg.dbits, total_slots, total_hashes,
                 total_dp_hits, total_remote_hits, total_failed, total_pending_overflow,
                 total_unresolved, total_merges, total_merge_overflow, total_valid,
                 u64(distinct_pairs.size()), best.bits, total_cross_valid, cross_best_bits,
                 walk_wall_seconds, walk_wall_seconds,
                 search_seconds, recover_seconds, setup_seconds, process_seconds,
                 total_slots * 20, u64(cfg.gpus) * MERGE_CAPACITY * sizeof(Merge),
                 u64(cfg.gpus) * PENDING_CAPACITY * sizeof(Pending));
    std::fclose(summary);

    // Keep the complete prefix-length distribution for local birthday-model analysis.
    const std::string histogram_path = cfg.output + "_bits_histogram.csv";
    FILE *histogram = std::fopen(histogram_path.c_str(), "w");
    if (!histogram) { std::perror(histogram_path.c_str()); return 1; }
    std::fprintf(histogram, "gpu,bits,candidates,cross_gpu_candidates\n");
    u64 all_bits[257] = {}, all_cross_bits[257] = {};
    for (int g = 0; g < cfg.gpus; ++g) {
        u64 bits_count[257] = {}, cross_count[257] = {};
        for (const Answer &a : runs[g].found) if (a.bits > 0) {
            ++bits_count[a.bits];
            if (a.cross_gpu) ++cross_count[a.bits];
        }
        for (int bits = 1; bits <= 256; ++bits) if (bits_count[bits]) {
            std::fprintf(histogram, "%d,%d,%llu,%llu\n", g, bits,
                         bits_count[bits], cross_count[bits]);
            all_bits[bits] += bits_count[bits];
            all_cross_bits[bits] += cross_count[bits];
        }
    }
    for (int bits = 1; bits <= 256; ++bits) if (all_bits[bits])
        std::fprintf(histogram, "total,%d,%llu,%llu\n", bits,
                     all_bits[bits], all_cross_bits[bits]);
    std::fclose(histogram);

    std::printf("METRIC hashes=%llu search_seconds=%.6f process_seconds=%.6f "
                "walk_seconds=%.6f dp_hits=%llu remote_hits=%llu best=%d "
                "cross_valid=%llu cross_best=%d "
                "insert_failures=%u pending_overflow=%u unresolved=%u merge_overflow=%u\n",
                total_hashes, search_seconds, process_seconds, walk_wall_seconds,
                total_dp_hits, total_remote_hits, best.bits, total_cross_valid,
                cross_best_bits, total_failed,
                total_pending_overflow, total_unresolved, total_merge_overflow);
    if (best.bits)
        std::printf("nonce_a=%llu nonce_b=%llu bits=%d\n", best.a, best.b, best.bits);
    std::fflush(stdout);
    for (int g = 0; g < cfg.gpus; ++g) free_run(runs[g]);
    for (int g = 0; g < cfg.gpus; ++g) free_table(shards.table[g], g);
    return (total_failed || total_pending_overflow || total_unresolved || total_merge_overflow) ? 4 : 0;
}
