// Complete CPU version of the one-GPU distinguished-point (DP) search of dp_clean.cu, the program of
// the reviewed paper. It keeps the same walk, chain start rule, per-chain step budget, table layout
// and recovery. For the same --base-nonce, --hashes, --dbits and --chains it therefore visits exactly
// the same points as dp_clean on one GPU, and must report the same dp_hits, merges and candidates.
//
//   walk     x <- first 64 bits of SHA256("PP2026" || BigEndian64(x))
//   DP       the first dbits bits of x are zero
//   chain i  starts at base+i; after a DP (or 20*2^dbits steps without one) it restarts at
//            base + i + restart*chains, with restart = 1, 2, ...
//   budget   chain i takes floor(hashes/chains) steps, plus one more if i < hashes mod chains
//            (this is what dp_clean's launch loop adds up to)
//
// Build:  c++ -O3 -std=c++17 -pthread cpu_dp.cpp -o cpu_dp        (add -march=native on x86)
// Run:    ./cpu_dp --dbits 16 --table-log2 24 --hashes 32000000000 --base-nonce 1044536046387200
//                  --threads 8 [--chains 540672] [--kernel hw|scalar] [--walks 4] [--output PREFIX]
//   --chains   number of chains; 540672 is what dp_clean uses on one H100 (132 SMs * 16 blocks * 256).
//   --kernel   hw = the CPU's SHA-256 instructions (ARMv8 SHA-2 or x86 SHA-NI), scalar = portable C++.
//   --walks    chains that one thread steps in turn, so an out-of-order core can overlap them.
//   --output   also writes PREFIX_candidates.csv (nonce_a,nonce_b,bits), one line per distinct pair.
// The SHA kernels are the ones of cpu_baseline.cpp (walk step only); they are copied here so that this
// file builds on its own.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__aarch64__) && (defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_CRYPTO))
#include <arm_neon.h>
#define HAVE_HW 1
#elif defined(__x86_64__) && defined(__SHA__) && defined(__SSE4_1__)
#include <immintrin.h>
#define HAVE_HW 2
#else
#define HAVE_HW 0
#endif

typedef uint64_t u64;

static const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
static const uint32_t IV[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                               0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

// One padded 64-byte block: "PP2026" (6 bytes), the nonce (8 bytes, big-endian), 0x80, zeros, length 112 bits.
static inline void message(u64 x, uint32_t w[16]) {
    w[0] = 0x50503230u;                                   // "PP20"
    w[1] = 0x32360000u | uint32_t(x >> 48);               // "26" + nonce bytes 0..1
    w[2] = uint32_t(x >> 16);                             // nonce bytes 2..5
    w[3] = (uint32_t(x & 0xffff) << 16) | 0x8000u;        // nonce bytes 6..7 + padding bit
    for (int i = 4; i < 15; ++i) w[i] = 0;
    w[15] = 112;
}

static inline uint32_t rotr(uint32_t v, int n) { return (v >> n) | (v << (32 - n)); }

// All eight state words after the compression, before the final addition of IV.
static inline void rounds_scalar(u64 x, uint32_t v[8]) {
    uint32_t w[16];
    message(x, w);
    uint32_t a = IV[0], b = IV[1], c = IV[2], d = IV[3], e = IV[4], f = IV[5], g = IV[6], h = IV[7];
    for (int t = 0; t < 64; ++t) {
        if (t >= 16) {
            const uint32_t w15 = w[(t + 1) & 15], w2 = w[(t + 14) & 15];
            w[t & 15] += (rotr(w15, 7) ^ rotr(w15, 18) ^ (w15 >> 3)) + w[(t + 9) & 15] +
                         (rotr(w2, 17) ^ rotr(w2, 19) ^ (w2 >> 10));
        }
        const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[t] + w[t & 15];
        const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    v[0] = a; v[1] = b; v[2] = c; v[3] = d; v[4] = e; v[5] = f; v[6] = g; v[7] = h;
}

static inline u64 step_scalar(u64 x) {
    uint32_t v[8];
    rounds_scalar(x, v);
    return (u64(v[0] + IV[0]) << 32) | uint32_t(v[1] + IV[1]);
}

// Full 256-bit digest; used only to count the common prefix of a recovered pair.
static void digest(u64 x, uint32_t out[8]) {
    rounds_scalar(x, out);
    for (int i = 0; i < 8; ++i) out[i] += IV[i];
}

static int common_prefix(const uint32_t a[8], const uint32_t b[8]) {
    for (int i = 0; i < 8; ++i) {
        const uint32_t difference = a[i] ^ b[i];
        if (difference) return 32 * i + __builtin_clz(difference);
    }
    return 256;
}

#if HAVE_HW == 1
static inline u64 step_hw(u64 x) {
    uint32_t w[16];
    message(x, w);
    uint32x4_t m[4] = {vld1q_u32(w), vld1q_u32(w + 4), vld1q_u32(w + 8), vld1q_u32(w + 12)};
    uint32x4_t s0 = vld1q_u32(IV), s1 = vld1q_u32(IV + 4);
    for (int i = 0; i < 16; ++i) {                        // 16 groups of four rounds
        const uint32x4_t wk = vaddq_u32(m[i & 3], vld1q_u32(K + 4 * i));
        const uint32x4_t prev = s0;
        s0 = vsha256hq_u32(s0, s1, wk);
        s1 = vsha256h2q_u32(s1, prev, wk);
        if (i < 12)
            m[i & 3] = vsha256su1q_u32(vsha256su0q_u32(m[i & 3], m[(i + 1) & 3]), m[(i + 2) & 3], m[(i + 3) & 3]);
    }
    s0 = vaddq_u32(s0, vld1q_u32(IV));
    return (u64(vgetq_lane_u32(s0, 0)) << 32) | vgetq_lane_u32(s0, 1);
}
#elif HAVE_HW == 2
// x86 SHA-NI. The state is kept as two registers, ABEF and CDGH (high lane to low lane);
// each sha256rnds2 does two rounds, so one loop iteration is four rounds.
static inline u64 step_hw(u64 x) {
    uint32_t w[16];
    message(x, w);
    __m128i m[4] = {_mm_loadu_si128((const __m128i *)w), _mm_loadu_si128((const __m128i *)(w + 4)),
                    _mm_loadu_si128((const __m128i *)(w + 8)), _mm_loadu_si128((const __m128i *)(w + 12))};
    __m128i tmp = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)IV), 0xB1);          // CDAB
    __m128i s1 = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)(IV + 4)), 0x1B);     // EFGH
    __m128i s0 = _mm_alignr_epi8(tmp, s1, 8);                                             // ABEF
    s1 = _mm_blend_epi16(s1, tmp, 0xF0);                                                  // CDGH
    const __m128i save0 = s0;
    for (int i = 0; i < 16; ++i) {
        __m128i wk = _mm_add_epi32(m[i & 3], _mm_loadu_si128((const __m128i *)(K + 4 * i)));
        s1 = _mm_sha256rnds2_epu32(s1, s0, wk);
        if (i >= 3 && i <= 14) {                          // finish the schedule words of group i+1
            const __m128i t = _mm_alignr_epi8(m[i & 3], m[(i - 1) & 3], 4);
            m[(i + 1) & 3] = _mm_sha256msg2_epu32(_mm_add_epi32(m[(i + 1) & 3], t), m[i & 3]);
        }
        wk = _mm_shuffle_epi32(wk, 0x0E);
        s0 = _mm_sha256rnds2_epu32(s0, s1, wk);
        if (i >= 1 && i <= 12) m[(i - 1) & 3] = _mm_sha256msg1_epu32(m[(i - 1) & 3], m[i & 3]);
    }
    s0 = _mm_add_epi32(s0, save0);                        // lanes (high to low): A B E F
    return (u64(uint32_t(_mm_extract_epi32(s0, 3))) << 32) | uint32_t(_mm_extract_epi32(s0, 2));
}
#else
static inline u64 step_hw(u64 x) { return step_scalar(x); }
#endif

template <bool HW> static inline u64 next(u64 x) { return HW ? step_hw(x) : step_scalar(x); }

// ---- the search itself: same constants and structures as dp_clean.cu -------------------------------
constexpr u64 EMPTY = ~0ULL;
constexpr int MAX_PROBES = 256;

struct State { u64 x, start; uint32_t length, restart; };
struct Table { u64 *key, *start; uint32_t *length; u64 mask; };
struct Merge { u64 start1, start2; uint32_t length1, length2; };
struct Answer { u64 a, b; int bits; };
struct Config {
    int dbits = 0, table_log2 = 0, threads = 1, walks = 4;
    u64 base = 0, hashes = 0, chains = 540672;
    bool hw = HAVE_HW != 0;
    std::string output;
};
struct alignas(128) Local {
    u64 hashes = 0, dp_hits = 0, failed = 0;
    std::vector<Merge> merges;
};

static inline u64 mix(u64 x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// The key is claimed first with a compare-and-swap; length is the ready flag, as in dp_clean.
// dp_clean defers a not-yet-ready entry to a pending queue; a CPU thread can simply wait for it.
__attribute__((noinline)) static void insert(Table table, const State &s, Local &local) {
    u64 slot = mix(s.x) & table.mask;
    for (int probe = 0; probe < MAX_PROBES; ++probe) {
        u64 old = EMPTY;
        if (__atomic_compare_exchange_n(&table.key[slot], &old, s.x, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
            table.start[slot] = s.start;
            __atomic_store_n(&table.length[slot], s.length, __ATOMIC_RELEASE);
            return;
        }
        if (old == s.x) {
            uint32_t first_length;
            while (!(first_length = __atomic_load_n(&table.length[slot], __ATOMIC_ACQUIRE))) std::this_thread::yield();
            local.merges.push_back({table.start[slot], s.start, first_length, s.length});
            return;
        }
        slot = (slot + 1) & table.mask;
    }
    ++local.failed;
}

template <bool HW>
static void walk_worker(const Config &cfg, Table table, std::atomic<u64> &next_chain, Local &local) {
    const u64 q = cfg.hashes / cfg.chains, r = cfg.hashes % cfg.chains;
    const uint32_t max_length = 20u << cfg.dbits;
    const int shift = 64 - cfg.dbits;
    State s[64];
    const auto advance = [&](State &c, u64 id) {
        c.x = next<HW>(c.x);
        ++c.length;
        const bool is_dp = (c.x >> shift) == 0;
        if (is_dp) { ++local.dp_hits; insert(table, c, local); }
        if (is_dp || c.length >= max_length) {
            c.start = cfg.base + id + u64(c.restart++) * cfg.chains;
            c.x = c.start;
            c.length = 0;
        }
    };
    for (;;) {
        const u64 first = next_chain.fetch_add(u64(cfg.walks), std::memory_order_relaxed);
        if (first >= cfg.chains) break;
        const int n = int(std::min<u64>(u64(cfg.walks), cfg.chains - first));
        for (int j = 0; j < n; ++j) s[j] = {cfg.base + first + j, cfg.base + first + j, 0, 1};
        for (u64 step = 0; step < q; ++step)
            for (int j = 0; j < n; ++j) advance(s[j], first + j);
        local.hashes += q * u64(n);
        for (int j = 0; j < n; ++j)
            if (first + j < r) { advance(s[j], first + j); ++local.hashes; }
    }
}

// Same procedure as dp_clean's recover kernel: align the two chains, then step them together.
template <bool HW> static Answer recover(Merge m) {
    u64 x = m.start1, y = m.start2;
    if (m.length1 < m.length2) { std::swap(x, y); std::swap(m.length1, m.length2); }
    for (uint32_t i = 0; i < m.length1 - m.length2; ++i) x = next<HW>(x);
    for (uint32_t i = 0; i <= m.length2; ++i) {
        if (x == y) return {0, 0, 0};
        const u64 nx = next<HW>(x), ny = next<HW>(y);
        if (nx == ny) {
            uint32_t hx[8], hy[8];
            digest(x, hx); digest(y, hy);
            return {x, y, common_prefix(hx, hy)};
        }
        x = nx; y = ny;
    }
    return {0, 0, 0};
}

[[noreturn]] static void usage(const char *program) {
    std::fprintf(stderr,
                 "usage: %s --dbits D --table-log2 L --hashes N --threads T [--base-nonce B] "
                 "[--chains 540672] [--kernel hw|scalar] [--walks 4] [--output PREFIX]\n", program);
    std::exit(2);
}

int main(int argc, char **argv) {
    const auto process_start = std::chrono::steady_clock::now();
    Config cfg;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        const char *value = argv[i + 1];
        if (flag == "--dbits") cfg.dbits = std::atoi(value);
        else if (flag == "--table-log2") cfg.table_log2 = std::atoi(value);
        else if (flag == "--hashes") cfg.hashes = std::strtoull(value, nullptr, 10);
        else if (flag == "--base-nonce") cfg.base = std::strtoull(value, nullptr, 10);
        else if (flag == "--threads") cfg.threads = std::atoi(value);
        else if (flag == "--chains") cfg.chains = std::strtoull(value, nullptr, 10);
        else if (flag == "--walks") cfg.walks = std::atoi(value);
        else if (flag == "--kernel") {
            if (std::string(value) != "hw" && std::string(value) != "scalar") usage(argv[0]);
            cfg.hw = std::string(value) == "hw";
        }
        else if (flag == "--output") cfg.output = value;
        else usage(argv[0]);
    }
    if (argc % 2 == 0 || cfg.dbits < 1 || cfg.dbits > 26 || cfg.table_log2 < 10 || cfg.table_log2 > 36 ||
        !cfg.hashes || !cfg.chains || cfg.threads < 1 || cfg.walks < 1 || cfg.walks > 64) usage(argv[0]);
    if (cfg.hw && !HAVE_HW) { std::fprintf(stderr, "hw kernel is not available in this build\n"); return 2; }

    u64 a = 12345, b = 12345;                             // the two kernels must agree
    for (int i = 0; i < 100000; ++i) { a = step_scalar(a); b = step_hw(b); }
    if (a != b) { std::fprintf(stderr, "self-check failed: scalar and hw kernels disagree\n"); return 1; }
    std::printf("F(0)=%016llx F(1)=%016llx\n", (unsigned long long)step_scalar(0), (unsigned long long)step_scalar(1));

    const u64 slots = 1ULL << cfg.table_log2;
    Table table{};
    table.key = static_cast<u64 *>(std::malloc(slots * sizeof(u64)));
    table.start = static_cast<u64 *>(std::malloc(slots * sizeof(u64)));
    table.length = static_cast<uint32_t *>(std::malloc(slots * sizeof(uint32_t)));
    table.mask = slots - 1;
    if (!table.key || !table.start || !table.length) { std::fprintf(stderr, "table allocation failed\n"); return 2; }
    {                                                     // clear the table in parallel
        std::vector<std::thread> pool;
        for (int t = 0; t < cfg.threads; ++t)
            pool.emplace_back([&, t] {
                const u64 lo = slots / cfg.threads * t, hi = t + 1 == cfg.threads ? slots : slots / cfg.threads * (t + 1);
                std::memset(table.key + lo, 0xff, (hi - lo) * sizeof(u64));
                std::memset(table.length + lo, 0, (hi - lo) * sizeof(uint32_t));
            });
        for (auto &t : pool) t.join();
    }
    std::printf("CONFIG kernel=%s threads=%d walks=%d chains=%llu dbits=%d table_slots=%llu table_bytes=%llu "
                "base_nonce=%llu hashes_requested=%llu\n",
                cfg.hw ? "hw" : "scalar", cfg.threads, cfg.walks, (unsigned long long)cfg.chains, cfg.dbits,
                (unsigned long long)slots, (unsigned long long)(slots * 20), (unsigned long long)cfg.base,
                (unsigned long long)cfg.hashes);
    std::fflush(stdout);
    const double setup_seconds = seconds_since(process_start);

    std::vector<Local> local(cfg.threads);
    std::atomic<u64> next_chain{0};
    const auto walk_start = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> pool;
        for (int t = 0; t < cfg.threads; ++t)
            pool.emplace_back([&, t] {
                if (cfg.hw) walk_worker<true>(cfg, table, next_chain, local[t]);
                else walk_worker<false>(cfg, table, next_chain, local[t]);
            });
        for (auto &t : pool) t.join();
    }
    const double walk_seconds = seconds_since(walk_start);

    std::vector<Merge> merges;
    u64 hashes = 0, dp_hits = 0, failed = 0;
    for (const Local &l : local) {
        hashes += l.hashes; dp_hits += l.dp_hits; failed += l.failed;
        merges.insert(merges.end(), l.merges.begin(), l.merges.end());
    }
    std::vector<Answer> answers(merges.size());
    {
        std::atomic<size_t> next_merge{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < cfg.threads; ++t)
            pool.emplace_back([&] {
                for (size_t i; (i = next_merge.fetch_add(1, std::memory_order_relaxed)) < merges.size();)
                    answers[i] = cfg.hw ? recover<true>(merges[i]) : recover<false>(merges[i]);
            });
        for (auto &t : pool) t.join();
    }
    const double recover_seconds = seconds_since(walk_start) - walk_seconds;

    u64 valid = 0;
    std::map<std::pair<u64, u64>, int> pairs;             // distinct pairs, smaller nonce first
    for (const Answer &ans : answers)
        if (ans.bits > 0) { ++valid; pairs[{std::min(ans.a, ans.b), std::max(ans.a, ans.b)}] = ans.bits; }
    std::map<int, u64> histogram;                         // over valid candidates, as dp_clean counts them
    for (const Answer &ans : answers) if (ans.bits > 0) ++histogram[ans.bits];
    int best_bits = 0; u64 best_a = 0, best_b = 0, best_count = 0;
    for (const auto &p : pairs) {
        if (p.second > best_bits) { best_bits = p.second; best_a = p.first.first; best_b = p.first.second; best_count = 0; }
        if (p.second == best_bits) ++best_count;
    }
    if (!cfg.output.empty()) {
        const std::string path = cfg.output + "_candidates.csv";
        FILE *out = std::fopen(path.c_str(), "w");
        if (!out) { std::perror(path.c_str()); return 1; }
        std::fprintf(out, "nonce_a,nonce_b,bits\n");
        for (const auto &p : pairs)
            std::fprintf(out, "%llu,%llu,%d\n", (unsigned long long)p.first.first, (unsigned long long)p.first.second, p.second);
        std::fclose(out);
    }
    const double process_seconds = seconds_since(process_start);

    std::printf("METRIC hashes=%llu walk_seconds=%.6f recover_seconds=%.6f setup_seconds=%.6f process_seconds=%.6f "
                "walk_mh_s=%.3f walk_mh_s_per_thread=%.3f dp_hits=%llu merges=%llu valid=%llu unique=%llu "
                "best=%d best_count=%llu insert_failures=%llu\n",
                (unsigned long long)hashes, walk_seconds, recover_seconds, setup_seconds, process_seconds,
                hashes / walk_seconds / 1e6, hashes / walk_seconds / 1e6 / cfg.threads,
                (unsigned long long)dp_hits, (unsigned long long)merges.size(), (unsigned long long)valid,
                (unsigned long long)pairs.size(), best_bits, (unsigned long long)best_count, (unsigned long long)failed);
    std::printf("HIST");
    for (const auto &h : histogram) std::printf(" %d:%llu", h.first, (unsigned long long)h.second);
    std::printf("\nnonce_a=%llu nonce_b=%llu bits=%d\n", (unsigned long long)best_a, (unsigned long long)best_b, best_bits);
    std::free(table.key); std::free(table.start); std::free(table.length);
    return 0;
}
