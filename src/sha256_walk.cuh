#pragma once

#include <cstdint>
#include <cstring>

// SHA256(prefix || uint64_t nonce in big endian), for prefixes up to 47 bytes.
// Kept separate so dp_clean.cu can focus on the collision-search algorithm.
namespace walksha {

__device__ __constant__ uint32_t round_constants[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};
__device__ __constant__ uint32_t base_words[16];
__device__ __constant__ int nonce_word;
__device__ __constant__ int nonce_shift;

inline bool prepare(const char *prefix, uint32_t out[16], int &word, int &shift) {
    const size_t prefix_bytes = std::strlen(prefix);
    if (prefix_bytes > 47) return false;
    uint8_t block[64] = {};
    std::memcpy(block, prefix, prefix_bytes);
    const size_t message_bytes = prefix_bytes + 8;
    block[message_bytes] = 0x80;
    const uint64_t bit_length = message_bytes * 8;
    for (int i = 0; i < 8; ++i) block[63 - i] = uint8_t(bit_length >> (8 * i));
    for (int i = 0; i < 16; ++i) {
        out[i] = (uint32_t(block[4*i]) << 24) | (uint32_t(block[4*i+1]) << 16)
               | (uint32_t(block[4*i+2]) << 8) | uint32_t(block[4*i+3]);
    }
    word = int(prefix_bytes / 4);
    shift = int(prefix_bytes % 4) * 8;
    return true;
}

__device__ __forceinline__ uint32_t rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

__device__ __forceinline__ void digest(uint64_t nonce, uint32_t out[8]) {
    uint32_t w[64];
#pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = base_words[i];
    const uint32_t hi = uint32_t(nonce >> 32), lo = uint32_t(nonce);
    if (nonce_shift == 0) {
        w[nonce_word] = hi;
        w[nonce_word + 1] = lo;
    } else {
        w[nonce_word] |= hi >> nonce_shift;
        w[nonce_word + 1] = (hi << (32 - nonce_shift)) | (lo >> nonce_shift);
        w[nonce_word + 2] |= lo << (32 - nonce_shift);
    }
#pragma unroll
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
        const uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=0x6a09e667,b=0xbb67ae85,c=0x3c6ef372,d=0xa54ff53a;
    uint32_t e=0x510e527f,f=0x9b05688c,g=0x1f83d9ab,h=0x5be0cd19;
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
        const uint32_t choose = (e & f) ^ (~e & g);
        const uint32_t t1 = h + s1 + choose + round_constants[i] + w[i];
        const uint32_t s0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
        const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + majority;
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    out[0]=a+0x6a09e667; out[1]=b+0xbb67ae85;
    out[2]=c+0x3c6ef372; out[3]=d+0xa54ff53a;
    out[4]=e+0x510e527f; out[5]=f+0x9b05688c;
    out[6]=g+0x1f83d9ab; out[7]=h+0x5be0cd19;
}

__device__ __forceinline__ uint64_t next(uint64_t nonce) {
    uint32_t h[8];
    digest(nonce, h);
    return (uint64_t(h[0]) << 32) | h[1];
}

__device__ __forceinline__ int common_prefix(const uint32_t a[8], const uint32_t b[8]) {
    for (int i = 0; i < 8; ++i) {
        const uint32_t difference = a[i] ^ b[i];
        if (difference) return 32 * i + __clz(difference);
    }
    return 256;
}

} // namespace walksha
