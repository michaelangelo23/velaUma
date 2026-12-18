#include "velaShaNi.h"
#include <cpuid.h>
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static const uint32_t SHA256_IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static inline uint32_t loadBe32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

static inline void storeBe32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static inline void storeLe64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (i * 8));
}

bool sha256HasHw(void) {
#if defined(__x86_64__)
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v >= 0) return v != 0;
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    int ok = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) &&
        (ecx & bit_SSSE3) != 0 && (ecx & bit_SSE4_1) != 0 &&
        __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) &&
        (ebx & bit_SHA) != 0) {
        ok = 1;
    }
    __atomic_store_n(&cached, ok, __ATOMIC_RELAXED);
    return ok != 0;
#else
    return false;
#endif
}

static void compressBlocksScalar(uint32_t state[8], const uint8_t *blk, size_t nBlocks) {
    for (size_t b = 0; b < nBlocks; b++, blk += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) w[i] = loadBe32(blk + i * 4);
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state[0], b0 = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
            uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b0) ^ (a & c) ^ (b0 & c);
            uint32_t t2 = S0 + maj;

            h = g; g = f; f = e; e = d + t1;
            d = c; c = b0; b0 = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b0; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f;  state[6] += g; state[7] += h;
    }
}

#if defined(__x86_64__)
__attribute__((target("sha,ssse3,sse4.1")))
static void compressBlocksShaNi(uint32_t state[8], const uint8_t *blk, size_t nBlocks) {
    const __m128i shufMask = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);

    __m128i tmp    = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)&state[0]), 0xB1);
    __m128i state1 = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)&state[4]), 0x1B);
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);
    state1         = _mm_blend_epi16(state1, tmp, 0xF0);

    for (size_t b = 0; b < nBlocks; b++, blk += 64) {
        __m128i abefSave = state0;
        __m128i cdghSave = state1;

        __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(blk + 0)), shufMask);
        __m128i msg  = _mm_add_epi32(msg0, _mm_loadu_si128((const __m128i *)&SHA256_K[0]));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg    = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(blk + 16)), shufMask);
        msg    = _mm_add_epi32(msg1, _mm_loadu_si128((const __m128i *)&SHA256_K[4]));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg    = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg0   = _mm_sha256msg1_epu32(msg0, msg1);

        __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(blk + 32)), shufMask);
        msg    = _mm_add_epi32(msg2, _mm_loadu_si128((const __m128i *)&SHA256_K[8]));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg    = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg1   = _mm_sha256msg1_epu32(msg1, msg2);

        __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(blk + 48)), shufMask);
        msg    = _mm_add_epi32(msg3, _mm_loadu_si128((const __m128i *)&SHA256_K[12]));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp    = _mm_alignr_epi8(msg3, msg2, 4);
        msg0   = _mm_add_epi32(msg0, tmp);
        msg0   = _mm_sha256msg2_epu32(msg0, msg3);
        msg    = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg2   = _mm_sha256msg1_epu32(msg2, msg3);

#define SHANI_STEP(mA, mB, mC, mD, kIdx) do { \
            msg    = _mm_add_epi32(mA, _mm_loadu_si128((const __m128i *)&SHA256_K[kIdx])); \
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg); \
            tmp    = _mm_alignr_epi8(mA, mD, 4); \
            mB     = _mm_add_epi32(mB, tmp); \
            mB     = _mm_sha256msg2_epu32(mB, mA); \
            msg    = _mm_shuffle_epi32(msg, 0x0E); \
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg); \
            mD     = _mm_sha256msg1_epu32(mD, mA); \
        } while (0)

        SHANI_STEP(msg0, msg1, msg2, msg3, 16);
        SHANI_STEP(msg1, msg2, msg3, msg0, 20);
        SHANI_STEP(msg2, msg3, msg0, msg1, 24);
        SHANI_STEP(msg3, msg0, msg1, msg2, 28);
        SHANI_STEP(msg0, msg1, msg2, msg3, 32);
        SHANI_STEP(msg1, msg2, msg3, msg0, 36);
        SHANI_STEP(msg2, msg3, msg0, msg1, 40);
        SHANI_STEP(msg3, msg0, msg1, msg2, 44);
        SHANI_STEP(msg0, msg1, msg2, msg3, 48);
#undef SHANI_STEP

        msg    = _mm_add_epi32(msg1, _mm_loadu_si128((const __m128i *)&SHA256_K[52]));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp    = _mm_alignr_epi8(msg1, msg0, 4);
        msg2   = _mm_add_epi32(msg2, tmp);
        msg2   = _mm_sha256msg2_epu32(msg2, msg1);
        msg    = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        msg    = _mm_add_epi32(msg2, _mm_loadu_si128((const __m128i *)&SHA256_K[56]));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp    = _mm_alignr_epi8(msg2, msg1, 4);
        msg3   = _mm_add_epi32(msg3, tmp);
        msg3   = _mm_sha256msg2_epu32(msg3, msg2);
        msg    = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        msg    = _mm_add_epi32(msg3, _mm_loadu_si128((const __m128i *)&SHA256_K[60]));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg    = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        state0 = _mm_add_epi32(state0, abefSave);
        state1 = _mm_add_epi32(state1, cdghSave);
    }

    tmp    = _mm_shuffle_epi32(state0, 0x1B);
    state1 = _mm_shuffle_epi32(state1, 0xB1);
    state0 = _mm_blend_epi16(tmp, state1, 0xF0);
    state1 = _mm_alignr_epi8(state1, tmp, 8);
    _mm_storeu_si128((__m128i *)&state[0], state0);
    _mm_storeu_si128((__m128i *)&state[4], state1);
}
#endif

static void compressBlocks(const Sha256Ctx *ctx, uint32_t state[8], const uint8_t *blk, size_t nBlocks) {
#if defined(__x86_64__)
    if (ctx->useHw) {
        compressBlocksShaNi(state, blk, nBlocks);
        return;
    }
#else
    (void)ctx;
#endif
    compressBlocksScalar(state, blk, nBlocks);
}

void sha256Init(Sha256Ctx *ctx, bool allowHw) {
    memcpy(ctx->state, SHA256_IV, sizeof(SHA256_IV));
    ctx->totalBytes = 0;
    ctx->bufLen = 0;
    ctx->useHw = allowHw && sha256HasHw();
    ctx->overflow = false;
}

void sha256Update(Sha256Ctx *ctx, const void *data, size_t len) {
    const uint64_t maxBytes = (UINT64_MAX >> 3);
    if (ctx->overflow || (uint64_t)len > maxBytes - ctx->totalBytes) {
        ctx->overflow = true;
        return;
    }
    const uint8_t *p = (const uint8_t *)data;
    ctx->totalBytes += (uint64_t)len;

    if (ctx->bufLen > 0) {
        size_t need = 64u - ctx->bufLen;
        if (len < need) {
            memcpy(ctx->buf + ctx->bufLen, p, len);
            ctx->bufLen += (uint32_t)len;
            return;
        }
        memcpy(ctx->buf + ctx->bufLen, p, need);
        compressBlocks(ctx, ctx->state, ctx->buf, 1);
        p += need;
        len -= need;
        ctx->bufLen = 0;
    }

    if (len >= 64u) {
        size_t nBlk = len / 64u;
        compressBlocks(ctx, ctx->state, p, nBlk);
        p += nBlk * 64u;
        len -= nBlk * 64u;
    }

    if (len > 0) {
        memcpy(ctx->buf, p, len);
        ctx->bufLen = (uint32_t)len;
    }
}

int sha256Final(Sha256Ctx *ctx, uint8_t out[VELA_HASH_BYTES]) {
    if (ctx->overflow) {
        memset(out, 0, VELA_HASH_BYTES);
        return -1;
    }
    uint64_t bits = ctx->totalBytes * 8ULL;
    ctx->buf[ctx->bufLen++] = 0x80u;
    if (ctx->bufLen > 56u) {
        memset(ctx->buf + ctx->bufLen, 0, 64u - ctx->bufLen);
        compressBlocks(ctx, ctx->state, ctx->buf, 1);
        ctx->bufLen = 0;
    }
    memset(ctx->buf + ctx->bufLen, 0, 56u - ctx->bufLen);
    storeBe32(ctx->buf + 56, (uint32_t)(bits >> 32));
    storeBe32(ctx->buf + 60, (uint32_t)(bits & 0xFFFFFFFFu));
    compressBlocks(ctx, ctx->state, ctx->buf, 1);

    for (int i = 0; i < 8; i++) storeBe32(out + i * 4, ctx->state[i]);
    return 0;
}

void sha256Scalar(const void *data, size_t len, uint8_t out[VELA_HASH_BYTES]) {
    Sha256Ctx ctx;
    sha256Init(&ctx, false);
    sha256Update(&ctx, data, len);
    sha256Final(&ctx, out);
}

void sha256Hash(const void *data, size_t len, uint8_t out[VELA_HASH_BYTES]) {
    Sha256Ctx ctx;
    sha256Init(&ctx, true);
    sha256Update(&ctx, data, len);
    sha256Final(&ctx, out);
}

bool sha256Equal(const uint8_t a[VELA_HASH_BYTES], const uint8_t b[VELA_HASH_BYTES]) {
    volatile uint8_t diff = 0;
    for (int i = 0; i < VELA_HASH_BYTES; i++) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0;
}

void sha256AnchorHash(const void *data, size_t len, uint8_t out[VELA_HASH_BYTES]) {
    uint8_t dom = 0x02u;
    Sha256Ctx ctx;
    sha256Init(&ctx, true);
    sha256Update(&ctx, &dom, 1);
    sha256Update(&ctx, data, len);
    sha256Final(&ctx, out);
}

void merkleLeafHash(uint64_t pageIdx, const uint8_t page[VELA_PAGE_BYTES], uint8_t out[VELA_HASH_BYTES]) {
    uint8_t prefix[9];
    prefix[0] = 0x00u;
    storeLe64(prefix + 1, pageIdx);

    Sha256Ctx ctx;
    sha256Init(&ctx, true);
    sha256Update(&ctx, prefix, sizeof(prefix));
    sha256Update(&ctx, page, VELA_PAGE_BYTES);
    sha256Final(&ctx, out);
}

void merkleNodeHash(const uint8_t left[VELA_HASH_BYTES], const uint8_t right[VELA_HASH_BYTES],
                    uint8_t out[VELA_HASH_BYTES]) {
    uint8_t buf[1 + 2 * VELA_HASH_BYTES];
    buf[0] = 0x01u;
    memcpy(buf + 1, left, VELA_HASH_BYTES);
    memcpy(buf + 1 + VELA_HASH_BYTES, right, VELA_HASH_BYTES);
    sha256Hash(buf, sizeof(buf), out);
}

static inline uint64_t largestPow2Less(uint64_t n) {
    uint32_t bit = 63u - (uint32_t)__builtin_clzll(n - 1ULL);
    return 1ULL << bit;
}

static void merkleSubtreeHash(const MerkleTree *tree, uint64_t lo, uint64_t hi,
                              uint8_t out[VELA_HASH_BYTES]) {
    uint64_t len = hi - lo;
    if ((len & (len - 1ULL)) == 0 && (lo & (len - 1ULL)) == 0) {
        uint32_t lvl = (uint32_t)__builtin_ctzll(len);
        memcpy(out, tree->levels[lvl][lo >> lvl], VELA_HASH_BYTES);
        return;
    }

    uint8_t peaks[VELA_MAX_MERKLE_DEPTH][VELA_HASH_BYTES];
    uint32_t nPeaks = 0;
    uint64_t cur = lo;
    while (cur < hi) {
        uint64_t rem = hi - cur;
        uint64_t k = (rem == 1ULL) ? 1ULL
                   : (((rem & (rem - 1ULL)) == 0) ? rem : largestPow2Less(rem));
        uint32_t lvl = (uint32_t)__builtin_ctzll(k);
        memcpy(peaks[nPeaks++], tree->levels[lvl][cur >> lvl], VELA_HASH_BYTES);
        cur += k;
    }

    uint8_t acc[VELA_HASH_BYTES];
    memcpy(acc, peaks[nPeaks - 1], VELA_HASH_BYTES);
    for (int i = (int)nPeaks - 2; i >= 0; i--) {
        uint8_t next[VELA_HASH_BYTES];
        merkleNodeHash(peaks[i], acc, next);
        memcpy(acc, next, VELA_HASH_BYTES);
    }
    memcpy(out, acc, VELA_HASH_BYTES);
}

int merkleBuild(const uint8_t (*leaves)[VELA_HASH_BYTES], uint64_t nPages, MerkleTree *out) {
    if (!leaves || !out || nPages == 0 || nPages > VELA_MAX_MERKLE_PAGES) return -1;
    memset(out, 0, sizeof(*out));
    out->nPages = nPages;

    uint64_t cnt = nPages;
    uint32_t lvl = 0;
    while (cnt > 0 && lvl < VELA_MAX_MERKLE_DEPTH) {
        if (cnt > (uint64_t)SIZE_MAX / VELA_HASH_BYTES) {
            merkleDestroy(out);
            return -1;
        }
        out->levels[lvl] = malloc((size_t)cnt * VELA_HASH_BYTES);
        if (!out->levels[lvl]) {
            merkleDestroy(out);
            return -1;
        }
        out->levelCnt[lvl] = cnt;
        if (lvl == 0) {
            memcpy(out->levels[0], leaves, (size_t)cnt * VELA_HASH_BYTES);
        } else {
            for (uint64_t i = 0; i < cnt; i++) {
                merkleNodeHash(out->levels[lvl - 1][2 * i],
                               out->levels[lvl - 1][2 * i + 1],
                               out->levels[lvl][i]);
            }
        }
        lvl++;
        cnt >>= 1;
    }
    out->nLevels = lvl;
    merkleSubtreeHash(out, 0, nPages, out->root);
    return 0;
}

void merkleDestroy(MerkleTree *tree) {
    if (!tree) return;
    for (uint32_t i = 0; i < VELA_MAX_MERKLE_DEPTH; i++) {
        free(tree->levels[i]);
        tree->levels[i] = NULL;
    }
    memset(tree, 0, sizeof(*tree));
}

int merkleExtractProof(const MerkleTree *tree, uint64_t leafIdx, MerkleProof *out) {
    if (!tree || !out || tree->nPages == 0 || leafIdx >= tree->nPages) return -1;
    memset(out, 0, sizeof(*out));
    out->leafIdx = leafIdx;
    out->nPages  = tree->nPages;

    uint8_t topDown[VELA_MAX_MERKLE_DEPTH][VELA_HASH_BYTES];
    uint32_t depth = 0;
    uint64_t lo = 0, hi = tree->nPages;
    while (hi - lo > 1ULL) {
        if (depth >= VELA_MAX_MERKLE_DEPTH) return -1;
        uint64_t k = largestPow2Less(hi - lo);
        if (leafIdx < lo + k) {
            merkleSubtreeHash(tree, lo + k, hi, topDown[depth++]);
            hi = lo + k;
        } else {
            merkleSubtreeHash(tree, lo, lo + k, topDown[depth++]);
            lo = lo + k;
        }
    }

    out->len = depth;
    for (uint32_t i = 0; i < depth; i++) {
        memcpy(out->siblings[i], topDown[depth - 1u - i], VELA_HASH_BYTES);
    }
    return 0;
}

bool merkleVerifyProof(const uint8_t leafHash[VELA_HASH_BYTES], uint64_t expectedIdx,
                       uint64_t expectedNPages, const MerkleProof *proof,
                       const uint8_t expectedRoot[VELA_HASH_BYTES]) {
    if (!leafHash || !proof || !expectedRoot || expectedNPages == 0 ||
        expectedIdx >= expectedNPages || proof->leafIdx != expectedIdx ||
        proof->nPages != expectedNPages || proof->len > VELA_MAX_MERKLE_DEPTH) {
        return false;
    }

    uint8_t rightSib[VELA_MAX_MERKLE_DEPTH];
    uint32_t depth = 0;
    uint64_t lo = 0, hi = expectedNPages;
    while (hi - lo > 1ULL) {
        if (depth >= VELA_MAX_MERKLE_DEPTH) return false;
        uint64_t k = largestPow2Less(hi - lo);
        if (expectedIdx < lo + k) {
            rightSib[depth++] = 1u;
            hi = lo + k;
        } else {
            rightSib[depth++] = 0u;
            lo = lo + k;
        }
    }
    if (proof->len != depth) return false;

    uint8_t cur[VELA_HASH_BYTES];
    memcpy(cur, leafHash, VELA_HASH_BYTES);
    for (uint32_t i = 0; i < depth; i++) {
        uint8_t next[VELA_HASH_BYTES];
        uint32_t d = depth - 1u - i;
        if (rightSib[d]) {
            merkleNodeHash(cur, proof->siblings[i], next);
        } else {
            merkleNodeHash(proof->siblings[i], cur, next);
        }
        memcpy(cur, next, VELA_HASH_BYTES);
    }
    return sha256Equal(cur, expectedRoot);
}

bool merkleVerifyAligned64(const MerkleTree *tree, uint64_t startPage,
                           const uint8_t *slotData, const uint8_t expectedRoot[VELA_HASH_BYTES]) {
    if (!tree || !slotData || !expectedRoot || tree->nPages < 64ULL ||
        (startPage & 63ULL) != 0 || startPage > tree->nPages - 64ULL) {
        return false;
    }

    /* Hash 64 leaves and fold bottom-up into one level-6 subtree root (63 node hashes). */
    uint8_t cur[64][VELA_HASH_BYTES];
    for (uint32_t i = 0; i < 64u; i++) {
        merkleLeafHash(startPage + (uint64_t)i, slotData + (size_t)i * VELA_PAGE_BYTES, cur[i]);
    }
    for (uint32_t span = 64u; span > 1u; span >>= 1) {
        uint32_t half = span >> 1;
        for (uint32_t i = 0; i < half; i++) {
            uint8_t next[VELA_HASH_BYTES];
            merkleNodeHash(cur[2u * i], cur[2u * i + 1u], next);
            memcpy(cur[i], next, VELA_HASH_BYTES);
        }
    }

    /* Walk top-down RFC 9162 path down to the aligned [startPage, startPage+64) node and verify to expectedRoot. */
    uint8_t sibs[VELA_MAX_MERKLE_DEPTH][VELA_HASH_BYTES];
    uint8_t rightSib[VELA_MAX_MERKLE_DEPTH];
    uint32_t depth = 0;
    uint64_t lo = 0, hi = tree->nPages;
    while (lo != startPage || hi != startPage + 64ULL) {
        if (hi - lo <= 64ULL || depth >= VELA_MAX_MERKLE_DEPTH) return false;
        uint64_t k = largestPow2Less(hi - lo);
        if (startPage < lo + k) {
            merkleSubtreeHash(tree, lo + k, hi, sibs[depth]);
            rightSib[depth++] = 1u;
            hi = lo + k;
        } else {
            merkleSubtreeHash(tree, lo, lo + k, sibs[depth]);
            rightSib[depth++] = 0u;
            lo = lo + k;
        }
    }

    uint8_t acc[VELA_HASH_BYTES];
    memcpy(acc, cur[0], VELA_HASH_BYTES);
    for (int d = (int)depth - 1; d >= 0; d--) {
        uint8_t next[VELA_HASH_BYTES];
        if (rightSib[d]) merkleNodeHash(acc, sibs[d], next);
        else             merkleNodeHash(sibs[d], acc, next);
        memcpy(acc, next, VELA_HASH_BYTES);
    }
    return sha256Equal(acc, expectedRoot);
}
