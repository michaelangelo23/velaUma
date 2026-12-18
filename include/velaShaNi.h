#ifndef VELA_SHA_NI_H
#define VELA_SHA_NI_H

#include "velaTypes.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    VELA_HASH_BYTES       = 32,
    VELA_MAX_MERKLE_DEPTH = 64,
    VELA_MAX_MERKLE_PAGES = (1ULL << 26) /* 67M pages = 256 GiB shard cap */
};

typedef struct {
    uint32_t state[8];
    uint64_t totalBytes;
    uint8_t  buf[64];
    uint32_t bufLen;
    bool     useHw;
    bool     overflow;
} Sha256Ctx;

typedef struct {
    uint64_t nPages;
    uint32_t nLevels;
    uint64_t levelCnt[VELA_MAX_MERKLE_DEPTH];
    uint8_t (*levels[VELA_MAX_MERKLE_DEPTH])[VELA_HASH_BYTES];
    uint8_t  root[VELA_HASH_BYTES];
} MerkleTree;

typedef struct {
    uint64_t leafIdx;
    uint64_t nPages;
    uint32_t len;
    uint32_t pad;
    uint8_t  siblings[VELA_MAX_MERKLE_DEPTH][VELA_HASH_BYTES];
} MerkleProof;

/* Runtime CPU feature check for x86 SHA-NI + SSSE3 + SSE4.1. */
bool sha256HasHw(void);

/* One-shot SHA-256 (hardware SHA-NI when available, scalar reference otherwise). */
void sha256Scalar(const void *data, size_t len, uint8_t out[VELA_HASH_BYTES]);
void sha256Hash(const void *data, size_t len, uint8_t out[VELA_HASH_BYTES]);

/* Streaming SHA-256 API (sets ctx->overflow if message exceeds 2^61 - 1 bytes). */
void sha256Init(Sha256Ctx *ctx, bool allowHw);
void sha256Update(Sha256Ctx *ctx, const void *data, size_t len);
int  sha256Final(Sha256Ctx *ctx, uint8_t out[VELA_HASH_BYTES]);

/* Constant-time 32-byte digest comparison (returns true if equal). */
bool sha256Equal(const uint8_t a[VELA_HASH_BYTES], const uint8_t b[VELA_HASH_BYTES]);

/* Position-bound leaf hash: SHA-256(0x00 || LE64(pageIdx) || page[4096]).
   Note: intentionally binds pageIdx into the leaf to defeat page-swap attacks;
   internal nodes follow RFC 9162 section 2.1: SHA-256(0x01 || left || right). */
void merkleLeafHash(uint64_t pageIdx, const uint8_t page[VELA_PAGE_BYTES], uint8_t out[VELA_HASH_BYTES]);
void merkleNodeHash(const uint8_t left[VELA_HASH_BYTES], const uint8_t right[VELA_HASH_BYTES], uint8_t out[VELA_HASH_BYTES]);

/* RFC 9162 section 2.1 binary Merkle tree (exact largest-power-of-two split). */
int  merkleBuild(const uint8_t (*leaves)[VELA_HASH_BYTES], uint64_t nPages, MerkleTree *out);
void merkleDestroy(MerkleTree *tree);
int  merkleExtractProof(const MerkleTree *tree, uint64_t leafIdx, MerkleProof *out);

/* Verify inclusion proof binding caller-supplied (expectedIdx, expectedNPages, expectedRoot). */
bool merkleVerifyProof(const uint8_t leafHash[VELA_HASH_BYTES], uint64_t expectedIdx,
                       uint64_t expectedNPages, const MerkleProof *proof,
                       const uint8_t expectedRoot[VELA_HASH_BYTES]);

/* Fast 64-page aligned subtree batch verify: 13.5x fewer internal node hashes with identical root binding. */
bool merkleVerifyAligned64(const MerkleTree *tree, uint64_t startPage,
                           const uint8_t *slotData, const uint8_t expectedRoot[VELA_HASH_BYTES]);

/* Domain-separated v2 trust anchor hash: SHA-256(0x02 || data[0..len-1]). */
void sha256AnchorHash(const void *data, size_t len, uint8_t out[VELA_HASH_BYTES]);

#endif
