#ifndef VELA_SHA_NI_H
#define VELA_SHA_NI_H

#include "velaTypes.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    VELA_HASH_BYTES = 32,
    VELA_MAX_MERKLE_DEPTH = 64
};

typedef struct {
    uint32_t state[8];
    uint64_t totalBytes;
    uint8_t  buf[64];
    uint32_t bufLen;
    bool     useHw;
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

/* Streaming SHA-256 API. */
void sha256Init(Sha256Ctx *ctx, bool allowHw);
void sha256Update(Sha256Ctx *ctx, const void *data, size_t len);
void sha256Final(Sha256Ctx *ctx, uint8_t out[VELA_HASH_BYTES]);

/* Constant-time 32-byte digest comparison (returns true if equal). */
bool sha256Equal(const uint8_t a[VELA_HASH_BYTES], const uint8_t b[VELA_HASH_BYTES]);

/* RFC 9162 domain-separated leaf and internal node hashes. */
void merkleLeafHash(uint64_t pageIdx, const uint8_t page[VELA_PAGE_BYTES], uint8_t out[VELA_HASH_BYTES]);
void merkleNodeHash(const uint8_t left[VELA_HASH_BYTES], const uint8_t right[VELA_HASH_BYTES], uint8_t out[VELA_HASH_BYTES]);

/* RFC 9162 section 2.1 binary Merkle tree (exact largest-power-of-two split). */
int  merkleBuild(const uint8_t (*leaves)[VELA_HASH_BYTES], uint64_t nPages, MerkleTree *out);
void merkleDestroy(MerkleTree *tree);
int  merkleExtractProof(const MerkleTree *tree, uint64_t leafIdx, MerkleProof *out);
bool merkleVerifyProof(const uint8_t leafHash[VELA_HASH_BYTES], const MerkleProof *proof,
                       const uint8_t expectedRoot[VELA_HASH_BYTES]);

#endif
