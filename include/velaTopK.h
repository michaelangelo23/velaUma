#ifndef VELA_TOPK_H
#define VELA_TOPK_H

#include "velaFormat.h"
#include "velaTypes.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    VELA_PROOF_VERSION   = 1,
    VELA_MAX_TOPK        = 256,
    VELA_MAX_PROOF_PAGES = 65536
};

typedef struct {
    RankItem *items;
    uint32_t  cap;
    uint32_t  count;
} VelaTopK;

/* Little-endian offline replay proof bundle header (128 bytes); hdrHash covers [0..95]. */
typedef struct {
    uint8_t  magic[4];      /* "VPRF" */
    uint32_t version;       /* 1 */
    uint32_t fmt;           /* VELA_FMT_INT4 or VELA_FMT_INT8 */
    uint32_t dim;           /* 128 */
    uint32_t k;             /* 1..VELA_MAX_TOPK */
    uint32_t nCandPages;    /* 1..VELA_MAX_PROOF_PAGES */
    uint64_t nVecsTotal;
    uint64_t nPagesTotal;
    uint8_t  rootHash[VELA_HASH_BYTES];
    uint8_t  reserved[24];  /* must be 0; covered by hdrHash */
    uint8_t  hdrHash[VELA_HASH_BYTES]; /* SHA-256 over bytes [0..95] */
} VelaProofHdr;

_Static_assert(sizeof(VelaProofHdr) == 128, "VelaProofHdr must be 128B");
_Static_assert(offsetof(VelaProofHdr, hdrHash) == 96, "VelaProofHdr.hdrHash must be at offset 96");

typedef struct {
    uint32_t fmt;
    uint32_t k;
    uint32_t nCandPages;
    uint64_t nVecsScored;
    double   elapsedMs;
} VelaProofReport;

/* Strict total order: score DESC, docId ASC. */
bool velaRankBetter(const RankItem *a, const RankItem *b);

int  velaTopKInit(VelaTopK *tk, uint32_t k);
void velaTopKReset(VelaTopK *tk);
void velaTopKDestroy(VelaTopK *tk);
void velaTopKPush(VelaTopK *tk, int32_t score, uint64_t docId);
void velaTopKMerge(VelaTopK *dst, const VelaTopK *src);
bool velaTopKEqual(const VelaTopK *a, const VelaTopK *b);

/* Exact CPU reference dot products matching Gate G4 GPU shaders bit-for-bit. */
int32_t velaCpuDotInt4(const uint8_t a[VELA_BYTES_VEC_INT4], const uint8_t b[VELA_BYTES_VEC_INT4]);
int32_t velaCpuDotInt8(const int8_t a[VELA_BYTES_VEC_INT8], const int8_t b[VELA_BYTES_VEC_INT8]);

/* Score all valid rows on one 4096B page for nQueries queries and merge into topKPerQ[]. */
void velaCpuScorePage(uint32_t fmt, const uint8_t page[VELA_PAGE_BYTES], uint64_t pageIdx,
                      uint64_t nVecsTotal, const uint8_t *queries, uint32_t nQueries,
                      VelaTopK *topKPerQ);

/* Write standalone .vprf bundle atomically via PID+seq tmp + rename (pages must be strictly ascending). */
int velaProofWrite(const char *path, const VelaMeta *meta, const uint8_t *queryVec,
                   const uint64_t *sortedPages, const uint8_t (*pageData)[VELA_PAGE_BYTES],
                   uint32_t nCandPages, const VelaTopK *claimedTopK);

/* Offline no-GPU replay verifier: checks pinned root, all Merkle proofs, and bit-exact Top-K. */
int velaProofVerifyOffline(const char *path, const uint8_t pinnedRoot[VELA_HASH_BYTES],
                           VelaProofReport *outReport);

#endif
