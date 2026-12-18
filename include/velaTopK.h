#ifndef VELA_TOPK_H
#define VELA_TOPK_H

#include "velaFormat.h"
#include "velaIndex.h"
#include "velaTypes.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    VELA_PROOF_VERSION   = 2,
    VELA_MAX_TOPK        = 256,
    VELA_MAX_PROOF_PAGES = 65536
};

typedef struct {
    RankItem *items;
    uint32_t  cap;
    uint32_t  count;
} VelaTopK;

/* Little-endian v2 offline replay proof bundle header (192 bytes); anchorHash binds full dataset meta. */
typedef struct {
    uint8_t  magic[4];      /* "VPRF" */
    uint32_t version;       /* 2 */
    uint32_t fmt;           /* VELA_FMT_INT4 or VELA_FMT_INT8 */
    uint32_t dim;           /* 128..768 */
    uint32_t k;             /* 1..VELA_MAX_TOPK */
    uint32_t nCandPages;    /* 1..VELA_MAX_PROOF_PAGES */
    uint64_t nVecsTotal;
    uint64_t nPagesTotal;
    float    scale;
    uint32_t nProbe;        /* 0 if subset-only proof; >0 if full IVF routing + rerank proof */
    uint8_t  rootHash[VELA_HASH_BYTES];
    uint8_t  idxHash[VELA_HASH_BYTES];
    uint8_t  docsHash[VELA_HASH_BYTES];
    uint8_t  reserved[16];  /* must be 0 */
    uint8_t  anchorHash[VELA_HASH_BYTES]; /* matches VelaMetaHdr.anchorHash (0x02 || meta[0..159]) */
} VelaProofHdr;

_Static_assert(sizeof(VelaProofHdr) == 192, "VelaProofHdr v2 must be 192B");
_Static_assert(offsetof(VelaProofHdr, anchorHash) == 160, "VelaProofHdr.anchorHash must be at offset 160");
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "VelaProofHdr requires little-endian host");
#endif

typedef struct {
    uint32_t fmt;
    uint32_t dim;
    uint32_t k;
    uint32_t nProbe;
    uint32_t nCandPages;
    uint64_t nVecsScored;
    bool     ivfVerified;
    double   elapsedMs;
} VelaProofReport;

bool velaRankBetter(const RankItem *a, const RankItem *b);

int  velaTopKInit(VelaTopK *tk, uint32_t k);
void velaTopKReset(VelaTopK *tk);
void velaTopKDestroy(VelaTopK *tk);
void velaTopKPush(VelaTopK *tk, int32_t score, uint64_t docId);
void velaTopKMerge(VelaTopK *dst, const VelaTopK *src);
bool velaTopKEqual(const VelaTopK *a, const VelaTopK *b);

void velaTopKScanContig(VelaTopK *tk, const int32_t *scores, uint32_t n, uint64_t baseDocId);
void velaTopKScanPages(VelaTopK *tk, const int32_t *scores, const uint64_t *pageIds,
                       uint32_t nPages, uint32_t vpp, uint64_t nVecsTotal);

int32_t velaCpuDotInt4Dim(const uint8_t *a, const uint8_t *b, uint32_t dim);
int32_t velaCpuDotInt8Dim(const int8_t *a, const int8_t *b, uint32_t dim);
int32_t velaCpuDotInt4(const uint8_t a[VELA_BYTES_VEC_INT4], const uint8_t b[VELA_BYTES_VEC_INT4]);
int32_t velaCpuDotInt8(const int8_t a[VELA_BYTES_VEC_INT8], const int8_t b[VELA_BYTES_VEC_INT8]);

void velaCpuScorePageDim(uint32_t fmt, uint32_t dim, const uint8_t page[VELA_PAGE_BYTES],
                         uint64_t pageIdx, uint64_t nVecsTotal,
                         const uint8_t *queries, uint32_t nQueries, VelaTopK *topKPerQ);
void velaCpuScorePage(uint32_t fmt, const uint8_t page[VELA_PAGE_BYTES], uint64_t pageIdx,
                      uint64_t nVecsTotal, const uint8_t *queries, uint32_t nQueries,
                      VelaTopK *topKPerQ);

/* Write v2 offline proof. If idxOpt != NULL && nProbeOpt > 0, embeds the authenticated IVF routing block
   so velaProofVerifyOffline cryptographically attests BOTH honest top-nProbe routing AND exact reranking! */
int velaProofWriteEx(const char *path, const VelaMeta *meta,
                     const VelaIndex *idxOpt, uint32_t nProbeOpt,
                     const uint8_t *queryVec,
                     const uint64_t *sortedPages, const uint8_t (*pageData)[VELA_PAGE_BYTES],
                     uint32_t nCandPages, const VelaTopK *claimedTopK);

int velaProofWrite(const char *path, const VelaMeta *meta, const uint8_t *queryVec,
                   const uint64_t *sortedPages, const uint8_t (*pageData)[VELA_PAGE_BYTES],
                   uint32_t nCandPages, const VelaTopK *claimedTopK);

/* Offline no-GPU replay verifier binding v2 pinnedAnchor (commits fmt, dim, nVecs, scale, merkleRoot, idxHash, docsHash).
   If hdr.nProbe > 0, also verifies routing block against idxHash and replays exact top-nProbe page set! */
int velaProofVerifyOffline(const char *path, const uint8_t pinnedAnchor[VELA_HASH_BYTES],
                           const uint8_t *expectedQueryOpt, size_t expectedQueryLen,
                           uint32_t expectedKOpt, VelaProofReport *outReport);

#endif
