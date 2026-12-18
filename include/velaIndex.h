#ifndef VELA_INDEX_H
#define VELA_INDEX_H

#include "velaFormat.h"
#include "velaTypes.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    VELA_IDX_VERSION       = 2,
    VELA_INDEX_MAX_BUCKETS = 1024,
    VELA_METRIC_L2         = 1
};

/* Little-endian v2 .vidx routing header (64 bytes).
   VelaMetaHdr.idxHash = SHA-256(routingBlock), where:
     routingBlock = VelaIdxHdr || centroids[nBuckets * dim] || ranges[nBuckets]
   and origIdsHash inside VelaIdxHdr commits to SHA-256(origIds[nVecs]) trailing in .vidx.
   This keeps full IVF routing proofs in .vprf compact (~130 KiB) while authenticating origIds too. */
typedef struct {
    uint8_t  magic[4];      /* "VIDX" */
    uint32_t version;       /* 2 */
    uint32_t fmt;           /* VELA_FMT_INT4 or VELA_FMT_INT8 */
    uint32_t dim;           /* 128..768 */
    uint32_t nBuckets;      /* 1..VELA_INDEX_MAX_BUCKETS */
    uint32_t metric;        /* VELA_METRIC_L2 */
    uint64_t nVecs;
    uint64_t nPages;
    uint8_t  origIdsHash[VELA_HASH_BYTES]; /* SHA-256 of uint32_t origIds[nVecs] */
    uint8_t  reserved[8];                  /* must be 0; total = 80? Check static assert below! */
} VelaIdxHdr;

_Static_assert(sizeof(VelaIdxHdr) == 80, "VelaIdxHdr must be 80B");
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "VelaIdxHdr requires little-endian host");
#endif

typedef struct {
    uint32_t startPage;     /* inclusive page index in cluster-packed .vshard */
    uint32_t endPage;       /* exclusive page index (startPage == endPage => empty bucket) */
} VelaBucketRange;

_Static_assert(sizeof(VelaBucketRange) == 8, "VelaBucketRange must be 8B");

typedef struct {
    VelaIdxHdr       hdr;
    float           *centroids;    /* nBuckets * dim floats (in quantized coordinate space) */
    VelaBucketRange *ranges;       /* nBuckets contiguous page ranges (cluster-packed mode) */
    uint32_t        *origIds;      /* nVecs mapping packedId -> original input vector/chunk ID */
    /* Legacy non-clustered mode fields (used only by velaIndexBuildFromShard) */
    uint32_t        *bucketOff;
    uint64_t        *pageIds;
    bool             clusterPacked;
    uint8_t          routingHash[VELA_HASH_BYTES]; /* SHA-256 of routing block */
    size_t           ramBytes;
} VelaIndex;

/* Size in bytes of the compact routing block (VelaIdxHdr + centroids + ranges). */
size_t velaIndexRoutingBytes(uint32_t nBuckets, uint32_t dim);

/* Serialize routing block into caller-supplied buffer of size velaIndexRoutingBytes(). */
int velaIndexSerializeRouting(const VelaIndex *idx, uint8_t *outBuf, size_t bufBytes);

/* Parse & validate a routing block (used both by velaIndexLoad and offline .vprf verifier).
   Does NOT require origIds; checks SHA-256(buf) == expectedIdxHash if non-NULL. */
int velaIndexParseRouting(const uint8_t *buf, size_t bufBytes,
                          const uint8_t *expectedIdxHashOpt,
                          VelaIndex *out);

/* Build cluster-packed Lloyd's k-means IVF from float32 vectors [nVecs x dim].
   Writes:
     - PREFIX.vshard (physically cluster-packed pages, zero dummy rows)
     - PREFIX.vidx   (v2 routing block + origIds map)
     - PREFIX.vmeta  (v2 meta binding rootHash, idxHash, and optional docsHash into anchorHash)
   Optionally returns loaded VelaIndex and VelaPackStats. */
int velaIndexPackClusteredF32(const char *prefix, uint32_t fmt, uint32_t dim,
                              const float *vecs, uint64_t nVecs, float scaleOpt,
                              uint32_t nBuckets, uint32_t nIters,
                              const uint8_t *docsHashOpt,
                              VelaIndex *outIdxOpt, VelaPackStats *outStatsOpt);

/* Load and cryptographically verify .vidx against meta->hdr.idxHash (and internal origIdsHash). */
int velaIndexLoad(const char *idxPath, const VelaMeta *meta, VelaIndex *out);

/* Legacy in-RAM page-centroid IVF builder from an existing unclustered .vshard (supports dim 128..768). */
int  velaIndexBuildFromShard(const char *shardPath, const VelaMeta *meta,
                             uint32_t nBuckets, VelaIndex *out);

void velaIndexDestroy(VelaIndex *idx);

/* Select frozen, sorted, unique candidate pages from the top nProbe coarse buckets.
   Deterministic across CPU/GPU/offline replay (decodes quantized queryVec to float). */
int velaIndexSelectPages(const VelaIndex *idx, const uint8_t *queryVec, uint32_t nProbe,
                         uint64_t *outPages, uint32_t maxPages, uint32_t *outCount);

/* Map packed shard vector ID back to original input vector/chunk ID (identity if no origIds). */
uint64_t velaIndexOrigId(const VelaIndex *idx, uint64_t packedId);

#endif
