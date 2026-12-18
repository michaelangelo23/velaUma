#ifndef VELA_FORMAT_H
#define VELA_FORMAT_H

#include "velaShaNi.h"
#include "velaTypes.h"
#include <stdbool.h>
#include <stdint.h>

enum {
    VELA_META_VERSION = 1,
    VELA_FMT_INT4     = 1,
    VELA_FMT_INT8     = 2
};

/* Little-endian on-disk metadata header (128 bytes); hdrHash covers bytes [0..95]. */
typedef struct {
    uint8_t  magic[4];      /* "VELA" */
    uint32_t version;       /* 1 */
    uint32_t fmt;           /* VELA_FMT_INT4 or VELA_FMT_INT8 */
    uint32_t dim;           /* 128 */
    uint32_t vecsPerPage;   /* 64 (INT4) or 32 (INT8) */
    uint32_t flags;         /* must be 0 */
    uint64_t nVecs;
    uint64_t nPages;
    float    scale;
    uint32_t pad0;          /* must be 0 */
    uint8_t  rootHash[VELA_HASH_BYTES];
    uint8_t  reserved[16];  /* must be 0; included in hdrHash */
    uint8_t  hdrHash[VELA_HASH_BYTES]; /* SHA-256 over bytes [0..95] */
} VelaMetaHdr;

_Static_assert(sizeof(VelaMetaHdr) == 128, "VelaMetaHdr must be 128B");
_Static_assert(offsetof(VelaMetaHdr, hdrHash) == 96, "hdrHash must follow bytes [0..95]");
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "velaUma format requires little-endian host");
#endif

typedef struct {
    VelaMetaHdr hdr;
    MerkleTree  tree;
} VelaMeta;

typedef struct {
    uint64_t nVecs;
    uint64_t nPages;
    uint64_t shardBytes;
    double   elapsedSec;
    double   packMiBS;
    uint8_t  rootHash[VELA_HASH_BYTES];
} VelaPackStats;

void velaPackInt4Vec(const int8_t src[VELA_VEC_DIM], uint8_t dst[VELA_BYTES_VEC_INT4]);
void velaUnpackInt4Vec(const uint8_t src[VELA_BYTES_VEC_INT4], int8_t dst[VELA_VEC_DIM]);

/* Build deterministic quantized .vshard + .vmeta atomically via tmp + rename. */
int velaPackGenerate(const char *prefix, uint32_t fmt, uint64_t nVecs, uint64_t seed,
                     VelaPackStats *outStats);

/* Load and authenticate .vmeta. Pass non-NULL expectedRootOpt to enforce an out-of-band pinned root. */
int  velaMetaLoad(const char *metaPath, const uint8_t *expectedRootOpt, VelaMeta *out);
void velaMetaDestroy(VelaMeta *meta);

/* Verify open shard FD (or path) size matches meta->hdr.nPages * 4096. */
int velaShardCheckFdSize(int shardFd, const VelaMeta *meta);
int velaShardCheckSize(const char *shardPath, const VelaMeta *meta);

/* Hex encoding/decoding helpers for 32-byte SHA-256 digests. */
void velaHashToHex(const uint8_t hash[VELA_HASH_BYTES], char out[65]);
int  velaHexToHash(const char *hex, uint8_t out[VELA_HASH_BYTES]);

#endif
