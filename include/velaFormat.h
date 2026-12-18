#ifndef VELA_FORMAT_H
#define VELA_FORMAT_H

#include "velaShaNi.h"
#include "velaTypes.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    VELA_META_VERSION = 2,
    VELA_FMT_INT4     = 1,
    VELA_FMT_INT8     = 2
};

/* Little-endian v2 metadata header (192 bytes).
   anchorHash = SHA-256(0x02 || bytes[0..159]) is the single 32-byte pinned trust anchor
   binding fmt, dim, nVecs, nPages, scale, merkleRoot, idxHash, and docsHash together. */
typedef struct {
    uint8_t  magic[4];      /* "VELA" */
    uint32_t version;       /* 2 */
    uint32_t fmt;           /* VELA_FMT_INT4 or VELA_FMT_INT8 */
    uint32_t dim;           /* 8..768, multiple of 8 */
    uint32_t vecsPerPage;   /* floor(4096 / vecBytes) */
    uint32_t flags;         /* must be 0 */
    uint64_t nVecs;
    uint64_t nPages;
    float    scale;         /* positive quantization scale */
    uint32_t pad0;          /* must be 0 */
    uint8_t  rootHash[VELA_HASH_BYTES];   /* RFC 9162 Merkle root over nPages leaves */
    uint8_t  idxHash[VELA_HASH_BYTES];    /* SHA-256 of .vidx (all-0 if unindexed) */
    uint8_t  docsHash[VELA_HASH_BYTES];   /* SHA-256 of .vdocs (all-0 if no doc map) */
    uint8_t  reserved[16];                /* must be 0; covered by anchorHash */
    uint8_t  anchorHash[VELA_HASH_BYTES]; /* SHA-256(0x02 || bytes[0..159]) */
} VelaMetaHdr;

_Static_assert(sizeof(VelaMetaHdr) == 192, "VelaMetaHdr v2 must be 192B");
_Static_assert(offsetof(VelaMetaHdr, anchorHash) == 160, "anchorHash must follow bytes [0..159]");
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
    uint32_t dim;
    float    scale;
    double   elapsedSec;
    double   packMiBS;
    uint8_t  rootHash[VELA_HASH_BYTES];
    uint8_t  anchorHash[VELA_HASH_BYTES];
} VelaPackStats;

uint32_t velaVecBytes(uint32_t fmt, uint32_t dim);
uint32_t velaVecsPerPage(uint32_t fmt, uint32_t dim);
bool     velaDimValid(uint32_t fmt, uint32_t dim);

void velaPackInt4VecDim(const int8_t *src, uint32_t dim, uint8_t *dst);
void velaUnpackInt4VecDim(const uint8_t *src, uint32_t dim, int8_t *dst);
void velaPackInt4Vec(const int8_t src[VELA_VEC_DIM], uint8_t dst[VELA_BYTES_VEC_INT4]);
void velaUnpackInt4Vec(const uint8_t src[VELA_BYTES_VEC_INT4], int8_t dst[VELA_VEC_DIM]);

void velaQuantizeF32ToInt4(const float *src, uint32_t dim, float scale, uint8_t *dst);
void velaQuantizeF32ToInt8(const float *src, uint32_t dim, float scale, int8_t *dst);

/* Compute calibrated symmetric quantization scale over nVecs x dim float32 array. */
float velaCalibrateScaleF32(const float *vecs, uint64_t nVecs, uint32_t dim, uint32_t fmt);

/* Pack raw float32 array [nVecs x dim] into v2 .vshard + .vmeta (with optional idxHash/docsHash). */
int velaPackFromF32(const char *prefix, uint32_t fmt, uint32_t dim, const float *vecs,
                    uint64_t nVecs, float scaleOpt,
                    const uint8_t *idxHashOpt, const uint8_t *docsHashOpt,
                    VelaPackStats *outStats);

/* Import standard .fvecs binary file into v2 .vshard + .vmeta. */
int velaPackFromFvecs(const char *fvecsPath, const char *outPrefix, uint32_t fmt,
                      uint64_t maxVecsOpt, VelaPackStats *outStats);

/* Synthetic deterministic generator (arbitrary valid dim; 128-d wrapper kept for existing callers). */
int velaPackGenerateDim(const char *prefix, uint32_t fmt, uint32_t dim, uint64_t nVecs,
                        uint64_t seed, VelaPackStats *outStats);
int velaPackGenerate(const char *prefix, uint32_t fmt, uint64_t nVecs, uint64_t seed,
                     VelaPackStats *outStats);

/* Load and authenticate v2 .vmeta. Pass non-NULL expectedAnchorOpt to pin the full header+root anchor. */
int  velaMetaLoad(const char *metaPath, const uint8_t *expectedAnchorOpt, VelaMeta *out);
void velaMetaDestroy(VelaMeta *meta);

/* Update idxHash / docsHash inside an existing .vmeta atomically and return new anchorHash. */
int velaMetaBindSidecars(const char *metaPath, const uint8_t *idxHashOpt,
                         const uint8_t *docsHashOpt, uint8_t outAnchor[VELA_HASH_BYTES]);

/* Hash an arbitrary file with SHA-NI (used for .vidx and .vdocs binding). */
int velaHashFile(const char *path, uint8_t outHash[VELA_HASH_BYTES]);

int  velaShardCheckFdSize(int shardFd, const VelaMeta *meta);
int  velaShardCheckSize(const char *shardPath, const VelaMeta *meta);
void velaHashToHex(const uint8_t hash[VELA_HASH_BYTES], char out[65]);
int  velaHexToHash(const char *hex, uint8_t out[VELA_HASH_BYTES]);

#endif
