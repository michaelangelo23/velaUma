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

typedef struct {
    uint8_t  magic[4];      /* "VELA" */
    uint32_t version;       /* 1 */
    uint32_t fmt;           /* VELA_FMT_INT4 or VELA_FMT_INT8 */
    uint32_t dim;           /* 128 */
    uint32_t vecsPerPage;   /* 64 (INT4) or 32 (INT8) */
    uint32_t flags;         /* 0 */
    uint64_t nVecs;
    uint64_t nPages;
    float    scale;
    uint32_t pad0;
    uint8_t  rootHash[VELA_HASH_BYTES];
    uint8_t  hdrHash[VELA_HASH_BYTES]; /* SHA-256 over bytes [0..79] */
    uint8_t  reserved[16];
} VelaMetaHdr;

_Static_assert(sizeof(VelaMetaHdr) == 128, "VelaMetaHdr must be 128B");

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

/* Pack/unpack 128-d signed INT4 [-8, +7] matching shaders/g4Int4Fp16x2.comp. */
void velaPackInt4Vec(const int8_t src[VELA_VEC_DIM], uint8_t dst[VELA_BYTES_VEC_INT4]);
void velaUnpackInt4Vec(const uint8_t src[VELA_BYTES_VEC_INT4], int8_t dst[VELA_VEC_DIM]);

/* Build deterministic quantized .vshard + .vmeta files with RFC 9162 Merkle tree. */
int velaPackGenerate(const char *prefix, uint32_t fmt, uint64_t nVecs, uint64_t seed,
                     VelaPackStats *outStats);

/* Load and authenticate .vmeta (checks hdrHash and rebuilt RFC 9162 rootHash). */
int  velaMetaLoad(const char *metaPath, VelaMeta *out);
void velaMetaDestroy(VelaMeta *meta);

/* Verify .vshard file size matches meta->hdr.nPages * 4096. */
int velaShardCheckSize(const char *shardPath, const VelaMeta *meta);

/* Format 32-byte hash as 64-char hex string (+ NUL). */
void velaHashToHex(const uint8_t hash[VELA_HASH_BYTES], char out[65]);

#endif
