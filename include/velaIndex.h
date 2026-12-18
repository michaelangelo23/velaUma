#ifndef VELA_INDEX_H
#define VELA_INDEX_H

#include "velaFormat.h"
#include "velaTypes.h"
#include <stddef.h>
#include <stdint.h>

enum {
    VELA_INDEX_MAX_BUCKETS = 1024
};

/* Lightweight in-RAM coarse page-centroid IVF index (fits in < 1 MiB for 1M INT4 vectors). */
typedef struct {
    uint32_t  fmt;
    uint32_t  nBuckets;
    uint64_t  nPages;
    float    *centroids;       /* nBuckets x 128 floats */
    uint32_t *bucketOff;       /* nBuckets + 1 offsets into pageIds */
    uint64_t *pageIds;         /* nPages unique page indices grouped by bucket */
    size_t    ramBytes;
} VelaIndex;

/* Build coarse page-centroid IVF index directly from an authenticated .vshard. */
int  velaIndexBuildFromShard(const char *shardPath, const VelaMeta *meta,
                             uint32_t nBuckets, VelaIndex *out);
void velaIndexDestroy(VelaIndex *idx);

/* Select frozen, sorted, unique candidate pages from the top nProbe coarse buckets in RAM. */
int velaIndexSelectPages(const VelaIndex *idx, const uint8_t *queryVec, uint32_t nProbe,
                         uint64_t *outPages, uint32_t maxPages, uint32_t *outCount);

#endif
