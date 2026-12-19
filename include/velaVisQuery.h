#ifndef VELA_VIS_QUERY_H
#define VELA_VIS_QUERY_H

#include "velaShaNi.h"

#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
    uint32_t index;
    uint64_t origId;
    bool     isVis;
    float    cosEst;
    float    rrfScore;
} VelaRrfItem;

int velaVisCenterQuery(const float *raw, uint32_t dim, float *out);

int velaVisQuantizeQuery(const float *vec, uint32_t dim, float docScale,
                         int8_t *outQ, float *outQueryScale,
                         uint32_t *outClampedDims);

float velaVisCosEst(int32_t rawDotScore, float queryScale, float docScale);

uint32_t velaRrfFuse(const uint64_t *textOrigIds, uint32_t nText,
                     const uint64_t *visOrigIds, const float *visCosEst,
                     uint32_t nVis, float visCosTau, uint32_t rrfK,
                     float wText, float wVis, VelaRrfItem *out,
                     uint32_t maxOut);

uint32_t velaRrfFuseKeyed(const uint64_t *textOrigIds,
                          const uint64_t *textKeysOpt, uint32_t nText,
                          const uint64_t *visOrigIds,
                          const uint64_t *visKeysOpt, const float *visCosEst,
                          uint32_t nVis, float visCosTau, uint32_t rrfK,
                          float wText, float wVis, VelaRrfItem *out,
                          uint32_t maxOut);

void velaStripProvenance(const char *snippet, char *outDisplay, size_t cap,
                         char outPdfSha[65], char outImgSha[65]);

int velaOpenPdfPageFd(int pdfFd, uint32_t page,
                      volatile sig_atomic_t *cancelFlag, FILE *outStream);

int velaOpenVisualVerifyFd(int pdfFd, uint32_t page, const char *rawSnippet,
                           volatile sig_atomic_t *cancelFlag, FILE *outStream);

#endif
