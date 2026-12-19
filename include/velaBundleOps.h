#ifndef VELA_BUNDLE_OPS_H
#define VELA_BUNDLE_OPS_H

#include "velaBundle.h"
#include "velaFormat.h"

#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char    *textPrefix;
    const char    *visPrefix;
    const uint8_t *textModelId;
    const uint8_t *visModelIdOpt;
    float          visCosTau;
    bool           centerVis;
    const char    *outBundlePath;
} VelaBundlePublishCfg;

typedef struct {
    VelaBundleHdr hdr;
    uint64_t      textPages;
    uint64_t      visPages;
    bool          hasVis;
    bool          textHasIdx;
    bool          textHasDocs;
    bool          visHasIdx;
    bool          visHasDocs;
} VelaBundleVerifyReport;

typedef struct {
    const char *fvecsPath;
    const char *docsTsvPath;
    const char *visDigestsPathOpt;
    uint32_t    fmt;
    uint32_t    clustersOpt;
    const char *outPrefix;
} VelaPackVecsCfg;

typedef int (*VelaPdfEmitChunkFn)(void *ctx, const char *displayPath,
                                  uint32_t page, const char *embedText,
                                  const char *snippet);

typedef int (*VelaPdfEndFileFn)(void *ctx, uint32_t nChunksAdded,
                                const uint8_t contentHash[VELA_HASH_BYTES]);

typedef struct {
    int                     rootDirFd;
    const char             *realRoot;
    bool                    absPaths;
    const char             *pdfTextDir;
    const char             *orderTsvPath;
    uint32_t                chunkLines;
    uint32_t                pdfOverlap;
    uint64_t                maxPdfBytes;
    volatile sig_atomic_t  *cancelFlag;
} VelaPdfOrderCfg;

int velaBundleStripSuffix(const char *bundlePath, char *outBase, size_t cap);

int velaBundleLockShared(const char *bundlePath);

int velaBundleResolveSubindex(const char *bundlePath, const char *role,
                              const uint8_t anchor[VELA_HASH_BYTES],
                              char *outPrefix, size_t cap);

int velaBundlePublish(const VelaBundlePublishCfg *cfg, VelaBundleHdr *outHdr);

int velaBundleVerify(const char *bundlePath,
                     const uint8_t *expectedBundleHashOpt,
                     VelaBundleVerifyReport *outReport);

int velaPackVisualVecs(const VelaPackVecsCfg *cfg, VelaPackStats *outStats,
                       uint32_t *outClusters, uint32_t *outFiles);

int velaPdfIngestFromOrder(const VelaPdfOrderCfg *cfg,
                           VelaPdfEmitChunkFn onChunk,
                           VelaPdfEndFileFn onFileEnd, void *ctx,
                           uint32_t *outPdfs, uint32_t *outChunks);

#endif
