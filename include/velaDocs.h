#ifndef VELA_DOCS_H
#define VELA_DOCS_H

#include "velaShaNi.h"
#include "velaTypes.h"
#include <stddef.h>
#include <stdint.h>

enum {
    VELA_DOCS_VERSION = 1,
    VELA_DOCS_MAX_FILES  = 1048576,
    VELA_DOCS_MAX_CHUNKS = 16777216
};

typedef struct {
    uint8_t  magic[4];      /* "VDOC" */
    uint32_t version;       /* 1 */
    uint32_t nFiles;
    uint32_t nChunks;
    uint64_t strPoolBytes;
    uint8_t  reserved[8];   /* must be 0 */
} VelaDocsHdr;

_Static_assert(sizeof(VelaDocsHdr) == 32, "VelaDocsHdr must be 32B");

typedef struct {
    uint32_t fileIdx;
    uint32_t startLine;
    uint32_t endLine;
    uint32_t snippetOff;
} VelaChunkRec;

_Static_assert(sizeof(VelaChunkRec) == 16, "VelaChunkRec must be 16B");

typedef struct {
    VelaDocsHdr   hdr;
    uint32_t     *filePathOff;
    VelaChunkRec *chunks;
    char         *strPool;
    uint8_t       docsHash[VELA_HASH_BYTES];
} VelaDocs;

/* In-memory builder for constructing .vdocs during velaPack ingest. */
typedef struct {
    uint32_t     *filePathOff;
    uint32_t      nFiles;
    uint32_t      fileCap;
    VelaChunkRec *chunks;
    uint32_t      nChunks;
    uint32_t      chunkCap;
    char         *strPool;
    size_t        strBytes;
    size_t        strCap;
} VelaDocsBuilder;

void velaDocsBuilderInit(VelaDocsBuilder *b);
void velaDocsBuilderDestroy(VelaDocsBuilder *b);
int  velaDocsBuilderAddFile(VelaDocsBuilder *b, const char *path, uint32_t *outFileIdx);
int  velaDocsBuilderAddChunk(VelaDocsBuilder *b, uint32_t fileIdx,
                             uint32_t startLine, uint32_t endLine, const char *snippet);
int  velaDocsBuilderWrite(const VelaDocsBuilder *b, const char *docsPath,
                          uint8_t outHash[VELA_HASH_BYTES]);

int  velaDocsLoad(const char *docsPath, const uint8_t *expectedDocsHashOpt, VelaDocs *out);
void velaDocsDestroy(VelaDocs *d);

int  velaDocsGetChunk(const VelaDocs *d, uint64_t chunkId,
                      uint32_t *outFileIdx, const char **outPath,
                      uint32_t *outStartLine, uint32_t *outEndLine,
                      const char **outSnippet);

#endif
