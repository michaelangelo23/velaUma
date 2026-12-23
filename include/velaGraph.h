#ifndef VELA_GRAPH_H
#define VELA_GRAPH_H

#include "velaDocs.h"
#include "velaLex.h"
#include "velaTypes.h"

#include <stdint.h>

enum {
    VELA_GRAPH_VERSION        = 2,
    VELA_GRAPH_MAX_FILE_BYTES = 32u * 1024u * 1024u,
    VELA_GRAPH_MAX_DEGREE     = 24
};

enum {
    VELA_EDGE_INCLUDE = 1,
    VELA_EDGE_LINK    = 2,
    VELA_EDGE_PART    = 3
};

typedef struct {
    uint8_t  magic[4];       /* "VGRP" */
    uint32_t version;        /* VELA_GRAPH_VERSION */
    uint32_t nFiles;
    uint32_t nEdges;
    uint8_t  anchorHash[VELA_HASH_BYTES];
    uint8_t  docsHash[VELA_HASH_BYTES];
    uint8_t  lexHash[VELA_HASH_BYTES];
    uint8_t  payloadHash[VELA_HASH_BYTES];
    uint8_t  reserved[16];
} VelaGraphHdr;

_Static_assert(sizeof(VelaGraphHdr) == 160, "VelaGraphHdr must be 160B");

typedef struct {
    uint32_t dstFileIdx;
    uint8_t  kind;
    uint8_t  weight;
    uint8_t  pad[2];
    char     evidence[16];
} VelaGraphEdge;

_Static_assert(sizeof(VelaGraphEdge) == 24, "VelaGraphEdge must be 24B");

typedef struct {
    VelaGraphHdr   hdr;
    uint32_t      *nodeStart; /* nFiles + 1 */
    VelaGraphEdge *edges;
} VelaGraph;

const char *velaGraphEdgeTag(uint8_t kind);

/* Build and atomically write .vgraph from packed VelaDocs + VelaLex (0600, SHA-256 bound). */
int velaGraphBuildAndWrite(const VelaDocs *docs, const VelaLex *lex,
                           const char *graphPath,
                           const uint8_t anchorHash[VELA_HASH_BYTES],
                           const uint8_t docsHash[VELA_HASH_BYTES]);

int  velaGraphLoad(const char *graphPath,
                   const uint8_t expectedAnchorOpt[VELA_HASH_BYTES],
                   const uint8_t expectedDocsOpt[VELA_HASH_BYTES],
                   const uint8_t expectedLexHashOpt[VELA_HASH_BYTES],
                   uint32_t expectedFilesOpt,
                   VelaGraph *out);
void velaGraphDestroy(VelaGraph *g);

uint32_t velaGraphGetNeighbors(const VelaGraph *g, uint32_t srcFileIdx,
                               VelaGraphEdge *outEdges, uint32_t maxEdges,
                               uint32_t *outTotalOpt);

#endif
