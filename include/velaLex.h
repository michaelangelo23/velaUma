#ifndef VELA_LEX_H
#define VELA_LEX_H

#include "velaDocs.h"
#include "velaIndex.h"
#include "velaShaNi.h"
#include "velaTopK.h"
#include "velaTypes.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    VELA_LEX_VERSION        = 3,
    VELA_LEX_MAX_QTERMS     = 16,
    VELA_LEX_TERM_CAP       = 64,
    VELA_LEX_MAX_CHUNKS     = VELA_DOCS_MAX_CHUNKS,
    VELA_LEX_MAX_RAW_CHUNK  = 1024u * 1024u,
    VELA_LEX_MAX_FILE_BYTES = 256u * 1024u * 1024u
};

typedef enum {
    VELA_LEX_KIND_TEXT = 0,
    VELA_LEX_KIND_MD   = 1,
    VELA_LEX_KIND_PDF  = 2,
    VELA_LEX_KIND_CSV  = 3,
    VELA_LEX_KIND_DOCX = 4,
    VELA_LEX_KIND_IMG  = 5
} VelaLexKind;

typedef enum {
    VELA_Q_NL     = 0,
    VELA_Q_IDENT  = 1,
    VELA_Q_HEX    = 2,
    VELA_Q_PART   = 3,
    VELA_Q_PATH   = 4,
    VELA_Q_PHRASE = 5
} VelaQueryClass;

enum {
    VELA_FIELD_BODY = 0,
    VELA_FIELD_SYM  = 1,
    VELA_FIELD_BASE = 2,
    VELA_FIELD_DIR  = 3,
    VELA_NUM_FIELDS = 4
};

enum {
    VELA_EXACT_SYM    = 1u << 0,
    VELA_EXACT_BASE   = 1u << 1,
    VELA_EXACT_PATH   = 1u << 2,
    VELA_EXACT_PHRASE = 1u << 3
};

typedef struct {
    uint8_t  magic[4];       /* "VLEX" */
    uint32_t version;        /* VELA_LEX_VERSION */
    uint32_t nChunks;
    uint32_t nTerms;
    uint64_t nPostings;
    uint64_t strBytes;
    uint64_t bodyBlobBytes;
    float    avgFieldLen[VELA_NUM_FIELDS];
    uint8_t  anchorHash[VELA_HASH_BYTES];
    uint8_t  docsHash[VELA_HASH_BYTES];
    uint8_t  payloadHash[VELA_HASH_BYTES];
    uint32_t nFiles;
    uint8_t  reserved[4];
} VelaLexHdr;

_Static_assert(sizeof(VelaLexHdr) == 160, "VelaLexHdr must be 160B");

typedef struct {
    uint8_t  kind;           /* VelaLexKind */
    uint8_t  pad[3];
    uint16_t fieldLen[VELA_NUM_FIELDS];
    uint32_t bodyCompOff;
    uint32_t bodyCompLen;
    uint32_t bodyRawLen;
    uint64_t simhash64;
} VelaLexDoc;

_Static_assert(sizeof(VelaLexDoc) == 32, "VelaLexDoc must be 32B");

typedef struct {
    uint32_t strOff;
    uint32_t df;
    uint32_t postOff;
    uint32_t nPost;
    uint8_t  flags;
    uint8_t  pad[3];
} VelaLexTerm;

_Static_assert(sizeof(VelaLexTerm) == 20, "VelaLexTerm must be 20B");

typedef struct {
    uint32_t docId;
    uint8_t  tf[VELA_NUM_FIELDS];
} VelaLexPost;

_Static_assert(sizeof(VelaLexPost) == 8, "VelaLexPost must be 8B");

typedef struct {
    uint32_t docId;
    float    bm25f;
    float    fieldScore[VELA_NUM_FIELDS];
    uint8_t  exactMask;
    uint8_t  matchedTerms;
    uint8_t  totalTerms;
    uint8_t  pad;
} VelaLexHit;

typedef struct {
    VelaLexHit     hits[VELA_MAX_TOPK];
    uint32_t       nHits;
    VelaQueryClass qClass;
    uint32_t       nExact;
    bool           missedExact;
    bool           phraseTruncated;
    char           phraseRaw[256];
    char           literalRaw[256];
    char           qTerms[VELA_LEX_MAX_QTERMS][VELA_LEX_TERM_CAP];
    float          qIdf[VELA_LEX_MAX_QTERMS];
    uint32_t       nQTerms;
    double         elapsedMs;
} VelaLexSearchRes;

typedef struct {
    char     ext[32];
    char     pathSub[256];
    bool     pathPrefix; /* no whole-name match exists: accept names starting with pathSub */
    int8_t   kind;       /* -1 = any, else VelaLexKind */
    bool     hasNewer;
    uint64_t newerThan;  /* UNIX epoch seconds when hasNewer == true */
    char     negTerms[8][VELA_LEX_TERM_CAP];
    uint32_t nNeg;
} VelaLexFilter;

typedef struct {
    uint64_t    origId;
    uint32_t    fileIdx;
    uint32_t    startLine;
    uint32_t    endLine;
    uint8_t     kind;
    uint8_t     exactMask;
    uint8_t     matchedTerms;
    bool        isVis;
    bool        isExact;
    uint32_t    moreInFile;
    uint32_t    nDups;
    uint64_t    mtime;
    uint64_t    extraChunkIds[2];
    uint32_t    extraCount;
    float       rrfScore;
    float       bm25f;
    float       cosEst;
    int32_t     denseScore;
    uint32_t    denseRank;   /* 1-based, 0 if absent */
    uint32_t    lexRank;     /* 1-based, 0 if absent */
    uint32_t    visRank;     /* 1-based, 0 if absent */
    float       fieldScore[VELA_NUM_FIELDS];
    const char *path;
    const char *snippet;
} VelaFusedHit;

typedef struct {
    double   fuseMs;
    uint32_t nNearDupsCollapsed;
    bool     lowConfidence;
} VelaFuseStats;

typedef struct {
    VelaLexHdr   hdr;
    VelaLexDoc  *docs;
    VelaLexTerm *terms;
    VelaLexPost *posts;
    char        *strPool;
    uint8_t     *bodyBlob;
    uint64_t    *fileMtimes;
} VelaLex;

typedef struct VelaLexBuilder VelaLexBuilder;

VelaLexKind velaLexInferKind(const char *path, uint32_t startLine, uint32_t endLine);
const char *velaLexKindTag(uint8_t kind);
const char *velaLexQueryClassName(VelaQueryClass qc);

VelaLexBuilder *velaLexBuilderCreate(void);
void            velaLexBuilderDestroy(VelaLexBuilder *b);
int             velaLexBuilderSetFileMtimes(VelaLexBuilder *b, const uint64_t *mtimes, uint32_t nFiles);
int             velaLexBuilderAddChunk(VelaLexBuilder *b, const char *path,
                                        uint32_t startLine, uint32_t endLine,
                                        uint8_t kind, const char *rawText, size_t rawLen);
int             velaLexBuilderWrite(VelaLexBuilder *b, const char *lexPath,
                                      const uint8_t anchorHash[VELA_HASH_BYTES],
                                      const uint8_t docsHash[VELA_HASH_BYTES]);

int      velaLexLoad(const char *lexPath,
                     const uint8_t expectedAnchorOpt[VELA_HASH_BYTES],
                     const uint8_t expectedDocsOpt[VELA_HASH_BYTES],
                     uint64_t expectedChunksOpt,
                     uint32_t expectedFilesOpt,
                     VelaLex *out);
void     velaLexDestroy(VelaLex *lex);
uint64_t velaLexGetMtime(const VelaLex *lex, uint32_t fileIdx);

VelaQueryClass velaLexClassifyQuery(const char *query);
int  velaLexSearch(const VelaLex *lex, const VelaDocs *docs,
                   const char *query, uint32_t k, VelaLexSearchRes *out);
int  velaLexSearchFiltered(const VelaLex *lex, const VelaDocs *docs,
                           const char *query, uint32_t k,
                           const VelaLexFilter *filterOpt, VelaLexSearchRes *out);
int  velaLexGetBody(const VelaLex *lex, uint32_t docId, char **outText, size_t *outLen);

/* Highlight & sanitize a single line (used by both result cards and /open N). */
void velaLexHighlightLine(const char *line, size_t len, const VelaLexSearchRes *lexRes,
                          bool ansiColor, bool plainBracket, char *out, size_t outCap);

/* Format best matching window (code 3-line or prose ~220 chars) with ANSI or [[term]] highlight. */
void velaLexFormatWindow(const char *body, size_t bodyLen, uint8_t kind, uint32_t startLine,
                         const VelaLexSearchRes *lexRes, bool ansiColor, bool plainBracket,
                         char *out, size_t outCap);

/* 3-way hybrid fusion (Dense Text + Lexical BM25F + Dense Visual) with exact-pinning, filters & file grouping. */
typedef struct {
    int32_t     score;
    float       cosEst;
    uint64_t    origId;
    uint32_t    fileIdx;
    uint32_t    startLine;
    uint32_t    endLine;
    const char *path;
    const char *snippet;
} VelaVisCand;

bool velaLexPathMatches(const char *path, const char *want, bool prefix);
bool velaLexMatchFilter(const VelaLex *lexOpt, const VelaDocs *docsOpt,
                        uint64_t origId, bool isVis,
                        uint8_t kind, const char *path, const VelaLexFilter *flt);

uint32_t velaHybridFuse(const VelaLex *lexOpt,
                        const VelaDocs *docs,
                        const VelaTopK *denseTk,
                        const VelaIndex *denseIdxOpt,
                        const VelaLexSearchRes *lexResOpt,
                        const VelaVisCand *visCandsOpt,
                        uint32_t nVisCands,
                        float visCosTau,
                        uint32_t rrfK,
                        uint32_t top,
                        bool grouped,
                        VelaFusedHit *outHits);

uint32_t velaHybridFuseFiltered(const VelaLex *lexOpt,
                                const VelaDocs *docs,
                                const VelaTopK *denseTk,
                                const VelaIndex *denseIdxOpt,
                                const VelaLexSearchRes *lexResOpt,
                                const VelaVisCand *visCandsOpt,
                                uint32_t nVisCands,
                                float visCosTau,
                                uint32_t rrfK,
                                uint32_t top,
                                bool grouped,
                                const VelaLexFilter *filterOpt,
                                VelaFusedHit *outHits);

uint32_t velaHybridFuseEx(const VelaLex *lexOpt,
                          const VelaDocs *docs,
                          const VelaTopK *denseTk,
                          const VelaIndex *denseIdxOpt,
                          const VelaLexSearchRes *lexResOpt,
                          const VelaVisCand *visCandsOpt,
                          uint32_t nVisCands,
                          float visCosTau,
                          uint32_t rrfK,
                          uint32_t top,
                          bool grouped,
                          const VelaLexFilter *filterOpt,
                          VelaFuseStats *statsOpt,
                          VelaFusedHit *outHits);

#endif
