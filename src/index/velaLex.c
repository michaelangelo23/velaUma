#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "velaLex.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <libgen.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>

enum {
    LEX_HASH_CAP_INIT = 16384,
    LEX_POST_CAP_INIT = 65536,
    LEX_STR_CAP_INIT  = 131072,
    LEX_BLOB_CAP_INIT = 262144,
    LEX_DOC_CAP_INIT  = 1024
};

typedef struct {
    uint32_t strOff;
    uint32_t df;
    uint32_t headPost;
    uint32_t tailPost;
    uint8_t  flags;
} BuildTerm;

typedef struct {
    uint32_t nextIdx;
    uint32_t docId;
    uint16_t tf[VELA_NUM_FIELDS];
} BuildPostNode;

struct VelaLexBuilder {
    VelaLexDoc     *docs;
    uint32_t        nDocs;
    uint32_t        docCap;

    uint8_t        *bodyBlob;
    size_t          bodyBytes;
    size_t          bodyCap;

    char           *strPool;
    size_t          strBytes;
    size_t          strCap;

    BuildTerm      *terms;
    uint32_t        nTerms;
    uint32_t        termCap;

    uint32_t       *hashTab;
    uint32_t        hashCap;

    BuildPostNode  *postNodes;
    uint32_t        nPostNodes;
    uint32_t        postCap;

    uint64_t        sumFieldLen[VELA_NUM_FIELDS];
    uint64_t       *fileMtimes;
    uint32_t        nFiles;
    bool            failed;
};

static uint64_t nowMonoNsLex(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t fnv1a64(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool strEndsWithI(const char *s, const char *suf) {
    size_t ls = strlen(s), lf = strlen(suf);
    return ls >= lf && strcasecmp(s + (ls - lf), suf) == 0;
}

VelaLexKind velaLexInferKind(const char *path, uint32_t startLine, uint32_t endLine) {
    if (!path) return VELA_LEX_KIND_TEXT;
    if (startLine == 0u && endLine == 0u &&
        (strEndsWithI(path, ".png") || strEndsWithI(path, ".jpg") ||
         strEndsWithI(path, ".jpeg") || strEndsWithI(path, ".webp"))) {
        return VELA_LEX_KIND_IMG;
    }
    if (strEndsWithI(path, ".pdf") && startLine > 0u && startLine == endLine)
        return VELA_LEX_KIND_PDF;
    if (strEndsWithI(path, ".csv") || strEndsWithI(path, ".tsv"))
        return VELA_LEX_KIND_CSV;
    if (strEndsWithI(path, ".docx") || strEndsWithI(path, ".pptx"))
        return VELA_LEX_KIND_DOCX;
    if (strEndsWithI(path, ".md") || strEndsWithI(path, ".rst") || strEndsWithI(path, ".tex"))
        return VELA_LEX_KIND_MD;
    return VELA_LEX_KIND_TEXT;
}

const char *velaLexKindTag(uint8_t kind) {
    switch (kind) {
        case VELA_LEX_KIND_MD:   return "MD";
        case VELA_LEX_KIND_PDF:  return "PDF";
        case VELA_LEX_KIND_CSV:  return "CSV";
        case VELA_LEX_KIND_DOCX: return "DOC";
        case VELA_LEX_KIND_IMG:  return "IMG";
        default:                 return "SRC";
    }
}

const char *velaLexQueryClassName(VelaQueryClass qc) {
    switch (qc) {
        case VELA_Q_IDENT:  return "IDENT";
        case VELA_Q_HEX:    return "HEX";
        case VELA_Q_PART:   return "PART";
        case VELA_Q_PATH:   return "PATH";
        case VELA_Q_PHRASE: return "PHRASE";
        default:            return "NL";
    }
}

static int ensureHashCap(VelaLexBuilder *b) {
    if ((uint64_t)(b->nTerms + 1u) * 10u < (uint64_t)b->hashCap * 7u) return 0;
    if (b->hashCap > (UINT32_MAX / 2u)) return -1;
    uint32_t newCap = b->hashCap ? b->hashCap * 2u : LEX_HASH_CAP_INIT;
    uint32_t *nt = malloc((size_t)newCap * sizeof(uint32_t));
    if (!nt) return -1;
    memset(nt, 0xFF, (size_t)newCap * sizeof(uint32_t));
    uint32_t mask = newCap - 1u;
    for (uint32_t i = 0; i < b->nTerms; i++) {
        const char *ts = b->strPool + b->terms[i].strOff;
        uint32_t slot = (uint32_t)(fnv1a64(ts, strlen(ts)) & mask);
        while (nt[slot] != UINT32_MAX) slot = (slot + 1u) & mask;
        nt[slot] = i;
    }
    free(b->hashTab);
    b->hashTab = nt;
    b->hashCap = newCap;
    return 0;
}

static int addTermHitEx(VelaLexBuilder *b, const char *tok, size_t len,
                        uint32_t docId, uint8_t field, uint8_t termFlags, bool countLen) {
    if (b->failed || !tok || len < 2u || len >= VELA_LEX_TERM_CAP || field >= VELA_NUM_FIELDS)
        return 0;

    char norm[VELA_LEX_TERM_CAP];
    for (size_t i = 0; i < len; i++) {
        norm[i] = (char)tolower((unsigned char)tok[i]);
    }
    norm[len] = '\0';

    if (ensureHashCap(b) != 0) { b->failed = true; return -1; }

    uint32_t mask = b->hashCap - 1u;
    uint32_t slot = (uint32_t)(fnv1a64(norm, len) & mask);
    uint32_t termIdx = UINT32_MAX;
    while (b->hashTab[slot] != UINT32_MAX) {
        uint32_t cand = b->hashTab[slot];
        if (strcmp(b->strPool + b->terms[cand].strOff, norm) == 0) {
            termIdx = cand;
            break;
        }
        slot = (slot + 1u) & mask;
    }

    if (termIdx == UINT32_MAX) {
        if (b->nTerms == UINT32_MAX) { b->failed = true; return -1; }
        if (b->nTerms == b->termCap) {
            if (b->termCap > UINT32_MAX / 2u) { b->failed = true; return -1; }
            uint32_t nc = b->termCap ? b->termCap * 2u : 4096u;
            BuildTerm *nt = realloc(b->terms, (size_t)nc * sizeof(BuildTerm));
            if (!nt) { b->failed = true; return -1; }
            b->terms = nt;
            b->termCap = nc;
        }
        if (b->strBytes > (size_t)UINT32_MAX - (len + 1u)) {
            b->failed = true;
            return -1;
        }
        size_t needStr = b->strBytes + len + 1u;
        if (needStr > b->strCap) {
            size_t nc = b->strCap ? b->strCap : LEX_STR_CAP_INIT;
            while (nc < needStr) {
                if (nc > SIZE_MAX / 2u) { nc = needStr; break; }
                nc *= 2u;
            }
            char *ns = realloc(b->strPool, nc);
            if (!ns) { b->failed = true; return -1; }
            b->strPool = ns;
            b->strCap = nc;
        }
        uint32_t sOff = (uint32_t)b->strBytes;
        memcpy(b->strPool + sOff, norm, len + 1u);
        b->strBytes += len + 1u;

        termIdx = b->nTerms++;
        b->terms[termIdx] = (BuildTerm){
            .strOff   = sOff,
            .df       = 0,
            .headPost = UINT32_MAX,
            .tailPost = UINT32_MAX,
            .flags    = termFlags
        };
        b->hashTab[slot] = termIdx;
    } else {
        b->terms[termIdx].flags |= termFlags;
    }

    BuildTerm *tm = &b->terms[termIdx];
    if (tm->tailPost != UINT32_MAX && b->postNodes[tm->tailPost].docId == docId) {
        BuildPostNode *pn = &b->postNodes[tm->tailPost];
        if (pn->tf[field] < 255u) pn->tf[field]++;
    } else {
        if (b->nPostNodes >= UINT32_MAX - 1u) { b->failed = true; return -1; }
        if (b->nPostNodes == b->postCap) {
            if (b->postCap > UINT32_MAX / 2u) { b->failed = true; return -1; }
            uint32_t nc = b->postCap ? b->postCap * 2u : LEX_POST_CAP_INIT;
            BuildPostNode *np = realloc(b->postNodes, (size_t)nc * sizeof(BuildPostNode));
            if (!np) { b->failed = true; return -1; }
            b->postNodes = np;
            b->postCap = nc;
        }
        uint32_t pIdx = b->nPostNodes++;
        BuildPostNode *pn = &b->postNodes[pIdx];
        memset(pn, 0, sizeof(*pn));
        pn->nextIdx = UINT32_MAX;
        pn->docId = docId;
        pn->tf[field] = 1u;
        if (tm->tailPost == UINT32_MAX) {
            tm->headPost = pIdx;
        } else {
            b->postNodes[tm->tailPost].nextIdx = pIdx;
        }
        tm->tailPost = pIdx;
        tm->df++;
    }

    if (countLen && b->docs[docId].fieldLen[field] < UINT16_MAX) {
        b->docs[docId].fieldLen[field]++;
        b->sumFieldLen[field]++;
    }
    return 0;
}

static int addTermHit(VelaLexBuilder *b, const char *tok, size_t len,
                      uint32_t docId, uint8_t field, uint8_t termFlags) {
    return addTermHitEx(b, tok, len, docId, field, termFlags, true);
}

static bool isIdentChar(unsigned char c) {
    return isalnum(c) || c == '_';
}

static void canonicalizeHex(const char *tok, size_t len, char out[VELA_LEX_TERM_CAP], size_t *outLen) {
    *outLen = 0;
    if (len < 3u || len >= VELA_LEX_TERM_CAP) return;
    size_t s = 0, e = len;
    if (tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X')) {
        s = 2u;
        /* Strip C integer literal suffixes (u/l/ll/ul/ull/lu/llu) while keeping >= 1 hex digit */
        if (e > s + 3u) {
            char c0 = (char)tolower((unsigned char)tok[e - 3u]);
            char c1 = (char)tolower((unsigned char)tok[e - 2u]);
            char c2 = (char)tolower((unsigned char)tok[e - 1u]);
            if ((c0 == 'u' && c1 == 'l' && c2 == 'l') ||
                (c0 == 'l' && c1 == 'l' && c2 == 'u')) {
                e -= 3u;
            }
        }
        if (e == len && e > s + 2u) {
            char c0 = (char)tolower((unsigned char)tok[e - 2u]);
            char c1 = (char)tolower((unsigned char)tok[e - 1u]);
            if ((c0 == 'u' && c1 == 'l') || (c0 == 'l' && c1 == 'u') ||
                (c0 == 'l' && c1 == 'l')) {
                e -= 2u;
            }
        }
        if (e == len && e > s + 1u) {
            char c0 = (char)tolower((unsigned char)tok[e - 1u]);
            if (c0 == 'u' || c0 == 'l') e -= 1u;
        }
    } else if (len >= 3u && isdigit((unsigned char)tok[0]) &&
               (tok[len - 1u] == 'h' || tok[len - 1u] == 'H')) {
        e = len - 1u;
    } else {
        return;
    }
    for (size_t i = s; i < e; i++) {
        if (!isxdigit((unsigned char)tok[i])) return;
    }
    while (s + 1u < e && tok[s] == '0') s++;
    size_t d = e - s;
    if (d == 0 || 2u + d >= VELA_LEX_TERM_CAP) return;
    out[0] = '0';
    out[1] = 'x';
    for (size_t i = 0; i < d; i++) out[2u + i] = (char)tolower((unsigned char)tok[s + i]);
    out[2u + d] = '\0';
    *outLen = 2u + d;
}

static bool hasCamelTransition(const char *tok, size_t len) {
    for (size_t i = 1u; i < len; i++) {
        unsigned char prev = (unsigned char)tok[i - 1u];
        unsigned char cur  = (unsigned char)tok[i];
        unsigned char next = (i + 1u < len) ? (unsigned char)tok[i + 1u] : 0;
        if (islower(prev) && isupper(cur)) return true;
        if (isupper(prev) && isupper(cur) && next && islower(next)) return true;
    }
    return false;
}

static bool isCodeSymbolToken(const char *tok, size_t len, bool *outHasAlpha, bool *outHasDigit) {
    bool hasAlpha = false, hasDigit = false, hasUnder = false;
    for (size_t k = 0; k < len; k++) {
        unsigned char c = (unsigned char)tok[k];
        if (isalpha(c)) hasAlpha = true;
        else if (isdigit(c)) hasDigit = true;
        else if (c == '_') hasUnder = true;
    }
    if (outHasAlpha) *outHasAlpha = hasAlpha;
    if (outHasDigit) *outHasDigit = hasDigit;
    return hasUnder || (hasAlpha && hasDigit) || hasCamelTransition(tok, len);
}

static void indexSplitCamelSnake(VelaLexBuilder *b, const char *tok, size_t len,
                                 uint32_t docId, uint8_t field) {
    size_t i = 0;
    while (i < len) {
        while (i < len && !isalnum((unsigned char)tok[i])) i++;
        if (i >= len) break;
        size_t s = i;
        i++;
        while (i < len && isalnum((unsigned char)tok[i])) {
            unsigned char prev = (unsigned char)tok[i - 1u];
            unsigned char cur  = (unsigned char)tok[i];
            unsigned char next = (i + 1u < len) ? (unsigned char)tok[i + 1u] : 0;
            if (islower(prev) && isupper(cur)) break;
            if (isupper(prev) && isupper(cur) && next && islower(next)) break;
            i++;
        }
        size_t subLen = i - s;
        if (subLen >= 2u && subLen < len) {
            (void)addTermHit(b, tok + s, subLen, docId, field, 0);
        }
    }
}

static void indexPathTokens(VelaLexBuilder *b, const char *path, uint32_t docId) {
    if (!path || !*path) return;
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    if (*base) {
        size_t bLen = strlen(base);
        (void)addTermHit(b, base, bLen, docId, VELA_FIELD_BASE, VELA_EXACT_BASE);
        indexSplitCamelSnake(b, base, bLen, docId, VELA_FIELD_BASE);
        const char *dot = strrchr(base, '.');
        if (dot && dot > base && (size_t)(dot - base) < bLen) {
            (void)addTermHit(b, base, (size_t)(dot - base), docId, VELA_FIELD_BASE, VELA_EXACT_BASE);
        }
    }

    size_t dirLen = (size_t)(base - path);
    size_t i = 0;
    while (i < dirLen) {
        while (i < dirLen && (path[i] == '/' || path[i] == '\\' || path[i] == '-' || path[i] == '_')) i++;
        size_t s = i;
        while (i < dirLen && path[i] != '/' && path[i] != '\\' && path[i] != '-' && path[i] != '_') i++;
        if (i - s >= 2u) {
            (void)addTermHit(b, path + s, i - s, docId, VELA_FIELD_DIR, VELA_EXACT_PATH);
        }
    }
}

static bool isCompoundSep(unsigned char c) {
    return c == '-' || c == '.' || c == ':';
}

static bool isKnownCompoundExt(const char *ext, size_t extLen) {
    static const char *const kExts[] = {
        "c", "h", "cc", "cpp", "hpp", "py", "sh", "md", "rst", "tex", "txt",
        "json", "yaml", "yml", "toml", "csv", "tsv", "pdf", "docx", "pptx",
        "comp", "service", "timer", "socket", "conf", "bpf", "vlex", "vgraph",
        "vbundle", "vmeta", "vshard", "vidx", "vdocs", "vprf"
    };
    for (size_t i = 0; i < sizeof(kExts) / sizeof(kExts[0]); i++) {
        if (strlen(kExts[i]) == extLen && strncasecmp(ext, kExts[i], extLen) == 0) return true;
    }
    return false;
}

/* Shared compound validator: keeps zero-power-governor.service / scx-lavd, rejects 1.0f / 1e-3 / hdr.nFiles */
static bool isValidCompoundSpan(const char *s, size_t len) {
    if (!s || len < 4u || len >= VELA_LEX_TERM_CAP) return false;
    bool hasHyphenOrColon = false, hasDot = false;
    size_t alphaParts = 0, totalParts = 0;
    size_t lastDotOff = 0;
    size_t i = 0;
    while (i < len) {
        size_t ps = i;
        bool pAlpha = false, pDigit = false;
        while (i < len && isIdentChar((unsigned char)s[i])) {
            if (isalpha((unsigned char)s[i])) pAlpha = true;
            else if (isdigit((unsigned char)s[i])) pDigit = true;
            i++;
        }
        if (i == ps) return false;
        totalParts++;
        if (pAlpha) alphaParts++;
        /* Reject float/scientific suffixes like 1.0f or 1e-3 */
        if (pDigit && pAlpha && (i - ps) <= 3u &&
            (s[i - 1u] == 'f' || s[i - 1u] == 'F' || s[i - 1u] == 'e' || s[i - 1u] == 'E')) {
            return false;
        }
        if (i < len) {
            if (s[i] == '.') { hasDot = true; lastDotOff = i + 1u; }
            else if (s[i] == '-' || s[i] == ':') hasHyphenOrColon = true;
            else return false;
            i++;
        }
    }
    if (totalParts < 2u) return false;
    if (hasDot && !hasHyphenOrColon) {
        /* For pure dot-separated tokens, require a known file/unit extension (avoids hdr.nFiles / 2.4.0) */
        return isKnownCompoundExt(s + lastDotOff, len - lastDotOff);
    }
    return alphaParts >= 2u;
}

static void indexTextTokens(VelaLexBuilder *b, const char *txt, size_t len,
                            uint32_t docId, uint64_t *outSimhash) {
    uint64_t sh = 0;
    int v[64] = {0};

    size_t i = 0;
    size_t lastCompEnd = 0;
    while (i < len) {
        while (i < len && !isIdentChar((unsigned char)txt[i])) i++;
        if (i >= len) break;
        size_t cs = i;
        /* Check if a valid outer compound token starts here (suppress inner suffix duplicates) */
        if (cs >= lastCompEnd) {
            size_t ce = i;
            bool sawSep = false;
            while (ce < len) {
                if (isIdentChar((unsigned char)txt[ce])) ce++;
                else if (isCompoundSep((unsigned char)txt[ce]) &&
                         ce + 1u < len && isIdentChar((unsigned char)txt[ce + 1u])) {
                    sawSep = true;
                    ce++;
                } else break;
            }
            if (sawSep && isValidCompoundSpan(txt + cs, ce - cs)) {
                /* Count in SYM fieldLen so compound-only prose chunks score full BM25F */
                (void)addTermHitEx(b, txt + cs, ce - cs, docId, VELA_FIELD_SYM, VELA_EXACT_SYM, true);
                lastCompEnd = ce;
            }
        }
        /* Still index the first split token at cs..i and continue normal loop */
        size_t s = i;
        while (i < len && isIdentChar((unsigned char)txt[i])) i++;
        size_t tLen = i - s;
        if (tLen < 2u || tLen >= VELA_LEX_TERM_CAP) continue;

        bool hasAlpha = false, hasDigit = false;
        bool isCodeSym = isCodeSymbolToken(txt + s, tLen, &hasAlpha, &hasDigit);
        /* Avoid blowing up vocab with long pure integer columns in CSVs */
        if (!hasAlpha && tLen > 6u) continue;

        char hexCanon[VELA_LEX_TERM_CAP];
        size_t hexLen = 0;
        canonicalizeHex(txt + s, tLen, hexCanon, &hexLen);

        bool isSym = (isCodeSym || hexLen > 0u);
        if (isSym) {
            (void)addTermHit(b, txt + s, tLen, docId, VELA_FIELD_SYM, VELA_EXACT_SYM);
            if (hexLen > 0u &&
                !(hexLen == tLen && strncasecmp(txt + s, hexCanon, tLen) == 0)) {
                (void)addTermHit(b, hexCanon, hexLen, docId, VELA_FIELD_SYM, VELA_EXACT_SYM);
            }
            if (hasAlpha && hasDigit && tLen >= 5u && hexLen == 0u) {
                /* Index alphanumeric trigrams in BODY only so trigrams boost rank without false SYM exact-pins */
                for (size_t g = 0; g + 3u <= tLen; g++) {
                    (void)addTermHit(b, txt + s + g, 3u, docId, VELA_FIELD_BODY, 0);
                }
            }
            indexSplitCamelSnake(b, txt + s, tLen, docId, VELA_FIELD_BODY);
        }

        (void)addTermHit(b, txt + s, tLen, docId, VELA_FIELD_BODY, 0);

        uint64_t th = fnv1a64(txt + s, tLen);
        for (int bit = 0; bit < 64; bit++) {
            v[bit] += ((th >> bit) & 1ULL) ? 1 : -1;
        }
    }

    for (int bit = 0; bit < 64; bit++) {
        if (v[bit] > 0) sh |= (1ULL << bit);
    }
    *outSimhash = sh;
}

VelaLexBuilder *velaLexBuilderCreate(void) {
    VelaLexBuilder *b = calloc(1, sizeof(*b));
    return b;
}

void velaLexBuilderDestroy(VelaLexBuilder *b) {
    if (!b) return;
    free(b->docs);
    free(b->bodyBlob);
    free(b->strPool);
    free(b->terms);
    free(b->hashTab);
    free(b->postNodes);
    free(b->fileMtimes);
    free(b);
}

int velaLexBuilderSetFileMtimes(VelaLexBuilder *b, const uint64_t *mtimes, uint32_t nFiles) {
    if (!b || b->failed) return -1;
    free(b->fileMtimes);
    b->fileMtimes = NULL;
    b->nFiles = 0;
    if (!mtimes || nFiles == 0u) return 0;
    if (nFiles > VELA_DOCS_MAX_FILES) { b->failed = true; return -1; }
    b->fileMtimes = malloc((size_t)nFiles * sizeof(uint64_t));
    if (!b->fileMtimes) { b->failed = true; return -1; }
    memcpy(b->fileMtimes, mtimes, (size_t)nFiles * sizeof(uint64_t));
    b->nFiles = nFiles;
    return 0;
}

int velaLexBuilderAddChunk(VelaLexBuilder *b, const char *path,
                           uint32_t startLine, uint32_t endLine,
                           uint8_t kind, const char *rawText, size_t rawLen) {
    if (!b || b->failed) return -1;
    if (b->nDocs >= VELA_LEX_MAX_CHUNKS || kind > VELA_LEX_KIND_IMG) {
        b->failed = true;
        return -1;
    }
    if (!rawText) rawLen = 0;
    if (rawLen > VELA_LEX_MAX_RAW_CHUNK) {
        b->failed = true;
        return -1;
    }

    if (b->nDocs == b->docCap) {
        if (b->docCap > UINT32_MAX / 2u) { b->failed = true; return -1; }
        uint32_t nc = b->docCap ? b->docCap * 2u : LEX_DOC_CAP_INIT;
        VelaLexDoc *nd = realloc(b->docs, (size_t)nc * sizeof(VelaLexDoc));
        if (!nd) { b->failed = true; return -1; }
        b->docs = nd;
        b->docCap = nc;
    }

    uint32_t docId = b->nDocs++;
    VelaLexDoc *d = &b->docs[docId];
    memset(d, 0, sizeof(*d));
    d->kind = kind;

    uLongf compBound = compressBound((uLong)rawLen);
    if (b->bodyBytes > (size_t)UINT32_MAX - (size_t)compBound - 1u) {
        b->failed = true;
        return -1;
    }
    size_t needBody = b->bodyBytes + (size_t)compBound + 1u;
    if (needBody > b->bodyCap) {
        size_t nc = b->bodyCap ? b->bodyCap : LEX_BLOB_CAP_INIT;
        while (nc < needBody) {
            if (nc > SIZE_MAX / 2u) { nc = needBody; break; }
            nc *= 2u;
        }
        uint8_t *nb = realloc(b->bodyBlob, nc);
        if (!nb) { b->failed = true; return -1; }
        b->bodyBlob = nb;
        b->bodyCap = nc;
    }

    uLongf compLen = compBound;
    if (rawLen > 0u) {
        if (compress2(b->bodyBlob + b->bodyBytes, &compLen,
                      (const Bytef *)rawText, (uLong)rawLen, 6) != Z_OK) {
            b->failed = true;
            return -1;
        }
    } else {
        compLen = 0;
    }
    if ((uint64_t)b->bodyBytes + (uint64_t)compLen > (uint64_t)UINT32_MAX ||
        (uint64_t)compLen > (uint64_t)UINT32_MAX) {
        b->failed = true;
        return -1;
    }

    d->bodyCompOff = (uint32_t)b->bodyBytes;
    d->bodyCompLen = (uint32_t)compLen;
    d->bodyRawLen  = (uint32_t)rawLen;
    b->bodyBytes += (size_t)compLen;

    (void)startLine;
    (void)endLine;
    indexPathTokens(b, path, docId);
    indexTextTokens(b, rawText, rawLen, docId, &d->simhash64);
    return b->failed ? -1 : 0;
}

static int cmpBuildTermR(const void *a, const void *b, void *arg) {
    const BuildTerm *ta = (const BuildTerm *)a;
    const BuildTerm *tb = (const BuildTerm *)b;
    const char *pool = (const char *)arg;
    return strcmp(pool + ta->strOff, pool + tb->strOff);
}

static int writeAll(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, p + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static int computeVlexDigest(const VelaLexHdr *hdr,
                             const VelaLexDoc *docs,
                             const VelaLexTerm *terms,
                             const VelaLexPost *posts,
                             const char *strPool,
                             const uint8_t *bodyBlob,
                             const uint64_t *fileMtimes,
                             uint8_t outDigest[VELA_HASH_BYTES]) {
    VelaLexHdr canon = *hdr;
    memset(canon.payloadHash, 0, sizeof(canon.payloadHash));

    Sha256Ctx ctx;
    sha256Init(&ctx, true);
    sha256Update(&ctx, "VLEX_V3", 7u);
    sha256Update(&ctx, &canon, sizeof(canon));
    if (hdr->nChunks > 0u)       sha256Update(&ctx, docs, (size_t)hdr->nChunks * sizeof(VelaLexDoc));
    if (hdr->nTerms > 0u)        sha256Update(&ctx, terms, (size_t)hdr->nTerms * sizeof(VelaLexTerm));
    if (hdr->nPostings > 0u)     sha256Update(&ctx, posts, (size_t)hdr->nPostings * sizeof(VelaLexPost));
    if (hdr->strBytes > 0u)      sha256Update(&ctx, strPool, (size_t)hdr->strBytes);
    if (hdr->bodyBlobBytes > 0u) sha256Update(&ctx, bodyBlob, (size_t)hdr->bodyBlobBytes);
    if (hdr->nFiles > 0u)        sha256Update(&ctx, fileMtimes, (size_t)hdr->nFiles * sizeof(uint64_t));
    return sha256Final(&ctx, outDigest);
}

static void fsyncParentDir(const char *path) {
    char *copy = strdup(path);
    if (!copy) return;
    const char *dir = dirname(copy);
    int dfd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)fsync(dfd);
        close(dfd);
    }
    free(copy);
}

int velaLexBuilderWrite(VelaLexBuilder *b, const char *lexPath,
                        const uint8_t anchorHash[VELA_HASH_BYTES],
                        const uint8_t docsHash[VELA_HASH_BYTES]) {
    if (!b || b->failed || !lexPath || !anchorHash || !docsHash) return -1;
    if (b->strBytes > (size_t)UINT32_MAX || b->bodyBytes > (size_t)UINT32_MAX) return -1;

    uint64_t totalFileBytes = (uint64_t)sizeof(VelaLexHdr)
        + (uint64_t)b->nDocs * sizeof(VelaLexDoc)
        + (uint64_t)b->nTerms * sizeof(VelaLexTerm)
        + (uint64_t)b->nPostNodes * sizeof(VelaLexPost)
        + (uint64_t)b->strBytes
        + (uint64_t)b->bodyBytes
        + (uint64_t)b->nFiles * sizeof(uint64_t);
    if (totalFileBytes > (uint64_t)VELA_LEX_MAX_FILE_BYTES) return -1;

    VelaLexTerm *sortedTerms = NULL;
    VelaLexPost *flatPosts = NULL;
    char *sortedStr = NULL;

    if (b->nTerms > 0u) {
        BuildTerm *tmpTerms = malloc((size_t)b->nTerms * sizeof(BuildTerm));
        if (!tmpTerms) return -1;
        memcpy(tmpTerms, b->terms, (size_t)b->nTerms * sizeof(BuildTerm));
        qsort_r(tmpTerms, b->nTerms, sizeof(BuildTerm), cmpBuildTermR, b->strPool);

        sortedTerms = calloc(b->nTerms, sizeof(VelaLexTerm));
        flatPosts = b->nPostNodes ? malloc((size_t)b->nPostNodes * sizeof(VelaLexPost)) : NULL;
        sortedStr = malloc(b->strBytes ? b->strBytes : 1u);
        if (!sortedTerms || (b->nPostNodes && !flatPosts) || !sortedStr) {
            free(tmpTerms); free(sortedTerms); free(flatPosts); free(sortedStr);
            return -1;
        }

        size_t sOff = 0;
        uint64_t pOff = 0;
        for (uint32_t i = 0; i < b->nTerms; i++) {
            const char *ts = b->strPool + tmpTerms[i].strOff;
            size_t sl = strlen(ts) + 1u;
            if (sOff + sl > b->strBytes || sOff > (size_t)UINT32_MAX || pOff > (uint64_t)UINT32_MAX) {
                free(tmpTerms); free(sortedTerms); free(flatPosts); free(sortedStr);
                return -1;
            }
            memcpy(sortedStr + sOff, ts, sl);

            sortedTerms[i].strOff  = (uint32_t)sOff;
            sortedTerms[i].df      = tmpTerms[i].df;
            sortedTerms[i].postOff = (uint32_t)pOff;
            sortedTerms[i].flags   = tmpTerms[i].flags;
            sOff += sl;

            uint32_t cnt = 0;
            uint32_t cur = tmpTerms[i].headPost;
            while (cur != UINT32_MAX) {
                if (pOff + cnt >= b->nPostNodes) {
                    free(tmpTerms); free(sortedTerms); free(flatPosts); free(sortedStr);
                    return -1;
                }
                const BuildPostNode *pn = &b->postNodes[cur];
                VelaLexPost *fp = &flatPosts[pOff + cnt];
                fp->docId = pn->docId;
                for (int f = 0; f < VELA_NUM_FIELDS; f++) {
                    fp->tf[f] = (pn->tf[f] > 255u) ? 255u : (uint8_t)pn->tf[f];
                }
                cnt++;
                cur = pn->nextIdx;
            }
            if (cnt != tmpTerms[i].df) {
                free(tmpTerms); free(sortedTerms); free(flatPosts); free(sortedStr);
                return -1;
            }
            sortedTerms[i].nPost = cnt;
            pOff += cnt;
        }
        free(tmpTerms);
    }

    VelaLexHdr hdr = {0};
    memcpy(hdr.magic, "VLEX", 4);
    hdr.version       = VELA_LEX_VERSION;
    hdr.nChunks       = b->nDocs;
    hdr.nTerms        = b->nTerms;
    hdr.nPostings     = b->nPostNodes;
    hdr.strBytes      = b->strBytes;
    hdr.bodyBlobBytes = b->bodyBytes;
    hdr.nFiles        = b->nFiles;
    for (int f = 0; f < VELA_NUM_FIELDS; f++) {
        hdr.avgFieldLen[f] = (b->nDocs > 0u && b->sumFieldLen[f] > 0u)
            ? (float)((double)b->sumFieldLen[f] / (double)b->nDocs)
            : 1.0f;
    }
    memcpy(hdr.anchorHash, anchorHash, VELA_HASH_BYTES);
    memcpy(hdr.docsHash, docsHash, VELA_HASH_BYTES);

    if (computeVlexDigest(&hdr, b->docs, sortedTerms, flatPosts, sortedStr, b->bodyBlob, b->fileMtimes, hdr.payloadHash) != 0) {
        free(sortedTerms); free(flatPosts); free(sortedStr);
        return -1;
    }

    char tmpPath[PATH_MAX];
    if (snprintf(tmpPath, sizeof(tmpPath), "%s.tmp.XXXXXX", lexPath) >= (int)sizeof(tmpPath)) {
        free(sortedTerms); free(flatPosts); free(sortedStr);
        return -1;
    }

    int fd = mkostemp(tmpPath, O_CLOEXEC);
    if (fd < 0) {
        free(sortedTerms); free(flatPosts); free(sortedStr);
        return -1;
    }
    (void)fchmod(fd, 0600);

    int wrc = writeAll(fd, &hdr, sizeof(hdr));
    if (wrc == 0 && b->nDocs > 0u)      wrc = writeAll(fd, b->docs, (size_t)b->nDocs * sizeof(VelaLexDoc));
    if (wrc == 0 && b->nTerms > 0u)     wrc = writeAll(fd, sortedTerms, (size_t)b->nTerms * sizeof(VelaLexTerm));
    if (wrc == 0 && b->nPostNodes > 0u) wrc = writeAll(fd, flatPosts, (size_t)b->nPostNodes * sizeof(VelaLexPost));
    if (wrc == 0 && b->strBytes > 0u)   wrc = writeAll(fd, sortedStr, b->strBytes);
    if (wrc == 0 && b->bodyBytes > 0u)  wrc = writeAll(fd, b->bodyBlob, b->bodyBytes);
    if (wrc == 0 && b->nFiles > 0u)     wrc = writeAll(fd, b->fileMtimes, (size_t)b->nFiles * sizeof(uint64_t));
    if (wrc == 0 && fsync(fd) != 0)     wrc = -1;
    close(fd);

    free(sortedTerms);
    free(flatPosts);
    free(sortedStr);

    if (wrc != 0 || rename(tmpPath, lexPath) != 0) {
        unlink(tmpPath);
        return -1;
    }
    fsyncParentDir(lexPath);
    return 0;
}

static int readAll(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t r = read(fd, p + off, len - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        off += (size_t)r;
    }
    return 0;
}

int velaLexLoad(const char *lexPath,
                const uint8_t expectedAnchorOpt[VELA_HASH_BYTES],
                const uint8_t expectedDocsOpt[VELA_HASH_BYTES],
                uint64_t expectedChunksOpt,
                uint32_t expectedFilesOpt,
                VelaLex *out) {
    if (!lexPath || !out) return -1;
    memset(out, 0, sizeof(*out));

    int fd = open(lexPath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < (off_t)sizeof(VelaLexHdr) || st.st_size > (off_t)VELA_LEX_MAX_FILE_BYTES) {
        close(fd);
        errno = EBADMSG;
        return -1;
    }

    VelaLexHdr hdr;
    if (readAll(fd, &hdr, sizeof(hdr)) != 0 ||
        memcmp(hdr.magic, "VLEX", 4) != 0 ||
        hdr.version != VELA_LEX_VERSION) {
        close(fd);
        errno = EBADMSG;
        return -1;
    }

    for (size_t r = 0; r < sizeof(hdr.reserved); r++) {
        if (hdr.reserved[r] != 0u) {
            close(fd);
            errno = EBADMSG;
            return -1;
        }
    }
    if (hdr.nChunks > VELA_LEX_MAX_CHUNKS) {
        close(fd);
        errno = EBADMSG;
        return -1;
    }
    if (expectedChunksOpt > 0u && (uint64_t)hdr.nChunks != expectedChunksOpt) {
        close(fd);
        errno = EBADMSG;
        return -1;
    }
    if (expectedFilesOpt > 0u && hdr.nFiles != expectedFilesOpt) {
        close(fd);
        errno = EBADMSG;
        return -1;
    }
    if (expectedAnchorOpt && !sha256Equal(hdr.anchorHash, expectedAnchorOpt)) {
        close(fd);
        errno = EBADMSG;
        return -1;
    }
    if (expectedDocsOpt && !sha256Equal(hdr.docsHash, expectedDocsOpt)) {
        close(fd);
        errno = EBADMSG;
        return -1;
    }
    for (int f = 0; f < VELA_NUM_FIELDS; f++) {
        if (!isfinite(hdr.avgFieldLen[f]) || hdr.avgFieldLen[f] <= 0.0f) {
            close(fd);
            errno = EBADMSG;
            return -1;
        }
    }

    uint64_t payloadAvail = (uint64_t)st.st_size - (uint64_t)sizeof(hdr);
    uint64_t docsBytes    = (uint64_t)hdr.nChunks * sizeof(VelaLexDoc);
    uint64_t termsBytes   = (uint64_t)hdr.nTerms * sizeof(VelaLexTerm);
    if (hdr.nPostings > (uint64_t)VELA_LEX_MAX_FILE_BYTES / sizeof(VelaLexPost) ||
        hdr.strBytes > (uint64_t)UINT32_MAX ||
        hdr.bodyBlobBytes > (uint64_t)UINT32_MAX ||
        hdr.nFiles > VELA_DOCS_MAX_FILES) {
        close(fd);
        errno = EBADMSG;
        return -1;
    }
    uint64_t postsBytes = hdr.nPostings * sizeof(VelaLexPost);
    uint64_t mtimeBytes = (uint64_t)hdr.nFiles * sizeof(uint64_t);
    uint64_t acc = 0;
    if (docsBytes > payloadAvail) { close(fd); errno = EBADMSG; return -1; }
    acc += docsBytes;
    if (termsBytes > payloadAvail - acc) { close(fd); errno = EBADMSG; return -1; }
    acc += termsBytes;
    if (postsBytes > payloadAvail - acc) { close(fd); errno = EBADMSG; return -1; }
    acc += postsBytes;
    if (hdr.strBytes > payloadAvail - acc) { close(fd); errno = EBADMSG; return -1; }
    acc += hdr.strBytes;
    if (hdr.bodyBlobBytes > payloadAvail - acc) { close(fd); errno = EBADMSG; return -1; }
    acc += hdr.bodyBlobBytes;
    if (mtimeBytes != payloadAvail - acc) { close(fd); errno = EBADMSG; return -1; }

    out->hdr        = hdr;
    out->docs       = hdr.nChunks       ? malloc((size_t)docsBytes)          : NULL;
    out->terms      = hdr.nTerms        ? malloc((size_t)termsBytes)         : NULL;
    out->posts      = hdr.nPostings     ? malloc((size_t)postsBytes)         : NULL;
    out->strPool    = hdr.strBytes      ? malloc((size_t)hdr.strBytes)       : NULL;
    out->bodyBlob   = hdr.bodyBlobBytes ? malloc((size_t)hdr.bodyBlobBytes)  : NULL;
    out->fileMtimes = hdr.nFiles        ? malloc((size_t)mtimeBytes)         : NULL;

    if ((hdr.nChunks && !out->docs) || (hdr.nTerms && !out->terms) ||
        (hdr.nPostings && !out->posts) || (hdr.strBytes && !out->strPool) ||
        (hdr.bodyBlobBytes && !out->bodyBlob) || (hdr.nFiles && !out->fileMtimes)) {
        close(fd);
        velaLexDestroy(out);
        errno = ENOMEM;
        return -1;
    }

    if ((docsBytes     && readAll(fd, out->docs, (size_t)docsBytes) != 0) ||
        (termsBytes    && readAll(fd, out->terms, (size_t)termsBytes) != 0) ||
        (postsBytes    && readAll(fd, out->posts, (size_t)postsBytes) != 0) ||
        (hdr.strBytes  && readAll(fd, out->strPool, (size_t)hdr.strBytes) != 0) ||
        (hdr.bodyBlobBytes && readAll(fd, out->bodyBlob, (size_t)hdr.bodyBlobBytes) != 0) ||
        (mtimeBytes    && readAll(fd, out->fileMtimes, (size_t)mtimeBytes) != 0)) {
        close(fd);
        velaLexDestroy(out);
        errno = EBADMSG;
        return -1;
    }
    close(fd);

    uint8_t digest[VELA_HASH_BYTES];
    if (computeVlexDigest(&hdr, out->docs, out->terms, out->posts, out->strPool,
                          out->bodyBlob, out->fileMtimes, digest) != 0 ||
        !sha256Equal(digest, hdr.payloadHash)) {
        velaLexDestroy(out);
        errno = EBADMSG;
        return -1;
    }

    if (hdr.strBytes > 0u && out->strPool[hdr.strBytes - 1u] != '\0') {
        velaLexDestroy(out);
        errno = EBADMSG;
        return -1;
    }

    uint64_t expectedPostOff = 0;
    const char *prevTerm = NULL;
    for (uint32_t i = 0; i < hdr.nTerms; i++) {
        const VelaLexTerm *tm = &out->terms[i];
        if (tm->strOff >= hdr.strBytes ||
            tm->nPost == 0u || tm->df != tm->nPost ||
            (uint64_t)tm->postOff != expectedPostOff ||
            (uint64_t)tm->postOff + (uint64_t)tm->nPost > hdr.nPostings) {
            velaLexDestroy(out);
            errno = EBADMSG;
            return -1;
        }
        const char *curTerm = out->strPool + tm->strOff;
        if (!*curTerm || (prevTerm && strcmp(prevTerm, curTerm) >= 0)) {
            velaLexDestroy(out);
            errno = EBADMSG;
            return -1;
        }
        prevTerm = curTerm;
        for (uint32_t j = 0; j < tm->nPost; j++) {
            uint32_t dId = out->posts[tm->postOff + j].docId;
            if (dId >= hdr.nChunks ||
                (j > 0u && dId <= out->posts[tm->postOff + j - 1u].docId)) {
                velaLexDestroy(out);
                errno = EBADMSG;
                return -1;
            }
        }
        expectedPostOff += tm->nPost;
    }
    if (expectedPostOff != hdr.nPostings) {
        velaLexDestroy(out);
        errno = EBADMSG;
        return -1;
    }

    for (uint32_t i = 0; i < hdr.nChunks; i++) {
        const VelaLexDoc *d = &out->docs[i];
        if (d->kind > VELA_LEX_KIND_IMG ||
            d->bodyRawLen > VELA_LEX_MAX_RAW_CHUNK ||
            (d->bodyRawLen == 0u) != (d->bodyCompLen == 0u) ||
            (uint64_t)d->bodyCompOff + (uint64_t)d->bodyCompLen > hdr.bodyBlobBytes) {
            velaLexDestroy(out);
            errno = EBADMSG;
            return -1;
        }
    }
    return 0;
}

void velaLexDestroy(VelaLex *lex) {
    if (!lex) return;
    free(lex->docs);
    free(lex->terms);
    free(lex->posts);
    free(lex->strPool);
    free(lex->bodyBlob);
    free(lex->fileMtimes);
    memset(lex, 0, sizeof(*lex));
}

uint64_t velaLexGetMtime(const VelaLex *lex, uint32_t fileIdx) {
    if (!lex || !lex->fileMtimes || fileIdx >= lex->hdr.nFiles) return 0ULL;
    return lex->fileMtimes[fileIdx];
}

int velaLexGetBody(const VelaLex *lex, uint32_t docId, char **outText, size_t *outLen) {
    if (!lex || !outText || docId >= lex->hdr.nChunks) return -1;
    *outText = NULL;
    if (outLen) *outLen = 0;

    const VelaLexDoc *d = &lex->docs[docId];
    if (d->bodyRawLen > VELA_LEX_MAX_RAW_CHUNK ||
        (d->bodyRawLen == 0u) != (d->bodyCompLen == 0u) ||
        (uint64_t)d->bodyCompOff + (uint64_t)d->bodyCompLen > lex->hdr.bodyBlobBytes) {
        return -1;
    }
    char *buf = malloc((size_t)d->bodyRawLen + 1u);
    if (!buf) return -1;
    if (d->bodyRawLen == 0u) {
        buf[0] = '\0';
        *outText = buf;
        return 0;
    }
    uLongf dstLen = (uLongf)d->bodyRawLen;
    if (uncompress((Bytef *)buf, &dstLen,
                   lex->bodyBlob + d->bodyCompOff,
                   (uLong)d->bodyCompLen) != Z_OK ||
        dstLen != d->bodyRawLen) {
        free(buf);
        return -1;
    }
    buf[dstLen] = '\0';
    *outText = buf;
    if (outLen) *outLen = (size_t)dstLen;
    return 0;
}

VelaQueryClass velaLexClassifyQuery(const char *query) {
    if (!query || !*query) return VELA_Q_NL;
    const char *q1 = strchr(query, '"');
    if (q1 && strchr(q1 + 1, '"')) return VELA_Q_PHRASE;

    size_t nTok = 0;
    bool anyHex = false, anyPart = false, anyPath = false, anyIdent = false;
    size_t i = 0, len = strlen(query);
    while (i < len) {
        while (i < len && isspace((unsigned char)query[i])) i++;
        if (i >= len) break;
        size_t s = i;
        while (i < len && !isspace((unsigned char)query[i])) i++;
        size_t tl = i - s;
        nTok++;

        char hx[VELA_LEX_TERM_CAP];
        size_t hl = 0;
        canonicalizeHex(query + s, tl, hx, &hl);
        if (hl > 0u) anyHex = true;

        bool hasSlash = false, hasDot = false, hasAlpha = false, hasDigit = false, hasUnder = false;
        for (size_t k = 0; k < tl; k++) {
            unsigned char c = (unsigned char)query[s + k];
            if (c == '/' || c == '\\') hasSlash = true;
            else if (c == '.') hasDot = true;
            else if (c == '_') hasUnder = true;
            else if (isalpha(c)) hasAlpha = true;
            else if (isdigit(c)) hasDigit = true;
        }
        if (hasSlash || (hasDot && hasAlpha && tl >= 4u)) anyPath = true;
        if (hasUnder || hasCamelTransition(query + s, tl)) anyIdent = true;
        if ((hasAlpha && hasDigit && tl >= 3u && hl == 0u) ||
            (!hasDot && isValidCompoundSpan(query + s, tl))) anyPart = true;
    }

    if (anyHex && nTok <= 3u) return VELA_Q_HEX;
    if (anyPath && nTok == 1u) return VELA_Q_PATH;
    if (anyPart && nTok <= 3u) return VELA_Q_PART;
    if (anyIdent && nTok <= 3u) return VELA_Q_IDENT;
    return VELA_Q_NL;
}

static const VelaLexTerm *findTerm(const VelaLex *lex, const char *normTok) {
    if (!lex || !lex->terms || lex->hdr.nTerms == 0u || !normTok || !*normTok) return NULL;
    uint32_t lo = 0, hi = lex->hdr.nTerms;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        int cmp = strcmp(lex->strPool + lex->terms[mid].strOff, normTok);
        if (cmp == 0) return &lex->terms[mid];
        if (cmp < 0) lo = mid + 1u;
        else hi = mid;
    }
    return NULL;
}

static bool isStopword(const char *norm) {
    static const char *const kStops[] = {
        "about", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
        "he", "her", "his", "how", "if", "in", "into", "is", "it", "its", "may",
        "me", "might", "my", "no", "not", "of", "on", "or", "our", "out", "shall",
        "she", "should", "so", "than", "that", "the", "their", "them", "then",
        "there", "these", "they", "this", "those", "to", "up", "was", "we", "were",
        "what", "when", "where", "which", "who", "why", "will", "with", "would",
        "you", "your"
    };
    size_t n = sizeof(kStops) / sizeof(kStops[0]);
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        int c = strcmp(kStops[mid], norm);
        if (c == 0) return true;
        if (c < 0) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

static void addUniqueTermBuf(char dst[][VELA_LEX_TERM_CAP], uint32_t *nDst,
                             const char *tok, size_t len) {
    if (!dst || !nDst || *nDst >= VELA_LEX_MAX_QTERMS || !tok || len == 0u || len >= VELA_LEX_TERM_CAP) return;
    char norm[VELA_LEX_TERM_CAP];
    for (size_t i = 0; i < len; i++) norm[i] = (char)tolower((unsigned char)tok[i]);
    norm[len] = '\0';
    for (uint32_t i = 0; i < *nDst; i++) {
        if (strcmp(dst[i], norm) == 0) return;
    }
    memcpy(dst[*nDst], norm, len + 1u);
    (*nDst)++;
}

static void addQueryTerm(VelaLexSearchRes *res, const char *tok, size_t len) {
    if (res->nQTerms >= VELA_LEX_MAX_QTERMS || len < 2u || len >= VELA_LEX_TERM_CAP) return;
    char norm[VELA_LEX_TERM_CAP];
    for (size_t i = 0; i < len; i++) norm[i] = (char)tolower((unsigned char)tok[i]);
    norm[len] = '\0';
    for (uint32_t i = 0; i < res->nQTerms; i++) {
        if (strcmp(res->qTerms[i], norm) == 0) return;
    }
    memcpy(res->qTerms[res->nQTerms], norm, len + 1u);
    res->nQTerms++;
}

static bool ciContains(const char *hay, size_t hayLen, const char *needle, size_t nLen) {
    if (!hay || !needle || nLen == 0 || hayLen < nLen) return false;
    for (size_t i = 0; i + nLen <= hayLen; i++) {
        if (strncasecmp(hay + i, needle, nLen) == 0) return true;
    }
    return false;
}

static bool isBoundedSepChar(unsigned char c) {
    return isalnum(c) || c == '_' || c == '-' || c == '.' || c == ':';
}

static bool ciContainsBounded(const char *hay, size_t hayLen, const char *needle, size_t nLen) {
    if (!hay || !needle || nLen == 0 || hayLen < nLen) return false;
    for (size_t i = 0; i + nLen <= hayLen; i++) {
        if (strncasecmp(hay + i, needle, nLen) == 0) {
            bool leftOk  = (i == 0u) || !isBoundedSepChar((unsigned char)hay[i - 1u]);
            bool rightOk = (i + nLen == hayLen) || !isBoundedSepChar((unsigned char)hay[i + nLen]);
            if (leftOk && rightOk) return true;
        }
    }
    return false;
}

static bool pathMatchesQueryExact(const char *path, const char *query, uint8_t *outMask) {
    if (!path || !*path || !query || !*query) return false;
    char normQ[256];
    size_t qLen = strlen(query);
    while (qLen > 0u && isspace((unsigned char)query[qLen - 1u])) qLen--;
    while (*query && isspace((unsigned char)*query)) { query++; qLen--; }
    if (qLen == 0u || qLen >= sizeof(normQ)) return false;
    for (size_t i = 0; i < qLen; i++) {
        normQ[i] = (query[i] == '\\') ? '/' : query[i];
    }
    normQ[qLen] = '\0';
    while (qLen > 1u && normQ[qLen - 1u] == '/') normQ[--qLen] = '\0';

    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    if (strcasecmp(base, normQ) == 0) {
        *outMask |= VELA_EXACT_BASE | VELA_EXACT_PATH;
        return true;
    }
    size_t pLen = strlen(path);
    if (pLen >= qLen) {
        const char *tail = path + (pLen - qLen);
        if (strcasecmp(tail, normQ) == 0 && (tail == path || tail[-1] == '/')) {
            *outMask |= VELA_EXACT_PATH;
            return true;
        }
    }
    return false;
}

static int exactTier(uint8_t mask) {
    if (mask & (VELA_EXACT_PHRASE | VELA_EXACT_PATH)) return 2;
    if (mask & (VELA_EXACT_SYM | VELA_EXACT_BASE)) return 1;
    return 0;
}

static int cmpLexHit(const void *a, const void *b) {
    const VelaLexHit *ha = (const VelaLexHit *)a;
    const VelaLexHit *hb = (const VelaLexHit *)b;
    int ta = exactTier(ha->exactMask);
    int tb = exactTier(hb->exactMask);
    if (ta != tb) return tb - ta;
    if (ha->bm25f > hb->bm25f) return -1;
    if (ha->bm25f < hb->bm25f) return 1;
    if (ha->matchedTerms != hb->matchedTerms) return (int)hb->matchedTerms - (int)ha->matchedTerms;
    return (ha->docId < hb->docId) ? -1 : (ha->docId > hb->docId ? 1 : 0);
}

typedef struct {
    uint32_t docId;
    float    score;
    float    fScore[VELA_NUM_FIELDS];
    uint8_t  exactMask;
    uint8_t  matched;
    uint16_t primarySymMask;
    uint16_t primaryBaseMask;
    uint16_t reqMask;
} AccSlot;

int velaLexSearch(const VelaLex *lex, const VelaDocs *docs,
                  const char *query, uint32_t k, VelaLexSearchRes *out) {
    return velaLexSearchFiltered(lex, docs, query, k, NULL, out);
}

static bool postHasDoc(const VelaLex *lex, const VelaLexTerm *tm, uint32_t docId);

/* The indexed singular or plural twin of a plain lowercase English word, or NULL. */
static const VelaLexTerm *findNumberTwin(const VelaLex *lex, const char *w) {
    size_t n = strlen(w);
    if (n < 4u || n + 3u > VELA_LEX_TERM_CAP) return NULL;
    for (size_t i = 0; i < n; i++) if (w[i] < 'a' || w[i] > 'z') return NULL;
    char t[VELA_LEX_TERM_CAP];
    const VelaLexTerm *tm = NULL;
    char last = w[n - 1u], prev = w[n - 2u];
    bool vowelY = strchr("aeiou", prev) != NULL;
    bool hiss = last == 'x' || last == 'z' || (last == 'h' && (prev == 'c' || prev == 's')) || last == 's';
    memcpy(t, w, n + 1u);
    if (last == 's' && prev != 's' && prev != 'u' && prev != 'i') {
        if (n >= 5u && strcmp(w + n - 3u, "ies") == 0) {
            memcpy(t + n - 3u, "y", 2u);
            tm = findTerm(lex, t);
            if (tm) return tm;
            memcpy(t, w, n + 1u);
        }
        if (prev == 'e' && n >= 6u && strchr("sxzho", w[n - 3u])) {
            t[n - 2u] = '\0';
            tm = findTerm(lex, t);
            if (tm) return tm;
            memcpy(t, w, n + 1u);
        }
        t[n - 1u] = '\0';
        return n >= 5u ? findTerm(lex, t) : NULL;
    }
    if (last == 'o') { /* potato -> potatoes, but router demo -> demos */
        memcpy(t + n, "es", 3u);
        tm = findTerm(lex, t);
        if (tm) return tm;
    }
    if (last == 'y' && !vowelY) memcpy(t + n - 1u, "ies", 4u);
    else if (hiss) memcpy(t + n, "es", 3u);
    else memcpy(t + n, "s", 2u);
    return findTerm(lex, t);
}

int velaLexSearchFiltered(const VelaLex *lex, const VelaDocs *docs,
                           const char *query, uint32_t k,
                           const VelaLexFilter *filterOpt, VelaLexSearchRes *out) {
    if (!lex || !query || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (k == 0u) return 0;
    if (k > VELA_MAX_TOPK) k = VELA_MAX_TOPK;

    uint64_t t0 = nowMonoNsLex();
    out->qClass = velaLexClassifyQuery(query);

    const char *q1 = strchr(query, '"');
    const char *q2 = q1 ? strchr(q1 + 1, '"') : NULL;
    const char *fullPhrase = NULL;
    size_t fullPhraseLen = 0;
    if (q1 && q2 && q2 > q1 + 1) {
        fullPhrase = q1 + 1;
        fullPhraseLen = (size_t)(q2 - (q1 + 1));
        size_t plen = fullPhraseLen;
        if (plen >= sizeof(out->phraseRaw)) {
            plen = sizeof(out->phraseRaw) - 1u;
            out->phraseTruncated = true;
        }
        memcpy(out->phraseRaw, fullPhrase, plen);
        out->phraseRaw[plen] = '\0';
    } else if (out->qClass != VELA_Q_NL) {
        const char *qs = query;
        size_t ql = strlen(query);
        while (ql > 0u && isspace((unsigned char)qs[ql - 1u])) ql--;
        while (*qs && isspace((unsigned char)*qs)) { qs++; ql--; }
        if (ql > 0u && ql < sizeof(out->literalRaw)) {
            memcpy(out->literalRaw, qs, ql);
            out->literalRaw[ql] = '\0';
        }
    }

    size_t len = strlen(query);
    bool hasNonStop = false;
    {
        size_t scan = 0;
        while (scan < len) {
            while (scan < len && !isIdentChar((unsigned char)query[scan])) scan++;
            if (scan >= len) break;
            size_t ss = scan;
            while (scan < len && isIdentChar((unsigned char)query[scan])) scan++;
            size_t sl = scan - ss;
            if (sl < 2u || sl >= VELA_LEX_TERM_CAP) continue;
            char norm[VELA_LEX_TERM_CAP];
            for (size_t m = 0; m < sl; m++) norm[m] = (char)tolower((unsigned char)query[ss + m]);
            norm[sl] = '\0';
            if (!isStopword(norm)) { hasNonStop = true; break; }
        }
    }

    char primaryExact[VELA_LEX_MAX_QTERMS][VELA_LEX_TERM_CAP];
    uint32_t nPrimaryExact = 0;
    char reqTerms[VELA_LEX_MAX_QTERMS][VELA_LEX_TERM_CAP];
    uint32_t nReqTerms = 0;

    typedef struct { size_t s; size_t tl; } TrigramSrc;
    TrigramSrc triSrcs[VELA_LEX_MAX_QTERMS];
    uint32_t nTriSrcs = 0;

    /* Emit up to 4 intact outer compound query tokens joined by '-', '.', ':' using shared validator */
    if (out->qClass != VELA_Q_PHRASE) {
        size_t ci = 0;
        uint32_t nComp = 0;
        while (ci < len && out->nQTerms < VELA_LEX_MAX_QTERMS && nComp < 4u) {
            while (ci < len && !isIdentChar((unsigned char)query[ci])) ci++;
            if (ci >= len) break;
            size_t cs = ci;
            bool sawSep = false;
            while (ci < len) {
                if (isIdentChar((unsigned char)query[ci])) ci++;
                else if (isCompoundSep((unsigned char)query[ci]) &&
                           ci + 1u < len && isIdentChar((unsigned char)query[ci + 1u])) {
                    sawSep = true;
                    ci++;
                } else break;
            }
            size_t cLen = ci - cs;
            if (sawSep && isValidCompoundSpan(query + cs, cLen)) {
                addQueryTerm(out, query + cs, cLen);
                nComp++;
                addUniqueTermBuf(primaryExact, &nPrimaryExact, query + cs, cLen);
            }
        }
    }

    size_t i = 0;
    while (i < len && out->nQTerms < VELA_LEX_MAX_QTERMS) {
        while (i < len && !isIdentChar((unsigned char)query[i])) i++;
        if (i >= len) break;
        size_t s = i;
        while (i < len && isIdentChar((unsigned char)query[i])) i++;
        size_t tl = i - s;
        if (tl < 2u || tl >= VELA_LEX_TERM_CAP) continue;

        char normTok[VELA_LEX_TERM_CAP];
        for (size_t m = 0; m < tl; m++) normTok[m] = (char)tolower((unsigned char)query[s + m]);
        normTok[tl] = '\0';
        if (out->qClass != VELA_Q_PHRASE && hasNonStop && isStopword(normTok)) {
            continue;
        }

        char hx[VELA_LEX_TERM_CAP];
        size_t hl = 0;
        canonicalizeHex(query + s, tl, hx, &hl);
        if (hl > 0u) addQueryTerm(out, hx, hl);
        addQueryTerm(out, query + s, tl);

        if (nReqTerms < VELA_LEX_MAX_QTERMS) {
            const char *rt = hl > 0u ? hx : normTok;
            size_t rl = hl > 0u ? hl : tl;
            bool dupReq = false;
            for (uint32_t r = 0; r < nReqTerms; r++) {
                if (strcmp(reqTerms[r], rt) == 0) { dupReq = true; break; }
            }
            if (!dupReq) {
                memcpy(reqTerms[nReqTerms], rt, rl + 1u);
                nReqTerms++;
            }
        }

        bool hasAlpha = false, hasDigit = false;
        bool isCodeSym = isCodeSymbolToken(query + s, tl, &hasAlpha, &hasDigit);
        if (isCodeSym || hl > 0u) {
            const char *srcT = hl > 0u ? hx : normTok;
            size_t srcL = hl > 0u ? hl : tl;
            addUniqueTermBuf(primaryExact, &nPrimaryExact, srcT, srcL);
        }

        size_t si = 0;
        while (si < tl && out->nQTerms < VELA_LEX_MAX_QTERMS) {
            while (si < tl && !isalnum((unsigned char)query[s + si])) si++;
            if (si >= tl) break;
            size_t subS = si++;
            while (si < tl && isalnum((unsigned char)query[s + si])) {
                unsigned char p = (unsigned char)query[s + si - 1u];
                unsigned char c = (unsigned char)query[s + si];
                unsigned char nx = (si + 1u < tl) ? (unsigned char)query[s + si + 1u] : 0;
                if (islower(p) && isupper(c)) break;
                if (isupper(p) && isupper(c) && nx && islower(nx)) break;
                si++;
            }
            if (si - subS >= 2u && si - subS < tl) {
                char subNorm[VELA_LEX_TERM_CAP];
                for (size_t m = 0; m < si - subS; m++) {
                    subNorm[m] = (char)tolower((unsigned char)query[s + subS + m]);
                }
                subNorm[si - subS] = '\0';
                if (!hasNonStop || !isStopword(subNorm)) {
                    addQueryTerm(out, query + s + subS, si - subS);
                }
            }
        }

        if (hasAlpha && hasDigit && tl >= 5u && hl == 0u && nTriSrcs < VELA_LEX_MAX_QTERMS) {
            triSrcs[nTriSrcs++] = (TrigramSrc){ s, tl };
        }
    }

    /* Add part-number trigrams AFTER primary/split terms so trigrams never starve primary words */
    for (uint32_t ts = 0; ts < nTriSrcs && out->nQTerms < VELA_LEX_MAX_QTERMS; ts++) {
        for (size_t g = 0; g + 3u <= triSrcs[ts].tl && out->nQTerms < VELA_LEX_MAX_QTERMS; g++) {
            addQueryTerm(out, query + triSrcs[ts].s + g, 3u);
        }
    }

    if (out->nQTerms == 0u || lex->hdr.nChunks == 0u) {
        /* Fallback scan for tokenless quoted phrases (e.g. "a b") */
        if (out->qClass == VELA_Q_PHRASE && fullPhrase && fullPhraseLen > 0u && lex->hdr.nChunks > 0u) {
            uint32_t found = 0;
            for (uint32_t dId = 0; dId < lex->hdr.nChunks && found < k; dId++) {
                if (filterOpt) {
                    const char *pStr = NULL;
                    if (docs && dId < docs->hdr.nChunks) {
                        (void)velaDocsGetChunk(docs, dId, NULL, &pStr, NULL, NULL, NULL);
                    }
                    if (!velaLexMatchFilter(lex, docs, dId, false, lex->docs[dId].kind, pStr, filterOpt)) {
                        continue;
                    }
                }
                char *body = NULL;
                size_t bLen = 0;
                if (velaLexGetBody(lex, dId, &body, &bLen) == 0 && body) {
                    if (ciContains(body, bLen, fullPhrase, fullPhraseLen)) {
                        out->hits[found++] = (VelaLexHit){
                            .docId = dId, .bm25f = 10.0f, .exactMask = VELA_EXACT_PHRASE
                        };
                        out->nExact++;
                    }
                    free(body);
                }
            }
            out->nHits = found;
        }
        if (out->qClass != VELA_Q_NL && out->nExact == 0u) out->missedExact = true;
        out->elapsedMs = (double)(nowMonoNsLex() - t0) * 1e-6;
        return 0;
    }

    static const float wf[VELA_NUM_FIELDS] = { 1.0f, 4.0f, 3.0f, 1.5f };
    static const float bf[VELA_NUM_FIELDS] = { 0.75f, 0.25f, 0.20f, 0.30f };

    uint32_t accCap = 2048u;
    uint32_t accCount = 0;
    AccSlot *acc = calloc(accCap, sizeof(AccSlot));
    uint32_t hashCap = 4096u;
    uint32_t *docMap = malloc(hashCap * sizeof(uint32_t));
    if (!acc || !docMap) { free(acc); free(docMap); return -1; }
    memset(docMap, 0xFF, hashCap * sizeof(uint32_t));

    double N = (double)lex->hdr.nChunks;
    /* Each word is scored first as typed; its singular/plural twin then adds only documents that
     * lack the typed word, at a reduced weight, so existing scores never change. */
    bool useTwins = out->qClass != VELA_Q_PHRASE && out->qClass != VELA_Q_PATH;
    for (uint32_t step = 0; step < out->nQTerms * 2u; step++) {
        uint32_t qi = step / 2u;
        bool twin = (step & 1u) != 0u;
        if (twin && !useTwins) continue;
        const VelaLexTerm *typed = findTerm(lex, out->qTerms[qi]);
        const VelaLexTerm *tm = twin ? findNumberTwin(lex, out->qTerms[qi]) : typed;
        if (!tm || tm->nPost == 0u) continue;

        double df = (double)tm->df + (twin && typed ? (double)typed->df : 0.0);
        float idf = (float)log1p((N - df + 0.5) / (df + 0.5));
        if (!(idf >= 0.05f)) idf = 0.05f;
        if (twin) idf *= 0.4f;
        else out->qIdf[qi] = idf;

        int primaryIdx = -1;
        for (uint32_t pi = 0; pi < nPrimaryExact; pi++) {
            if (strcmp(out->qTerms[qi], primaryExact[pi]) == 0) {
                primaryIdx = (int)pi;
                break;
            }
        }
        int reqIdx = -1;
        for (uint32_t ri = 0; ri < nReqTerms; ri++) {
            if (strcmp(out->qTerms[qi], reqTerms[ri]) == 0) {
                reqIdx = (int)ri;
                break;
            }
        }

        for (uint32_t j = 0; j < tm->nPost; j++) {
            const VelaLexPost *p = &lex->posts[tm->postOff + j];
            uint32_t dId = p->docId;
            if (dId >= lex->hdr.nChunks) continue;
            if (twin && postHasDoc(lex, typed, dId)) continue;

            if ((uint64_t)(accCount + 1u) * 10u >= (uint64_t)hashCap * 7u) {
                if (hashCap > UINT32_MAX / 2u) { free(acc); free(docMap); return -1; }
                uint32_t nh = hashCap * 2u;
                uint32_t *nm = malloc((size_t)nh * sizeof(uint32_t));
                if (!nm) { free(acc); free(docMap); return -1; }
                memset(nm, 0xFF, (size_t)nh * sizeof(uint32_t));
                for (uint32_t a = 0; a < accCount; a++) {
                    uint32_t sl = (acc[a].docId * 2654435761u) & (nh - 1u);
                    while (nm[sl] != UINT32_MAX) sl = (sl + 1u) & (nh - 1u);
                    nm[sl] = a;
                }
                free(docMap);
                docMap = nm;
                hashCap = nh;
            }

            uint32_t sl = (dId * 2654435761u) & (hashCap - 1u);
            uint32_t aIdx = UINT32_MAX;
            while (docMap[sl] != UINT32_MAX) {
                uint32_t cand = docMap[sl];
                if (acc[cand].docId == dId) { aIdx = cand; break; }
                sl = (sl + 1u) & (hashCap - 1u);
            }
            if (aIdx == UINT32_MAX) {
                if (accCount == accCap) {
                    if (accCap > UINT32_MAX / 2u) { free(acc); free(docMap); return -1; }
                    uint32_t naCap = accCap * 2u;
                    AccSlot *na = realloc(acc, (size_t)naCap * sizeof(AccSlot));
                    if (!na) { free(acc); free(docMap); return -1; }
                    acc = na;
                    accCap = naCap;
                }
                aIdx = accCount++;
                memset(&acc[aIdx], 0, sizeof(AccSlot));
                acc[aIdx].docId = dId;
                docMap[sl] = aIdx;
            }

            const VelaLexDoc *ld = &lex->docs[dId];
            double contrib[VELA_NUM_FIELDS] = {0};
            double T = 0.0;
            for (int f = 0; f < VELA_NUM_FIELDS; f++) {
                if (p->tf[f] == 0u || ld->fieldLen[f] == 0u) continue;
                float avgL = lex->hdr.avgFieldLen[f] > 0.0f ? lex->hdr.avgFieldLen[f] : 1.0f;
                double denom = 1.0 - (double)bf[f] + (double)bf[f] * ((double)ld->fieldLen[f] / (double)avgL);
                if (denom < 0.05) denom = 0.05;
                contrib[f] = (double)wf[f] * ((double)p->tf[f] / denom);
                T += contrib[f];
            }
            if (T > 0.0) {
                double termScore = (double)idf * ((2.2 * T) / (1.2 + T));
                acc[aIdx].score += (float)termScore;
                for (int f = 0; f < VELA_NUM_FIELDS; f++) {
                    if (contrib[f] > 0.0) {
                        acc[aIdx].fScore[f] += (float)(termScore * (contrib[f] / T));
                    }
                }
            }
            if (acc[aIdx].matched < 255u) acc[aIdx].matched++;

            if (twin) continue; /* a twin is never an exact match */
            if (reqIdx >= 0 && reqIdx < 16) acc[aIdx].reqMask |= (uint16_t)(1u << reqIdx);
            if (primaryIdx >= 0 && primaryIdx < 16) {
                if (p->tf[VELA_FIELD_SYM] > 0u)  acc[aIdx].primarySymMask  |= (uint16_t)(1u << primaryIdx);
                if (p->tf[VELA_FIELD_BASE] > 0u) acc[aIdx].primaryBaseMask |= (uint16_t)(1u << primaryIdx);
            }
        }
    }
    free(docMap);

    if (accCount == 0u) {
        free(acc);
        if (out->qClass != VELA_Q_NL) out->missedExact = true;
        out->elapsedMs = (double)(nowMonoNsLex() - t0) * 1e-6;
        return 0;
    }

    uint16_t needPrimaryMask = (nPrimaryExact > 0u && nPrimaryExact <= 16u)
        ? (uint16_t)((1u << nPrimaryExact) - 1u) : 0u;
    uint16_t needReqMask = (nReqTerms > 0u && nReqTerms <= 16u)
        ? (uint16_t)((1u << nReqTerms) - 1u) : 0u;

    VelaLexHit *allHits = malloc((size_t)accCount * sizeof(VelaLexHit));
    if (!allHits) { free(acc); return -1; }
    for (uint32_t a = 0; a < accCount; a++) {
        uint8_t em = acc[a].exactMask;
        if (out->qClass != VELA_Q_PHRASE && out->qClass != VELA_Q_PATH &&
            out->qClass != VELA_Q_NL && needPrimaryMask != 0u &&
            (needReqMask == 0u || (acc[a].reqMask & needReqMask) == needReqMask)) {
            if ((acc[a].primarySymMask & needPrimaryMask) == needPrimaryMask)   em |= VELA_EXACT_SYM;
            if ((acc[a].primaryBaseMask & needPrimaryMask) == needPrimaryMask) em |= VELA_EXACT_BASE;
        }
        allHits[a] = (VelaLexHit){
            .docId        = acc[a].docId,
            .bm25f        = acc[a].score,
            .exactMask    = em,
            .matchedTerms = acc[a].matched,
            .totalTerms   = (uint8_t)out->nQTerms
        };
        for (int f = 0; f < VELA_NUM_FIELDS; f++) allHits[a].fieldScore[f] = acc[a].fScore[f];
    }
    free(acc);

    qsort(allHits, accCount, sizeof(VelaLexHit), cmpLexHit);

    if (out->qClass == VELA_Q_PHRASE && fullPhrase && fullPhraseLen > 0u) {
        uint32_t checked = 0;
        for (uint32_t c = 0; c < accCount; c++) {
            /* Check all multi-term candidates plus top 512 BM25F candidates */
            if (allHits[c].matchedTerms < out->nQTerms && checked >= 512u) continue;
            checked++;
            char *body = NULL;
            size_t bLen = 0;
            if (velaLexGetBody(lex, allHits[c].docId, &body, &bLen) == 0 && body) {
                if (ciContains(body, bLen, fullPhrase, fullPhraseLen)) {
                    allHits[c].exactMask |= VELA_EXACT_PHRASE;
                }
                free(body);
            }
        }
        qsort(allHits, accCount, sizeof(VelaLexHit), cmpLexHit);
    } else if (out->qClass == VELA_Q_PATH) {
        size_t litLen = strlen(out->literalRaw);
        uint32_t bodyChecked = 0;
        for (uint32_t c = 0; c < accCount; c++) {
            if (docs) {
                const char *pStr = NULL;
                if (velaDocsGetChunk(docs, allHits[c].docId, NULL, &pStr, NULL, NULL, NULL) == 0 && pStr) {
                    (void)pathMatchesQueryExact(pStr, query, &allHits[c].exactMask);
                }
            }
            if (!(allHits[c].exactMask & VELA_EXACT_PATH) && litLen > 0u &&
                (allHits[c].matchedTerms >= nReqTerms || bodyChecked < 512u)) {
                bodyChecked++;
                char *body = NULL;
                size_t bLen = 0;
                if (velaLexGetBody(lex, allHits[c].docId, &body, &bLen) == 0 && body) {
                    if (ciContainsBounded(body, bLen, out->literalRaw, litLen)) {
                        allHits[c].exactMask |= VELA_EXACT_SYM;
                    }
                    free(body);
                }
            }
        }
        qsort(allHits, accCount, sizeof(VelaLexHit), cmpLexHit);
    }

    uint32_t take = 0;
    for (uint32_t c = 0; c < accCount && take < k; c++) {
        if (filterOpt) {
            const char *pStr = NULL;
            if (docs && allHits[c].docId < docs->hdr.nChunks) {
                (void)velaDocsGetChunk(docs, allHits[c].docId, NULL, &pStr, NULL, NULL, NULL);
            }
            if (!velaLexMatchFilter(lex, docs, allHits[c].docId, false,
                                    lex->docs[allHits[c].docId].kind, pStr, filterOpt)) {
                continue;
            }
        }
        out->hits[take++] = allHits[c];
        if (allHits[c].exactMask != 0u) out->nExact++;
    }
    out->nHits = take;
    if (out->qClass != VELA_Q_NL && out->nExact == 0u) {
        out->missedExact = true;
    }
    free(allHits);
    out->elapsedMs = (double)(nowMonoNsLex() - t0) * 1e-6;
    return 0;
}

typedef struct {
    VelaFusedHit h;
} FuseEntry;

static int pathMirrorPenalty(const char *path) {
    if (!path || !*path) return 2;
    size_t len = strlen(path);
    if (ciContains(path, len, "/mnt/hd1/notes/projects/velaUma/", 32u)) return 1;
    if (ciContains(path, len, "/rawResearch/", 13u) ||
        ciContains(path, len, "/salvaged/", 10u) ||
        ciContains(path, len, "/backups/", 9u) ||
        ciContains(path, len, "/old/", 5u) ||
        ciContains(path, len, "Copy of ", 8u)) {
        return 1;
    }
    return 0;
}

static int cmpFuseEntry(const void *a, const void *b) {
    const FuseEntry *fa = (const FuseEntry *)a;
    const FuseEntry *fb = (const FuseEntry *)b;
    int ta = fa->h.isExact ? exactTier(fa->h.exactMask) : 0;
    int tb = fb->h.isExact ? exactTier(fb->h.exactMask) : 0;
    if (ta != tb) return tb - ta;
    /* Strict transitive weak ordering: penalty for mirror/backup copies */
    float effA = fa->h.rrfScore - 0.0005f * (float)pathMirrorPenalty(fa->h.path);
    float effB = fb->h.rrfScore - 0.0005f * (float)pathMirrorPenalty(fb->h.path);
    if (effA > effB) return -1;
    if (effA < effB) return 1;
    if (fa->h.rrfScore > fb->h.rrfScore) return -1;
    if (fa->h.rrfScore < fb->h.rrfScore) return 1;
    if (fa->h.bm25f > fb->h.bm25f) return -1;
    if (fa->h.bm25f < fb->h.bm25f) return 1;
    if (fa->h.mtime != fb->h.mtime) return (fa->h.mtime > fb->h.mtime) ? -1 : 1;
    return (fa->h.origId < fb->h.origId) ? -1 : (fa->h.origId > fb->h.origId ? 1 : 0);
}

static bool postHasDoc(const VelaLex *lex, const VelaLexTerm *tm, uint32_t docId) {
    if (!lex || !tm || tm->nPost == 0u) return false;
    uint32_t lo = 0, hi = tm->nPost;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        uint32_t d = lex->posts[tm->postOff + mid].docId;
        if (d == docId) return true;
        if (d < docId) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

/* Whole folder or file names only: "Net" must not match "Networking". A leading '/' anchors
 * the filter at the start of the path; a file name may be given without its extension.
 * With `prefix`, the last name may be cut short ("vela" for "velaUma"); callers use that
 * only when no indexed file matches the whole name. */
bool velaLexPathMatches(const char *path, const char *want, bool prefix) {
    if (!want || !want[0]) return true;
    if (!path) return false;
    bool anchored = want[0] == '/';
    if (want[0] == '.' && want[1] == '/') want += 2;
    size_t wl = strlen(want), pl = strlen(path);
    while (wl > 0u && want[wl - 1u] == '/') wl--;
    if (wl == 0u) return true;
    for (size_t i = 0; i + wl <= pl; i++) {
        if (anchored && i > 0u) return false;
        if (i > 0u && path[i - 1u] != '/') continue;
        if (strncasecmp(path + i, want, wl) != 0) continue;
        const char *end = path + i + wl;
        if (prefix || *end == '\0' || *end == '/') return true;
        if (*end == '.' && !strchr(end, '/') && !strchr(end + 1, '.')) return true;
    }
    return false;
}

bool velaLexMatchFilter(const VelaLex *lexOpt, const VelaDocs *docsOpt,
                        uint64_t origId, bool isVis,
                        uint8_t kind, const char *path, const VelaLexFilter *flt) {
    if (!flt) return true;
    if (flt->kind >= 0 && kind != (uint8_t)flt->kind) return false;
    if (flt->hasNewer) {
        if (isVis || !lexOpt || !docsOpt || origId >= docsOpt->hdr.nChunks) return false;
        uint32_t fidx = docsOpt->chunks[origId].fileIdx;
        uint64_t mt = velaLexGetMtime(lexOpt, fidx);
        if (mt == 0ULL || mt < flt->newerThan) return false;
    }
    if (flt->ext[0]) {
        if (!path) return false;
        char extBuf[40];
        if (flt->ext[0] == '.') {
            snprintf(extBuf, sizeof(extBuf), "%s", flt->ext);
        } else {
            snprintf(extBuf, sizeof(extBuf), ".%s", flt->ext);
        }
        if (!strEndsWithI(path, extBuf)) return false;
    }
    if (!velaLexPathMatches(path, flt->pathSub, flt->pathPrefix)) return false;
    if (flt->nNeg > 0u) {
        for (uint32_t i = 0; i < flt->nNeg; i++) {
            const char *nt = flt->negTerms[i];
            size_t nl = strlen(nt);
            if (!nl) continue;
            if (path && ciContains(path, strlen(path), nt, nl)) return false;
            if (!isVis && lexOpt && origId < lexOpt->hdr.nChunks) {
                const VelaLexTerm *tm = findTerm(lexOpt, nt);
                if (tm && postHasDoc(lexOpt, tm, (uint32_t)origId)) return false;
            }
        }
    }
    return true;
}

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
                        VelaFusedHit *outHits) {
    return velaHybridFuseFiltered(lexOpt, docs, denseTk, denseIdxOpt, lexResOpt,
                                  visCandsOpt, nVisCands, visCosTau, rrfK, top,
                                  grouped, NULL, outHits);
}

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
                                VelaFusedHit *outHits) {
    return velaHybridFuseEx(lexOpt, docs, denseTk, denseIdxOpt, lexResOpt,
                            visCandsOpt, nVisCands, visCosTau, rrfK, top,
                            grouped, filterOpt, NULL, outHits);
}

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
                          VelaFusedHit *outHits) {
    if (statsOpt) memset(statsOpt, 0, sizeof(*statsOpt));
    if (!outHits || top == 0u) {
        if (statsOpt) statsOpt->lowConfidence = true;
        return 0;
    }
    uint64_t tFuse0 = nowMonoNsLex();
    if (rrfK == 0u) rrfK = 60u;

    bool exactFirstMode = lexResOpt && (lexResOpt->qClass != VELA_Q_NL);
    float wDense = exactFirstMode ? 0.65f : 1.00f;
    float wLex   = exactFirstMode ? 1.25f : 0.90f;
    float wVis   = 0.96f;

    uint64_t cap64 = (uint64_t)(denseTk ? denseTk->count : 0u)
                   + (uint64_t)(lexResOpt ? lexResOpt->nHits : 0u)
                   + (uint64_t)nVisCands + 8ULL;
    if (cap64 > (uint64_t)UINT32_MAX || cap64 > SIZE_MAX / sizeof(FuseEntry)) return 0;
    uint32_t cap = (uint32_t)cap64;
    FuseEntry *entries = calloc(cap, sizeof(FuseEntry));
    if (!entries) return 0;
    uint32_t nEnt = 0;

    if (denseTk && denseTk->items) {
        for (uint32_t i = 0; i < denseTk->count && nEnt < cap; i++) {
            uint64_t oid = denseIdxOpt ? velaIndexOrigId(denseIdxOpt, denseTk->items[i].docId)
                                       : denseTk->items[i].docId;
            FuseEntry *e = &entries[nEnt++];
            e->h.origId     = oid;
            e->h.denseScore = denseTk->items[i].score;
            e->h.denseRank  = i + 1u;
            e->h.rrfScore   = wDense / (float)((uint64_t)rrfK + (uint64_t)i + 1u);
            if (docs && oid < docs->hdr.nChunks) {
                (void)velaDocsGetChunk(docs, oid, &e->h.fileIdx, &e->h.path,
                                       &e->h.startLine, &e->h.endLine, &e->h.snippet);
                e->h.mtime = velaLexGetMtime(lexOpt, e->h.fileIdx);
            }
            if (lexOpt && oid < lexOpt->hdr.nChunks) {
                e->h.kind = lexOpt->docs[oid].kind;
            } else {
                e->h.kind = (uint8_t)velaLexInferKind(e->h.path, e->h.startLine, e->h.endLine);
            }
        }
    }

    if (lexResOpt) {
        for (uint32_t i = 0; i < lexResOpt->nHits; i++) {
            const VelaLexHit *lh = &lexResOpt->hits[i];
            uint64_t oid = lh->docId;
            uint32_t found = UINT32_MAX;
            for (uint32_t j = 0; j < nEnt; j++) {
                if (!entries[j].h.isVis && entries[j].h.origId == oid) { found = j; break; }
            }
            FuseEntry *e;
            if (found != UINT32_MAX) {
                e = &entries[found];
            } else {
                if (nEnt >= cap) continue;
                e = &entries[nEnt++];
                e->h.origId = oid;
                if (docs && oid < docs->hdr.nChunks) {
                    (void)velaDocsGetChunk(docs, oid, &e->h.fileIdx, &e->h.path,
                                           &e->h.startLine, &e->h.endLine, &e->h.snippet);
                    e->h.mtime = velaLexGetMtime(lexOpt, e->h.fileIdx);
                }
                if (lexOpt && oid < lexOpt->hdr.nChunks) {
                    e->h.kind = lexOpt->docs[oid].kind;
                } else {
                    e->h.kind = (uint8_t)velaLexInferKind(e->h.path, e->h.startLine, e->h.endLine);
                }
            }
            e->h.lexRank      = i + 1u;
            e->h.bm25f        = lh->bm25f;
            e->h.exactMask    = lh->exactMask;
            e->h.matchedTerms = lh->matchedTerms;
            e->h.isExact      = (lh->exactMask != 0u);
            e->h.rrfScore += wLex / (float)((uint64_t)rrfK + (uint64_t)i + 1u);
            for (int f = 0; f < VELA_NUM_FIELDS; f++) e->h.fieldScore[f] = lh->fieldScore[f];
        }
    }

    if (visCandsOpt && nVisCands > 0u) {
        for (uint32_t i = 0; i < nVisCands; i++) {
            const VelaVisCand *vc = &visCandsOpt[i];
            if (!isfinite(vc->cosEst)) continue;
            if (visCosTau >= 0.0f && vc->cosEst < visCosTau - 1e-6f) continue;

            uint8_t vk = (uint8_t)velaLexInferKind(vc->path, vc->startLine, vc->endLine);
            bool merged = false;
            bool dupVis = false;
            for (uint32_t j = 0; j < nEnt; j++) {
                if (!entries[j].h.path || !vc->path) continue;
                if (strcmp(entries[j].h.path, vc->path) != 0) continue;
                bool samePage = (vk != VELA_LEX_KIND_PDF || entries[j].h.startLine == vc->startLine);
                if (!samePage) continue;

                if (entries[j].h.isVis) {
                    dupVis = true;
                    break;
                }
                if (entries[j].h.visRank == 0u) {
                    entries[j].h.rrfScore += wVis / (float)((uint64_t)rrfK + (uint64_t)i + 1u);
                    entries[j].h.visRank   = i + 1u;
                    entries[j].h.cosEst    = vc->cosEst;
                }
                merged = true;
            }
            if (!merged && !dupVis && nEnt < cap) {
                FuseEntry *e = &entries[nEnt++];
                e->h.origId    = vc->origId;
                e->h.fileIdx   = vc->fileIdx;
                e->h.startLine = vc->startLine;
                e->h.endLine   = vc->endLine;
                e->h.kind      = vk;
                e->h.isVis     = true;
                e->h.cosEst    = vc->cosEst;
                e->h.visRank   = i + 1u;
                e->h.rrfScore  = wVis / (float)((uint64_t)rrfK + (uint64_t)i + 1u);
                e->h.path      = vc->path;
                e->h.snippet   = vc->snippet;
            }
        }
    }

    qsort(entries, nEnt, sizeof(FuseEntry), cmpFuseEntry);

    uint32_t nOut = 0;
    uint32_t nearDups = 0;
    const char **collapsedPaths = calloc(nEnt ? nEnt : 1u, sizeof(const char *));
    int32_t *collapsedTargets = calloc(nEnt ? nEnt : 1u, sizeof(int32_t));
    uint32_t nCollapsedPaths = 0;

    for (uint32_t i = 0; i < nEnt; i++) {
        const VelaFusedHit *cand = &entries[i].h;
        if (filterOpt && !velaLexMatchFilter(lexOpt, docs, cand->origId, cand->isVis, cand->kind, cand->path, filterOpt)) {
            continue;
        }
        if (grouped && cand->path) {
            int existing = -1;
            for (uint32_t o = 0; o < nOut; o++) {
                if (outHits[o].path && strcmp(outHits[o].path, cand->path) == 0) {
                    existing = (int)o;
                    break;
                }
            }
            if (existing >= 0) {
                outHits[existing].moreInFile++;
                if (!cand->isVis && outHits[existing].extraCount < 2u) {
                    outHits[existing].extraChunkIds[outHits[existing].extraCount++] = cand->origId;
                }
                continue;
            }
            if (collapsedPaths) {
                int cpTarget = -1;
                for (uint32_t cp = 0; cp < nCollapsedPaths; cp++) {
                    if (strcmp(collapsedPaths[cp], cand->path) == 0) {
                        cpTarget = collapsedTargets[cp];
                        break;
                    }
                }
                if (cpTarget >= 0 && cpTarget < (int)nOut) {
                    outHits[cpTarget].moreInFile++;
                    continue;
                }
            }
        }
        /* SimHash64 near-duplicate collapse across different paths (Hamming <= 3) */
        if (lexOpt && !cand->isVis && cand->origId < lexOpt->hdr.nChunks) {
            uint64_t shA = lexOpt->docs[cand->origId].simhash64;
            if (shA != 0ULL) {
                int dupTarget = -1;
                for (uint32_t o = 0; o < nOut; o++) {
                    if (outHits[o].isVis || outHits[o].origId >= lexOpt->hdr.nChunks) continue;
                    if (outHits[o].path && cand->path && strcmp(outHits[o].path, cand->path) == 0) continue;
                    uint64_t shB = lexOpt->docs[outHits[o].origId].simhash64;
                    if (shB != 0ULL && __builtin_popcountll(shA ^ shB) <= 3) {
                        if (!cand->isExact || outHits[o].isExact) {
                            dupTarget = (int)o;
                            break;
                        }
                    }
                }
                if (dupTarget >= 0) {
                    outHits[dupTarget].nDups++;
                    nearDups++;
                    if (grouped && cand->path && collapsedPaths && collapsedTargets && nCollapsedPaths < nEnt) {
                        collapsedPaths[nCollapsedPaths] = cand->path;
                        collapsedTargets[nCollapsedPaths] = dupTarget;
                        nCollapsedPaths++;
                    }
                    continue;
                }
            }
        }
        if (nOut < top) {
            outHits[nOut++] = *cand;
        } else if (!grouped) {
            break;
        }
    }
    free(collapsedPaths);
    free(collapsedTargets);

    if (statsOpt) {
        statsOpt->fuseMs = (double)(nowMonoNsLex() - tFuse0) * 1e-6;
        statsOpt->nNearDupsCollapsed = nearDups;
        bool anyExact = false;
        for (uint32_t o = 0; o < nOut; o++) {
            if (outHits[o].isExact) { anyExact = true; break; }
        }
        if (nOut == 0u) {
            statsOpt->lowConfidence = true;
        } else if (lexResOpt && lexResOpt->missedExact) {
            statsOpt->lowConfidence = true;
        } else if (!anyExact && outHits[0].lexRank == 0u && !outHits[0].isVis) {
            statsOpt->lowConfidence = true;
        } else if (!anyExact && lexResOpt &&
                   ((lexResOpt->nQTerms >= 2u &&
                     (outHits[0].denseRank == 0u || outHits[0].denseScore < 1950) &&
                     (outHits[0].bm25f < 8.0f ||
                      (outHits[0].matchedTerms <= 1u && outHits[0].bm25f < 18.0f))) ||
                    (lexResOpt->nQTerms == 1u && outHits[0].bm25f < 3.0f &&
                     (outHits[0].denseRank == 0u || outHits[0].denseScore < 1850)))) {
            statsOpt->lowConfidence = true;
        }
    }

    free(entries);
    return nOut;
}

static size_t sanitizeByteStep(const char *s, size_t n, size_t i, char *out, size_t outCap, size_t *pos) {
    unsigned char c = (unsigned char)s[i];
    if (c == '\t' || c == '\n' || c == '\r') {
        if (*pos + 1u < outCap) out[(*pos)++] = ' ';
        return 1u;
    }
    if (c < 0x20u || c == 0x7fu) {
        return 1u;
    }
    if (c < 0x80u) {
        if (*pos + 1u < outCap) out[(*pos)++] = (char)c;
        return 1u;
    }
    /* Valid UTF-8 multibyte sequences: preserve valid codepoints, strip C1 (U+0080..U+009F) & invalid bytes */
    if ((c & 0xE0u) == 0xC0u && c >= 0xC2u && i + 1u < n) {
        unsigned char c1 = (unsigned char)s[i + 1u];
        if ((c1 & 0xC0u) == 0x80u) {
            if (c == 0xC2u && c1 >= 0x80u && c1 <= 0x9Fu) return 2u;
            if (*pos + 2u < outCap) { out[(*pos)++] = (char)c; out[(*pos)++] = (char)c1; }
            return 2u;
        }
    } else if ((c & 0xF0u) == 0xE0u && i + 2u < n) {
        unsigned char c1 = (unsigned char)s[i + 1u], c2 = (unsigned char)s[i + 2u];
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)(c1 & 0x3Fu) << 6) | (uint32_t)(c2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                if (*pos + 3u < outCap) { out[(*pos)++] = (char)c; out[(*pos)++] = (char)c1; out[(*pos)++] = (char)c2; }
                return 3u;
            }
        }
    } else if ((c & 0xF8u) == 0xF0u && c <= 0xF4u && i + 3u < n) {
        unsigned char c1 = (unsigned char)s[i + 1u], c2 = (unsigned char)s[i + 2u], c3 = (unsigned char)s[i + 3u];
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)(c1 & 0x3Fu) << 12) |
                          ((uint32_t)(c2 & 0x3Fu) << 6) | (uint32_t)(c3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                if (*pos + 4u < outCap) {
                    out[(*pos)++] = (char)c; out[(*pos)++] = (char)c1;
                    out[(*pos)++] = (char)c2; out[(*pos)++] = (char)c3;
                }
                return 4u;
            }
        }
    }
    return 1u;
}

static void appendHighlightSpan(const char *s, size_t n, const VelaLexSearchRes *lexRes,
                                bool ansiColor, bool plainBracket,
                                char *out, size_t outCap, size_t *pos) {
    size_t i = 0;
    while (i < n && *pos + 8u < outCap) {
        size_t bestOff = n, bestLen = 0;
        if (lexRes) {
            const char *lits[2] = { lexRes->phraseRaw, lexRes->literalRaw };
            for (int li = 0; li < 2; li++) {
                const char *lit = lits[li];
                size_t ll = lit ? strlen(lit) : 0u;
                if (ll >= 2u && i + ll <= n && strncasecmp(s + i, lit, ll) == 0) {
                    bool leftOk = (i == 0 || !isIdentChar((unsigned char)s[i - 1u]));
                    bool rightOk = (i + ll == n || !isIdentChar((unsigned char)s[i + ll]));
                    if (leftOk && rightOk && ll > bestLen) {
                        bestOff = i;
                        bestLen = ll;
                    }
                }
            }
            for (uint32_t t = 0; t < lexRes->nQTerms; t++) {
                size_t tl = strlen(lexRes->qTerms[t]);
                if (tl < 2u || i + tl > n) continue;
                if (strncasecmp(s + i, lexRes->qTerms[t], tl) == 0) {
                    bool leftAlnum  = (i > 0u && isalnum((unsigned char)s[i - 1u]));
                    bool rightAlnum = (i + tl < n && isalnum((unsigned char)s[i + tl]));
                    bool leftCamel  = (tl >= 4u && i > 0u && islower((unsigned char)s[i - 1u]) && isupper((unsigned char)s[i]));
                    bool rightCamel = (tl >= 4u && i + tl < n && islower((unsigned char)s[i + tl - 1u]) && isupper((unsigned char)s[i + tl]));
                    bool leftOk  = !leftAlnum || leftCamel;
                    bool rightOk = !rightAlnum || rightCamel;
                    if (leftOk && rightOk && tl > bestLen) {
                        bestOff = i;
                        bestLen = tl;
                    }
                }
            }
        }
        if (bestLen > 0u && bestOff == i) {
            char safeSpan[256];
            size_t sp = 0;
            size_t scanLen = (bestLen < sizeof(safeSpan) - 1u) ? bestLen : (sizeof(safeSpan) - 1u);
            for (size_t k = 0; k < scanLen;) {
                k += sanitizeByteStep(s + i, scanLen, k, safeSpan, sizeof(safeSpan), &sp);
            }
            safeSpan[sp] = '\0';
            if (ansiColor) {
                int w = snprintf(out + *pos, outCap - *pos, "\x1b[1;36m%s\x1b[0m", safeSpan);
                if (w > 0 && *pos + (size_t)w < outCap) *pos += (size_t)w;
            } else if (plainBracket) {
                int w = snprintf(out + *pos, outCap - *pos, "[[%s]]", safeSpan);
                if (w > 0 && *pos + (size_t)w < outCap) *pos += (size_t)w;
            } else {
                size_t copy = sp;
                if (*pos + copy >= outCap) copy = outCap - *pos - 1u;
                memcpy(out + *pos, safeSpan, copy);
                *pos += copy;
            }
            i += bestLen;
        } else {
            i += sanitizeByteStep(s, n, i, out, outCap, pos);
        }
    }
    out[*pos] = '\0';
}

void velaLexHighlightLine(const char *line, size_t len, const VelaLexSearchRes *lexRes,
                          bool ansiColor, bool plainBracket, char *out, size_t outCap) {
    if (!out || outCap == 0u) return;
    out[0] = '\0';
    if (!line || len == 0u) return;
    size_t pos = 0;
    appendHighlightSpan(line, len, lexRes, ansiColor, plainBracket, out, outCap, &pos);
}

void velaLexFormatWindow(const char *body, size_t bodyLen, uint8_t kind, uint32_t startLine,
                         const VelaLexSearchRes *lexRes, bool ansiColor, bool plainBracket,
                         char *out, size_t outCap) {
    if (!out || outCap < 16u) return;
    out[0] = '\0';
    if (!body || bodyLen == 0u) return;

    if (kind == VELA_LEX_KIND_TEXT || kind == VELA_LEX_KIND_MD || kind == VELA_LEX_KIND_CSV) {
        size_t lineStarts[128], lineLens[128];
        size_t nLines = 0;
        size_t i = 0;
        while (i < bodyLen && nLines < 128u) {
            size_t ls = i;
            while (i < bodyLen && body[i] != '\n') i++;
            size_t ll = i - ls;
            while (ll > 0u && body[ls + ll - 1u] == '\r') ll--;
            lineStarts[nLines] = ls;
            lineLens[nLines]   = ll;
            nLines++;
            if (i < bodyLen && body[i] == '\n') i++;
        }
        if (nLines == 0u) return;

        float lineScore[128] = {0};
        if (lexRes) {
            for (size_t l = 0; l < nLines; l++) {
                float sc = 0.0f;
                for (uint32_t t = 0; t < lexRes->nQTerms; t++) {
                    size_t tl = strlen(lexRes->qTerms[t]);
                    if (ciContains(body + lineStarts[l], lineLens[l], lexRes->qTerms[t], tl)) {
                        sc += (lexRes->qIdf[t] > 0.1f ? lexRes->qIdf[t] : 1.0f);
                    }
                }
                lineScore[l] = sc;
            }
        }

        size_t bestStart = 0;
        size_t win = (nLines < 3u) ? nLines : 3u;
        float bestSum = -1.0f;
        for (size_t l = 0; l + win <= nLines; l++) {
            float sum = 0.0f;
            for (size_t w = 0; w < win; w++) sum += lineScore[l + w];
            if (sum > bestSum) {
                bestSum = sum;
                bestStart = l;
            }
        }

        size_t pos = 0;
        for (size_t w = 0; w < win && pos + 16u < outCap; w++) {
            size_t li = bestStart + w;
            uint32_t dispLn = startLine ? (startLine + (uint32_t)li) : (uint32_t)(li + 1u);
            if (w > 0u) out[pos++] = '\n';
            int p = snprintf(out + pos, outCap - pos, "     %4u| ", dispLn);
            if (p <= 0 || pos + (size_t)p >= outCap) break;
            pos += (size_t)p;

            size_t showLen = lineLens[li];
            if (showLen > 120u) showLen = 120u;
            if (lineStarts[li] + showLen > bodyLen) showLen = bodyLen - lineStarts[li];
            if (showLen < lineLens[li]) {
                while (showLen > 0u && ((unsigned char)body[lineStarts[li] + showLen] & 0xC0u) == 0x80u) {
                    showLen--;
                }
            }
            appendHighlightSpan(body + lineStarts[li], showLen, lexRes, ansiColor, plainBracket, out, outCap, &pos);
        }
        out[pos] = '\0';
        return;
    }

    size_t bestOff = 0;
    float bestSc = -1.0f;
    size_t winBytes = 210u;
    if (bodyLen <= winBytes) {
        bestOff = 0;
    } else if (lexRes && lexRes->nQTerms > 0u) {
        for (size_t off = 0; off < bodyLen; off += 48u) {
            size_t end = (off + winBytes < bodyLen) ? (off + winBytes) : bodyLen;
            float sc = 0.0f;
            for (uint32_t t = 0; t < lexRes->nQTerms; t++) {
                size_t tl = strlen(lexRes->qTerms[t]);
                if (ciContains(body + off, end - off, lexRes->qTerms[t], tl)) {
                    sc += (lexRes->qIdf[t] > 0.1f ? lexRes->qIdf[t] : 1.0f);
                }
            }
            if (sc > bestSc) {
                bestSc = sc;
                bestOff = off;
            }
        }
    }

    while (bestOff > 0u && bestOff < bodyLen && ((unsigned char)body[bestOff] & 0xC0u) == 0x80u) bestOff++;
    size_t sliceLen = (bodyLen - bestOff > winBytes) ? winBytes : (bodyLen - bestOff);
    while (sliceLen > 0u && bestOff + sliceLen < bodyLen &&
           ((unsigned char)body[bestOff + sliceLen] & 0xC0u) == 0x80u) {
        sliceLen--;
    }

    char clean[512];
    size_t co = 0;
    bool prevSp = true;
    for (size_t i = 0; i < sliceLen && co + 4u < sizeof(clean);) {
        unsigned char c = (unsigned char)body[bestOff + i];
        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (!prevSp) { clean[co++] = ' '; prevSp = true; }
            i++;
        } else {
            size_t before = co;
            i += sanitizeByteStep(body + bestOff, sliceLen, i, clean, sizeof(clean), &co);
            if (co > before) prevSp = false;
        }
    }
    while (co > 0u && clean[co - 1u] == ' ') co--;
    clean[co] = '\0';

    size_t pos = 0;
    int p = snprintf(out, outCap, "     %s", bestOff > 0u ? "..." : "");
    if (p > 0) pos = (size_t)p;
    appendHighlightSpan(clean, co, lexRes, ansiColor, plainBracket, out, outCap, &pos);
    if (bestOff + sliceLen < bodyLen && pos + 4u < outCap) {
        memcpy(out + pos, "...", 4u);
    }
}
