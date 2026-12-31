#include "velaDocs.h"
#include "velaGraph.h"
#include "velaLex.h"
#include "velaShaNi.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] testLex:%d: %s\n", __LINE__, #cond); \
        return 1; \
    } \
} while (0)

int main(void) {
    const char *docsPath = "/tmp/vela_test_lex.vdocs";
    const char *lexPath  = "/tmp/vela_test_lex.vlex";
    unlink(docsPath);
    unlink(lexPath);

    VelaDocsBuilder db;
    velaDocsBuilderInit(&db);
    VelaLexBuilder *lb = velaLexBuilderCreate();
    CHECK(lb != NULL);

    uint32_t f0 = UINT32_MAX, f1 = UINT32_MAX, f2 = UINT32_MAX, f3 = UINT32_MAX, f4 = UINT32_MAX;
    CHECK(velaDocsBuilderAddFile(&db, "/home/zero/velaUma/src/io/ring.c", &f0) == 0);
    CHECK(velaDocsBuilderAddFile(&db, "/mnt/hd1/notes/bios/allIfr.txt", &f1) == 0);
    CHECK(velaDocsBuilderAddFile(&db, "/mnt/hd1/notes/Silia/schematic.txt", &f2) == 0);
    CHECK(velaDocsBuilderAddFile(&db, "/mnt/hd1/notes/Silia/other.txt", &f3) == 0);
    CHECK(velaDocsBuilderAddFile(&db, "/mnt/hd1/notes/linux/guide.md", &f4) == 0);

    const char *t0 = "static int velaRingReapBatch(struct io_uring *ring) {\n    /* reap SQEs */\n    return 0;\n}\n";
    const char *t1 = "[VISIBLE] WWAN Device | Setup[0x0530] (1B OneOf) | Live=0x0\n";
    const char *t2 = "U8 SN74LS138N 3-to-8 decoder for Silia memory map\n";
    const char *t3 = "U7 74LS245 octal bus transceiver potato shoe torpedoes\n";
    const char *t4 = "What is Linux memory pinning? Not adjacent: alpha ... beta. Actual: alpha beta\n";
    const char *t5 = "Separated alpha word \xe2\x80\x94 and beta word with esc \x1b[31mRED\x1b[0m\x9b" "C1\n";
    const char *t6 = "#include \"ring.c\"\ndaemon on-demand duration zero-power-governor.service scx-lavd 0x9e3779b97f4a7c15ULL fan curve 1.0f 1e-3 hdr.field\n";
    char noisy[64] = "alpha word filler beta word";

    const char *paths[7] = {
        "/home/zero/velaUma/src/io/ring.c",
        "/mnt/hd1/notes/bios/allIfr.txt",
        "/mnt/hd1/notes/Silia/schematic.txt",
        "/mnt/hd1/notes/Silia/other.txt",
        "/mnt/hd1/notes/linux/guide.md",
        "/mnt/hd1/notes/linux/guide.md",
        "/mnt/hd1/notes/linux/zero.md"
    };
    const uint32_t fidxs[7] = { f0, f1, f2, f3, f4, f4, f4 };
    const char *texts[7] = { t0, t1, t2, t3, t4, t5, t6 };
    const uint8_t kinds[7] = {
        VELA_LEX_KIND_TEXT, VELA_LEX_KIND_TEXT, VELA_LEX_KIND_TEXT,
        VELA_LEX_KIND_TEXT, VELA_LEX_KIND_MD, VELA_LEX_KIND_MD, VELA_LEX_KIND_MD
    };
    for (int i = 0; i < 7; i++) {
        CHECK(velaDocsBuilderAddChunk(&db, fidxs[i], (uint32_t)(i + 1), (uint32_t)(i + 2), texts[i]) == 0);
        CHECK(velaLexBuilderAddChunk(lb, paths[i], (uint32_t)(i + 1), (uint32_t)(i + 2),
                                     kinds[i], texts[i], strlen(texts[i])) == 0);
    }
    for (uint32_t i = 0; i < 140; i++) {
        CHECK(velaDocsBuilderAddChunk(&db, f3, 20 + i, 21 + i, noisy) == 0);
        CHECK(velaLexBuilderAddChunk(lb, "/mnt/hd1/notes/Silia/other.txt", 20 + i, 21 + i,
                                     VELA_LEX_KIND_TEXT, noisy, strlen(noisy)) == 0);
    }
    uint8_t docsHash[VELA_HASH_BYTES];
    CHECK(velaDocsBuilderWrite(&db, docsPath, docsHash) == 0);
    uint32_t totalChunks = db.nChunks;
    uint32_t totalFiles = db.nFiles;
    velaDocsBuilderDestroy(&db);

    uint64_t mtimes[5] = { 1700000000ULL, 1730000000ULL, 1750000000ULL, 1760000000ULL, 1797000000ULL };
    CHECK(velaLexBuilderSetFileMtimes(lb, mtimes, totalFiles) == 0);

    uint8_t anchorHash[VELA_HASH_BYTES];
    for (size_t i = 0; i < VELA_HASH_BYTES; i++) anchorHash[i] = (uint8_t)(i + 17u);

    CHECK(velaLexBuilderWrite(lb, lexPath, anchorHash, docsHash) == 0);
    velaLexBuilderDestroy(lb);

    VelaDocs docs;
    CHECK(velaDocsLoad(docsPath, docsHash, &docs) == 0);
    VelaLex lex;
    CHECK(velaLexLoad(lexPath, anchorHash, docsHash, totalChunks, totalFiles, &lex) == 0);

    /* 1. Query classification checks */
    CHECK(velaLexClassifyQuery("What is Linux") == VELA_Q_NL);
    CHECK(velaLexClassifyQuery("how does each shader bind") == VELA_Q_NL);
    CHECK(velaLexClassifyQuery("velaRingReapBatch") == VELA_Q_IDENT);
    CHECK(velaLexClassifyQuery("0x530") == VELA_Q_HEX);
    CHECK(velaLexClassifyQuery("0530h") == VELA_Q_HEX);
    CHECK(velaLexClassifyQuery("74LS138") == VELA_Q_PART);
    CHECK(velaLexClassifyQuery("io/ring.c") == VELA_Q_PATH);
    CHECK(velaLexClassifyQuery("\"alpha beta\"") == VELA_Q_PHRASE);

    /* 2. Exact symbol pinning */
    VelaLexSearchRes r1;
    CHECK(velaLexSearch(&lex, &docs, "velaRingReapBatch", 10, &r1) == 0);
    CHECK(r1.qClass == VELA_Q_IDENT);
    CHECK(r1.nHits >= 1 && r1.nExact >= 1);
    CHECK(r1.hits[0].docId == 0 && (r1.hits[0].exactMask & VELA_EXACT_SYM));

    /* 3. Hex canonicalization: 0x530 matches 0x0530 */
    VelaLexSearchRes r2;
    CHECK(velaLexSearch(&lex, &docs, "0x530", 10, &r2) == 0);
    CHECK(r2.qClass == VELA_Q_HEX);
    CHECK(r2.nHits >= 1 && r2.hits[0].docId == 1 && (r2.hits[0].exactMask & VELA_EXACT_SYM));

    /* 4. Trigram matching without false SYM exact-pin on partial 74L */
    VelaLexSearchRes r3;
    CHECK(velaLexSearch(&lex, &docs, "74LS138", 10, &r3) == 0);
    CHECK(r3.qClass == VELA_Q_PART);
    CHECK(r3.nHits >= 1 && r3.hits[0].docId == 2);

    VelaLexSearchRes r3b;
    CHECK(velaLexSearch(&lex, &docs, "74L", 10, &r3b) == 0);
    CHECK(r3b.nExact == 0u); /* 74L only existed as trigram inside 74LS245/SN74LS138N, NOT whole symbol */

    /* 5. Exact quoted phrase beyond 128 noisy candidates */
    VelaLexSearchRes r4;
    CHECK(velaLexSearch(&lex, &docs, "\"alpha beta\"", 10, &r4) == 0);
    CHECK(r4.qClass == VELA_Q_PHRASE);
    CHECK(r4.nHits >= 1 && r4.hits[0].docId == 4 && (r4.hits[0].exactMask & VELA_EXACT_PHRASE));
    CHECK(r4.nExact == 1u); /* Only doc 4 has contiguous "alpha beta", not doc 5 or noisy docs */

    /* 6. Exact path match */
    VelaLexSearchRes r5;
    CHECK(velaLexSearch(&lex, &docs, "io/ring.c", 10, &r5) == 0);
    CHECK(r5.qClass == VELA_Q_PATH);
    CHECK(r5.nHits >= 1 && r5.hits[0].docId == 0 && (r5.hits[0].exactMask & VELA_EXACT_PATH));

    /* 7. Missed exact warning */
    VelaLexSearchRes r6;
    CHECK(velaLexSearch(&lex, &docs, "nonExistentSymbol99", 10, &r6) == 0);
    CHECK(r6.missedExact == true && r6.nExact == 0u);

    /* 8. Window highlighting & control-char sanitization */
    char *body0 = NULL, *body5 = NULL;
    size_t b0len = 0, b5len = 0;
    CHECK(velaLexGetBody(&lex, 0, &body0, &b0len) == 0 && body0 != NULL);
    char win[512];
    velaLexFormatWindow(body0, b0len, VELA_LEX_KIND_TEXT, 10, &r1, false, true, win, sizeof(win));
    CHECK(strstr(win, "[[velaRingReapBatch]]") != NULL);
    free(body0);

    CHECK(velaLexGetBody(&lex, 5, &body5, &b5len) == 0 && body5 != NULL);
    velaLexFormatWindow(body5, b5len, VELA_LEX_KIND_MD, 10, &r4, false, true, win, sizeof(win));
    CHECK(strchr(win, '\x1b') == NULL);
    CHECK(memchr(win, '\x9b', strlen(win)) == NULL);
    CHECK(strstr(win, "\xe2\x80\x94") != NULL); /* valid UTF-8 em-dash preserved */
    free(body5);

    /* 9. Hybrid fusion + file grouping + visual cosine gating */
    RankItem denseItems[2] = {
        { .docId = 5, .score = 1900 },
        { .docId = 4, .score = 1700 }
    };
    VelaTopK denseTk = { .items = denseItems, .count = 2 };
    VelaVisCand visCands[2] = {
        { .score = 100, .cosEst = 0.02f, .origId = 0, .fileIdx = f4, .startLine = 1, .endLine = 1,
          .path = "/mnt/hd1/notes/linux/guide.md", .snippet = "below tau" },
        { .score = 100, .cosEst = NAN, .origId = 1, .fileIdx = f4, .startLine = 2, .endLine = 2,
          .path = "/mnt/hd1/notes/linux/guide.md", .snippet = "nan cos" }
    };
    VelaFusedHit fused[8];
    uint32_t nf = velaHybridFuse(&lex, &docs, &denseTk, NULL, &r4, visCands, 2, 0.08f, 60, 8, true, fused);
    CHECK(nf >= 1 && fused[0].origId == 4 && fused[0].isExact && fused[0].moreInFile >= 1);
    CHECK(fused[0].visRank == 0u); /* Both below-tau and NAN visual cands were gated out */

    /* 9b. Mixed query "0x530 WWAN" requires BOTH terms for EXACT; "0x530 missingTerm" must NOT pin t1 */
    VelaLexSearchRes rMix;
    CHECK(velaLexSearch(&lex, &docs, "0x530 missingTerm", 10, &rMix) == 0);
    CHECK(rMix.nExact == 0u && rMix.missedExact == true);

    /* 9c. Body mention of PATH-like "zero-power-governor.service" gets exact match via SYM compound + body */
    VelaLexSearchRes rSvc;
    CHECK(velaLexSearch(&lex, &docs, "zero-power-governor.service", 10, &rSvc) == 0);
    CHECK(rSvc.qClass == VELA_Q_PATH && rSvc.nExact >= 1 && rSvc.hits[0].docId == 6);
    CHECK(rSvc.hits[0].fieldScore[VELA_FIELD_SYM] > 0.0f); /* Indexed directly as compound SYM */
    /* Inner suffix "governor.service" must NOT be emitted as a separate compound exact match */
    VelaLexSearchRes rSubSvc;
    CHECK(velaLexSearch(&lex, &docs, "governor.service", 10, &rSubSvc) == 0);
    CHECK(rSubSvc.nExact == 0u);
    /* Dotted multi-word query must not hijack as VELA_Q_PATH */
    VelaLexSearchRes rDotMulti;
    CHECK(velaLexSearch(&lex, &docs, "ring.c fan", 10, &rDotMulti) == 0);
    CHECK(rDotMulti.qClass != VELA_Q_PATH);
    /* Repeated identifier query must preserve exact pinning */
    VelaLexSearchRes rRep;
    CHECK(velaLexSearch(&lex, &docs, "velaRingReapBatch velaRingReapBatch", 10, &rRep) == 0);
    CHECK(rRep.nExact >= 1u);
    /* Hyphenated non-digit compound token (e.g. scx-lavd) classifies as VELA_Q_PART and exact-pins */
    CHECK(velaLexClassifyQuery("scx-lavd") == VELA_Q_PART);
    VelaLexSearchRes rScx;
    CHECK(velaLexSearch(&lex, &docs, "scx-lavd", 10, &rScx) == 0);
    CHECK(rScx.nExact >= 1u && rScx.hits[0].docId == 6u && (rScx.hits[0].exactMask & VELA_EXACT_SYM));
    /* C integer suffixes (ULL/u) on 0x literals canonicalize cleanly */
    VelaLexSearchRes rHyp;
    CHECK(velaLexSearch(&lex, &docs, "0x9e3779b97f4a7c15", 10, &rHyp) == 0);
    CHECK(rHyp.qClass == VELA_Q_HEX && rHyp.nExact >= 1u && rHyp.hits[0].docId == 6u);

    /* Compound rejections: 1.0f, 1e-3, hdr.field must NOT be indexed in SYM */
    VelaLexSearchRes rJunk;
    CHECK(velaLexSearch(&lex, &docs, "hdr.field", 10, &rJunk) == 0);
    CHECK(rJunk.nHits >= 1u && rJunk.hits[0].fieldScore[VELA_FIELD_SYM] == 0.0f);
    VelaLexSearchRes rFloat;
    CHECK(velaLexSearch(&lex, &docs, "1.0f", 10, &rFloat) == 0);
    CHECK(rFloat.nQTerms == 1u && strcmp(rFloat.qTerms[0], "0f") == 0); /* "1.0f" rejected as compound */

    CHECK(velaLexGetMtime(&lex, f4) == 1797000000ULL);
    VelaLexFilter fltNew = { .kind = -1, .hasNewer = true, .newerThan = 1790000000ULL };
    VelaLexSearchRes rNew;
    CHECK(velaLexSearchFiltered(&lex, &docs, "fan", 10, &fltNew, &rNew) == 0);
    CHECK(rNew.nHits == 1u && rNew.hits[0].docId == 6u);
    VelaLexFilter fltOldOnly = { .kind = -1, .hasNewer = true, .newerThan = 1800000000ULL };
    CHECK(velaLexSearchFiltered(&lex, &docs, "fan", 10, &fltOldOnly, &rNew) == 0);
    CHECK(rNew.nHits == 0u);

    /* 9f. .vgraph cross-file link build, load, query, edge verification, and tamper rejection */
    const char *graphPath = "/tmp/vela_test_lex.vgraph";
    unlink(graphPath);
    CHECK(velaGraphBuildAndWrite(&docs, &lex, graphPath, anchorHash, docsHash) == 0);
    VelaGraph vg;
    CHECK(velaGraphLoad(graphPath, anchorHash, docsHash, lex.hdr.payloadHash, totalFiles, &vg) == 0);
    VelaGraphEdge gEdges[8];
    uint32_t totF4 = 0;
    uint32_t nge = velaGraphGetNeighbors(&vg, f4, gEdges, 8, &totF4);
    bool foundIncRing = false;
    for (uint32_t gi = 0; gi < nge; gi++) {
        if (gEdges[gi].dstFileIdx == f0 && gEdges[gi].kind == VELA_EDGE_INCLUDE) {
            foundIncRing = true;
            CHECK(strcmp(gEdges[gi].evidence, "ring.c") == 0);
        }
    }
    CHECK(foundIncRing);
    FILE *gfp = fopen(graphPath, "r+b");
    CHECK(gfp != NULL);
    uint8_t gb = 0;
    CHECK(fseek(gfp, -1, SEEK_END) == 0);
    int glb = fgetc(gfp);
    CHECK(glb != EOF);
    gb = (uint8_t)(glb ^ 0x42);
    CHECK(fseek(gfp, -1, SEEK_END) == 0);
    CHECK(fwrite(&gb, 1, 1, gfp) == 1);
    fclose(gfp);
    VelaGraph badVg;
    CHECK(velaGraphLoad(graphPath, anchorHash, docsHash, lex.hdr.payloadHash, totalFiles, &badVg) != 0);
    velaGraphDestroy(&vg);
    unlink(graphPath);

    /* 9d. Stopwords pruned + tight boundary highlighting (no daem[[on]]) */
    VelaLexSearchRes rSw;
    CHECK(velaLexSearch(&lex, &docs, "how does the fan curve work on zero", 10, &rSw) == 0);
    char *body6 = NULL;
    size_t b6len = 0;
    CHECK(velaLexGetBody(&lex, 6, &body6, &b6len) == 0 && body6 != NULL);
    velaLexFormatWindow(body6, b6len, VELA_LEX_KIND_MD, 1, &rSw, false, true, win, sizeof(win));
    CHECK(strstr(win, "daem[[on]]") == NULL);
    CHECK(strstr(win, "[[fan]]") != NULL);
    free(body6);

    /* 9e. Pre-truncation lexical filter + negation check */
    VelaLexFilter flt = { .kind = -1 };
    snprintf(flt.ext, sizeof(flt.ext), "md");
    snprintf(flt.negTerms[0], sizeof(flt.negTerms[0]), "separated");
    flt.nNeg = 1;
    VelaLexSearchRes rPreFlt;
    CHECK(velaLexSearchFiltered(&lex, &docs, "alpha", 1, &flt, &rPreFlt) == 0);
    CHECK(rPreFlt.nHits == 1u && rPreFlt.hits[0].docId == 4u); /* Found doc 4 even at k=1 despite 140 .txt hits */
    uint32_t nff = velaHybridFuseFiltered(&lex, &docs, &denseTk, NULL, &r4, NULL, 0, -1.0f, 60, 8, false, &flt, fused);
    CHECK(nff == 1u && fused[0].origId == 4);

    /* 9e2. Path filter matches whole names only */
    const char *np = "/data/notes/academics/Networking/ospf.md";
    CHECK(velaLexPathMatches(np, "academics/Networking", false));
    CHECK(velaLexPathMatches(np, "networking/", false));
    CHECK(velaLexPathMatches(np, "/data/notes", false));
    CHECK(velaLexPathMatches(np, "ospf.md", false));
    CHECK(velaLexPathMatches(np, "ospf", false));
    CHECK(velaLexPathMatches(np, "", false));
    CHECK(velaLexPathMatches(np, "/", false));
    CHECK(velaLexPathMatches("src/io/ring.c", "./src/io", false));
    CHECK(!velaLexPathMatches(np, "academics/Net", false));
    CHECK(!velaLexPathMatches(np, "working", false));
    CHECK(!velaLexPathMatches(np, "/notes", false));
    CHECK(!velaLexPathMatches("/a/Networking2/x.md", "Networking", false));
    CHECK(!velaLexPathMatches("/a/SBA13.13/x.md", "SBA13", false));
    CHECK(!velaLexPathMatches(NULL, "a", false));
    CHECK(!velaLexPathMatches("/a", "/a/b/c/d", false));
    CHECK(velaLexPathMatches(np, "academics/Net", true));
    CHECK(!velaLexPathMatches(np, "working", true));
    VelaLexFilter pf = { .kind = -1 };
    VelaLexSearchRes rPath;
    snprintf(pf.pathSub, sizeof(pf.pathSub), "notes/linux");
    CHECK(velaLexSearchFiltered(&lex, &docs, "alpha", 1, &pf, &rPath) == 0);
    CHECK(rPath.nHits == 1u && rPath.hits[0].docId == 4u);
    snprintf(pf.pathSub, sizeof(pf.pathSub), "notes/lin");
    CHECK(velaLexSearchFiltered(&lex, &docs, "alpha", 10, &pf, &rPath) == 0);
    CHECK(rPath.nHits == 0u);
    nff = velaHybridFuseFiltered(&lex, &docs, &denseTk, NULL, &r4, NULL, 0, -1.0f, 60, 8, false, &pf, fused);
    CHECK(nff == 0u);

    /* 9e3. Singular/plural twins, typed word still ranks higher */
    VelaLexSearchRes rOne, rMany;
    CHECK(velaLexSearch(&lex, &docs, "transceivers", 10, &rMany) == 0);
    CHECK(rMany.nHits == 1u && rMany.hits[0].docId == 3u);
    CHECK(velaLexSearch(&lex, &docs, "transceiver", 10, &rOne) == 0);
    CHECK(rOne.nHits == 1u && rOne.hits[0].docId == 3u);
    CHECK(rOne.hits[0].bm25f > rMany.hits[0].bm25f);
    const char *twinWords[3] = { "potatoes", "shoes", "torpedo" };
    for (uint32_t i = 0; i < 3u; i++) {
        CHECK(velaLexSearch(&lex, &docs, twinWords[i], 10, &rMany) == 0);
        CHECK(rMany.nHits == 1u && rMany.hits[0].docId == 3u);
    }
    CHECK(velaLexSearch(&lex, &docs, "buses", 10, &rMany) == 0);
    CHECK(rMany.nHits == 0u); /* "bus" is too short for a twin */
    CHECK(velaLexSearch(&lex, &docs, "\"transceivers\"", 10, &rMany) == 0);
    CHECK(rMany.nHits == 0u);

    /* 9f. SimHash64 near-dup collapse + lowConfidence OOD check */
    VelaFuseStats fstats = {0};
    VelaLexSearchRes rEmpty = { .qClass = VELA_Q_NL, .nQTerms = 2 };
    uint32_t nOod = velaHybridFuseEx(&lex, &docs, &denseTk, NULL, &rEmpty, NULL, 0, -1.0f, 60, 8, true, NULL, &fstats, fused);
    CHECK(nOod >= 1u && fstats.lowConfidence == true);

    /* Near-duplicate collapse across two paths with identical content (different paths) */
    VelaDocsBuilder dbDup;
    velaDocsBuilderInit(&dbDup);
    VelaLexBuilder *lbDup = velaLexBuilderCreate();
    CHECK(lbDup != NULL);
    uint32_t df0 = 0, df1 = 0;
    const char *dupP0 = "/mnt/hd1/notes/projects/velaUma/docs/pocLog.md";
    const char *dupP1 = "/home/zero/velaUma/docs/pocLog.md";
    const char *dupTxt = "scxVela percpu arbiter and udmabuf pipeline verified\n";
    CHECK(velaDocsBuilderAddFile(&dbDup, dupP0, &df0) == 0);
    CHECK(velaDocsBuilderAddFile(&dbDup, dupP1, &df1) == 0);
    CHECK(velaDocsBuilderAddChunk(&dbDup, df0, 1, 2, dupTxt) == 0);
    CHECK(velaDocsBuilderAddChunk(&dbDup, df1, 1, 2, dupTxt) == 0);
    CHECK(velaLexBuilderAddChunk(lbDup, dupP0, 1, 2, VELA_LEX_KIND_MD, dupTxt, strlen(dupTxt)) == 0);
    CHECK(velaLexBuilderAddChunk(lbDup, dupP1, 1, 2, VELA_LEX_KIND_MD, dupTxt, strlen(dupTxt)) == 0);
    const char *dupDocsP = "/tmp/vela_test_dup.vdocs";
    const char *dupLexP  = "/tmp/vela_test_dup.vlex";
    unlink(dupDocsP); unlink(dupLexP);
    uint8_t dupDocsHash[VELA_HASH_BYTES];
    CHECK(velaDocsBuilderWrite(&dbDup, dupDocsP, dupDocsHash) == 0);
    velaDocsBuilderDestroy(&dbDup);
    uint64_t dm[2] = { 1750000000ULL, 1790000000ULL };
    CHECK(velaLexBuilderSetFileMtimes(lbDup, dm, 2) == 0);
    CHECK(velaLexBuilderWrite(lbDup, dupLexP, anchorHash, dupDocsHash) == 0);
    velaLexBuilderDestroy(lbDup);
    VelaDocs dDup; VelaLex lDup;
    CHECK(velaDocsLoad(dupDocsP, dupDocsHash, &dDup) == 0);
    CHECK(velaLexLoad(dupLexP, anchorHash, dupDocsHash, 2, 2, &lDup) == 0);
    VelaLexSearchRes rDup;
    CHECK(velaLexSearch(&lDup, &dDup, "scxVela", 10, &rDup) == 0);
    VelaFuseStats dupSt = {0};
    uint32_t nd = velaHybridFuseEx(&lDup, &dDup, NULL, NULL, &rDup, NULL, 0, -1.0f, 60, 8, true, NULL, &dupSt, fused);
    CHECK(nd == 1u && fused[0].nDups == 1u && dupSt.nNearDupsCollapsed == 1u);
    CHECK(strcmp(fused[0].path, dupP1) == 0); /* Live canonical /home/zero/velaUma beats /mnt/hd1 mirror */
    CHECK(dupSt.lowConfidence == false);
    velaLexDestroy(&lDup);
    velaDocsDestroy(&dDup);
    unlink(dupDocsP); unlink(dupLexP);

    /* 10. Negative tamper oracle: wrong anchorHash, valid-range header tamper, payload tamper */
    uint8_t badAnchor[VELA_HASH_BYTES];
    memcpy(badAnchor, anchorHash, VELA_HASH_BYTES);
    badAnchor[0] ^= 0x5Au;
    VelaLex badLex;
    CHECK(velaLexLoad(lexPath, badAnchor, docsHash, totalChunks, totalFiles, &badLex) != 0);

    FILE *fp = fopen(lexPath, "r+b");
    CHECK(fp != NULL);
    /* Flip avgFieldLen[0] (offset 40) to a finite positive value -> must fail header+payload SHA-256 */
    float fakeAvg = 999.0f;
    float origAvg = 0.0f;
    CHECK(fseek(fp, 40, SEEK_SET) == 0);
    CHECK(fread(&origAvg, sizeof(float), 1, fp) == 1);
    CHECK(fseek(fp, 40, SEEK_SET) == 0);
    CHECK(fwrite(&fakeAvg, sizeof(float), 1, fp) == 1);
    fclose(fp);
    CHECK(velaLexLoad(lexPath, anchorHash, docsHash, totalChunks, totalFiles, &badLex) != 0);

    /* Restore avgFieldLen[0], flip last byte of compressed bodyBlob -> must fail payload SHA-256 */
    fp = fopen(lexPath, "r+b");
    CHECK(fp != NULL);
    CHECK(fseek(fp, 40, SEEK_SET) == 0);
    CHECK(fwrite(&origAvg, sizeof(float), 1, fp) == 1);
    CHECK(fseek(fp, -1, SEEK_END) == 0);
    int lastB = fgetc(fp);
    CHECK(lastB != EOF);
    uint8_t flipped = (uint8_t)(lastB ^ 0x01);
    CHECK(fseek(fp, -1, SEEK_END) == 0);
    CHECK(fwrite(&flipped, 1, 1, fp) == 1);
    fclose(fp);
    CHECK(velaLexLoad(lexPath, anchorHash, docsHash, totalChunks, totalFiles, &badLex) != 0);

    velaLexDestroy(&lex);
    velaDocsDestroy(&docs);
    unlink(docsPath);
    unlink(lexPath);

    /* 11. Reject raw chunk > VELA_LEX_MAX_RAW_CHUNK (1 MiB) */
    VelaLexBuilder *b2 = velaLexBuilderCreate();
    CHECK(b2 != NULL);
    CHECK(velaLexBuilderAddChunk(b2, "x", 1, 1, VELA_LEX_KIND_TEXT, "x",
                                 (size_t)VELA_LEX_MAX_RAW_CHUNK + 1u) == -1);
    velaLexBuilderDestroy(b2);

    printf("[PASS] testLex (hardened security, exact-pin tiers, trigram/phrase/NL, visual gate, tamper)\n");
    return 0;
}
