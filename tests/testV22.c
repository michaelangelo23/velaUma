#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "velaBundle.h"
#include "velaBundleOps.h"
#include "velaDocs.h"
#include "velaFormat.h"
#include "velaIndex.h"
#include "velaShaNi.h"
#include "velaVisQuery.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        return -1; \
    } \
} while (0)

static int writeRawFile(const char *path, const void *data, size_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) return -1;
    const uint8_t *p = (const uint8_t *)data;
    while (len > 0u) {
        ssize_t w = write(fd, p, len);
        if (w < 0) { if (errno == EINTR) continue; close(fd); return -1; }
        p += (size_t)w;
        len -= (size_t)w;
    }
    return close(fd) == 0 ? 0 : -1;
}

static void rmTree(const char *dirPath) {
    DIR *dp = opendir(dirPath);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char child[PATH_MAX];
        size_t dl = strlen(dirPath), nl = strlen(de->d_name);
        if (dl + 1u + nl >= sizeof(child)) continue;
        memcpy(child, dirPath, dl);
        child[dl] = '/';
        memcpy(child + dl + 1u, de->d_name, nl + 1u);
        struct stat st;
        if (lstat(child, &st) == 0 && S_ISDIR(st.st_mode)) {
            rmTree(child);
        } else {
            (void)unlink(child);
        }
    }
    closedir(dp);
    (void)rmdir(dirPath);
}

static void joinStr(char *out, size_t cap, const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    if (la + lb >= cap) {
        fprintf(stderr, "[FAIL] path too long\n");
        exit(1);
    }
    if (out != a) memmove(out, a, la);
    memcpy(out + la, b, lb + 1u);
}

static void joinStr3(char *out, size_t cap, const char *a, const char *b, const char *c) {
    size_t la = strlen(a), lb = strlen(b), lc = strlen(c);
    if (la + lb + lc >= cap) {
        fprintf(stderr, "[FAIL] path too long\n");
        exit(1);
    }
    memcpy(out, a, la);
    memcpy(out + la, b, lb);
    memcpy(out + la + lb, c, lc + 1u);
}

static int testGate1Vectors(const char *tmpDir) {
    static const char expAHex[] =
        "5c3a22ef54ddba7a996f2308da68ae7264fb2eabe200fd44cfee47c36a5e7c13";
    static const char expBHex[] =
        "8c3b579d4950c5585c8bbcc94558d990386b389761e7bb89aa5881dcad7699b5";

    VelaBundleHdr a;
    memset(&a, 0, sizeof(a));
    memcpy(a.magic, "VBDL", 4);
    a.version = VELA_BUNDLE_VERSION;
    a.flags = 0u;
    memset(a.textAnchor, 0x11, VELA_HASH_BYTES);
    memset(a.textModelId, 0x33, VELA_HASH_BYTES);

    uint8_t hashA[VELA_HASH_BYTES], expA[VELA_HASH_BYTES];
    CHECK(velaHexToHash(expAHex, expA) == 0, "hex A");
    CHECK(velaBundleComputeHash(&a, hashA) == 0, "compute A");
    CHECK(sha256Equal(hashA, expA), "Vector A hash exact match");

    VelaBundleHdr b = a;
    b.flags = (uint32_t)VELA_BUNDLE_HAS_VIS | (uint32_t)VELA_BUNDLE_CENTER_VIS;
    b.visCosTau = 0.25f;
    memset(b.visAnchor, 0x22, VELA_HASH_BYTES);
    memset(b.visModelId, 0x44, VELA_HASH_BYTES);

    uint8_t hashB[VELA_HASH_BYTES], expB[VELA_HASH_BYTES];
    CHECK(velaHexToHash(expBHex, expB) == 0, "hex B");
    CHECK(velaBundleComputeHash(&b, hashB) == 0, "compute B");
    CHECK(sha256Equal(hashB, expB), "Vector B hash exact match");

    char pA[PATH_MAX], pB[PATH_MAX];
    joinStr(pA, sizeof(pA), tmpDir, "/vecA.vbundle");
    joinStr(pB, sizeof(pB), tmpDir, "/vecB.vbundle");

    CHECK(velaBundleWrite(pA, &a) == 0, "write A");
    CHECK(sha256Equal(a.bundleHash, expA), "written A hash");
    CHECK(velaBundleWrite(pB, &b) == 0, "write B");
    CHECK(sha256Equal(b.bundleHash, expB), "written B hash");

    VelaBundleHdr loaded;
    CHECK(velaBundleLoad(pA, expA, &loaded) == 0, "load A pinned");
    CHECK(velaBundleLoad(pB, expB, &loaded) == 0, "load B pinned");
    CHECK(velaBundleLoad(pA, expB, &loaded) != 0, "reject wrong pin");

    return 0;
}

static int testCorruptBundleMatrix(const char *tmpDir) {
    VelaBundleHdr base;
    memset(&base, 0, sizeof(base));
    memcpy(base.magic, "VBDL", 4);
    base.version = VELA_BUNDLE_VERSION;
    memset(base.textAnchor, 0x11, VELA_HASH_BYTES);
    memset(base.textModelId, 0x33, VELA_HASH_BYTES);
    CHECK(velaBundleComputeHash(&base, base.bundleHash) == 0, "base hash");

    char badPath[PATH_MAX];
    joinStr(badPath, sizeof(badPath), tmpDir, "/bad.vbundle");
    VelaBundleHdr out;

    /* 1. Bad magic */
    VelaBundleHdr h = base;
    h.magic[0] = 'X';
    CHECK(velaBundleComputeHash(&h, h.bundleHash) == 0, "h1");
    CHECK(writeRawFile(badPath, &h, sizeof(h)) == 0, "w1");
    CHECK(velaBundleLoad(badPath, NULL, &out) != 0, "reject bad magic");

    /* 2. Bad version */
    h = base; h.version = 2u;
    CHECK(velaBundleComputeHash(&h, h.bundleHash) == 0, "h2");
    CHECK(writeRawFile(badPath, &h, sizeof(h)) == 0, "w2");
    CHECK(velaBundleLoad(badPath, NULL, &out) != 0, "reject bad version");

    /* 3. Unknown flags */
    h = base; h.flags = 4u;
    CHECK(velaBundleComputeHash(&h, h.bundleHash) == 0, "h3");
    CHECK(writeRawFile(badPath, &h, sizeof(h)) == 0, "w3");
    CHECK(velaBundleLoad(badPath, NULL, &out) != 0, "reject unknown flags");

    /* 4. -0.0f when !HAS_VIS */
    h = base;
    uint32_t negZero = 0x80000000u;
    memcpy(&h.visCosTau, &negZero, sizeof(negZero));
    CHECK(velaBundleComputeHash(&h, h.bundleHash) == 0, "h4");
    CHECK(writeRawFile(badPath, &h, sizeof(h)) == 0, "w4");
    CHECK(velaBundleLoad(badPath, NULL, &out) != 0, "reject -0.0f when no vis");

    /* 5. NaN / Inf / out-of-range tau with HAS_VIS */
    h = base;
    h.flags = VELA_BUNDLE_HAS_VIS;
    memset(h.visAnchor, 0x22, VELA_HASH_BYTES);
    memset(h.visModelId, 0x44, VELA_HASH_BYTES);
    h.visCosTau = NAN;
    CHECK(velaBundleComputeHash(&h, h.bundleHash) == 0, "h5a");
    CHECK(writeRawFile(badPath, &h, sizeof(h)) == 0, "w5a");
    CHECK(velaBundleLoad(badPath, NULL, &out) != 0, "reject NaN tau");

    h.visCosTau = INFINITY;
    CHECK(velaBundleComputeHash(&h, h.bundleHash) == 0, "h5b");
    CHECK(writeRawFile(badPath, &h, sizeof(h)) == 0, "w5b");
    CHECK(velaBundleLoad(badPath, NULL, &out) != 0, "reject Inf tau");

    h.visCosTau = 1.05f;
    CHECK(velaBundleComputeHash(&h, h.bundleHash) == 0, "h5c");
    CHECK(writeRawFile(badPath, &h, sizeof(h)) == 0, "w5c");
    CHECK(velaBundleLoad(badPath, NULL, &out) != 0, "reject tau > 1.0");

    /* 6. Non-zero reserved byte */
    h = base; h.reserved[15] = 1u;
    CHECK(velaBundleComputeHash(&h, h.bundleHash) == 0, "h6");
    CHECK(writeRawFile(badPath, &h, sizeof(h)) == 0, "w6");
    CHECK(velaBundleLoad(badPath, NULL, &out) != 0, "reject reserved != 0");

    /* 7. Trailing byte */
    uint8_t extra[193];
    memcpy(extra, &base, 192);
    extra[192] = 0;
    CHECK(writeRawFile(badPath, extra, 193) == 0, "w7");
    CHECK(velaBundleLoad(badPath, NULL, &out) != 0, "reject trailing byte");

    /* 8. Truncated file */
    CHECK(writeRawFile(badPath, &base, 191) == 0, "w8");
    CHECK(velaBundleLoad(badPath, NULL, &out) != 0, "reject truncated file");

    /* 9. Symlink rejected */
    CHECK(writeRawFile(badPath, &base, 192) == 0, "w9");
    char symPath[PATH_MAX];
    joinStr(symPath, sizeof(symPath), tmpDir, "/sym.vbundle");
    CHECK(symlink(badPath, symPath) == 0, "symlink");
    CHECK(velaBundleLoad(symPath, NULL, &out) != 0, "reject symlink");

    return 0;
}

static int testVisMathAndRrf(void) {
    const uint32_t dim = 768u;
    float raw[768], centered[768], doc[768];
    double dNorm = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        raw[i] = 0.25f + 0.05f * sinf((float)i * 0.17f);
        doc[i] = cosf((float)i * 0.17f + 0.4f);
    }
    /* Realistic neural embedding tail peak so docScale uses 3.5*rms/127 (~0.001). */
    doc[0] = 6.0f;
    for (uint32_t i = 0; i < dim; i++) {
        dNorm += (double)doc[i] * (double)doc[i];
    }
    dNorm = sqrt(dNorm);
    for (uint32_t i = 0; i < dim; i++) doc[i] = (float)((double)doc[i] / dNorm);

    CHECK(velaVisCenterQuery(raw, dim, centered) == 0, "center query");
    double mean = 0.0, norm2 = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        mean += (double)centered[i];
        norm2 += (double)centered[i] * (double)centered[i];
    }
    CHECK(fabs(mean / (double)dim) < 1e-5, "centered mean ~0");
    CHECK(fabs(sqrt(norm2) - 1.0) < 1e-5, "centered norm ~1");

    /* Normal (<1% clamp) uses docScale directly and estimates true cosine accurately. */
    float docScale = velaCalibrateScaleF32(doc, 1u, dim, VELA_FMT_INT8);
    int8_t qInt8[768], dInt8[768];
    velaQuantizeF32ToInt8(doc, dim, docScale, dInt8);
    float qScale = 0.0f;
    uint32_t clamped = 0u;
    CHECK(velaVisQuantizeQuery(centered, dim, docScale, qInt8, &qScale, &clamped) == 0,
          "quantize normal");
    CHECK(clamped * 100u < dim, "normal clamp < 1%");
    CHECK(fabsf(qScale - docScale) <= 1e-6f, "normal uses docScale");

    int32_t dot = 0;
    double trueCos = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        dot += (int32_t)qInt8[i] * (int32_t)dInt8[i];
        trueCos += (double)centered[i] * (double)doc[i];
    }
    float cosEst = velaVisCosEst(dot, qScale, docScale);
    CHECK(fabsf(cosEst - (float)trueCos) < 0.02f, "B1 cosEst accurate vs FP32");

    /* Spiky query (>=1% saturated at docScale) triggers dynamic rescale. */
    float spiky[768];
    memset(spiky, 0, sizeof(spiky));
    for (uint32_t i = 0; i < 16u; i++) spiky[i] = 0.25f; /* norm = 1.0, 16 dims >> docScale*127 */
    CHECK(velaVisQuantizeQuery(spiky, dim, 0.0005f, qInt8, &qScale, &clamped) == 0,
          "quantize spiky");
    CHECK(qScale > 0.0005f + 1e-6f, "spiky triggers dynamic rescale");
    CHECK(clamped == 0u, "rescaled spiky has 0 clamped dims");

    /* Weighted RRF + tau gating + keyed cross-modality additive merge + provenance strip. */
    uint64_t tIds[2] = { 10u, 20u };
    uint64_t vIds[3] = { 100u, 101u, 102u };
    float vCos[3] = { 0.30f, 0.15f, 0.26f }; /* item 1 below tau=0.25 excluded */
    VelaRrfItem fused[8];
    uint32_t nf = velaRrfFuse(tIds, 2u, vIds, vCos, 3u, 0.25f, 60u,
                              1.0f, 0.5f, fused, 8u);
    CHECK(nf == 4u, "RRF excludes visual below tau");
    CHECK(!fused[0].isVis && fused[0].origId == 10u, "RRF #1 text 10");
    CHECK(!fused[1].isVis && fused[1].origId == 20u, "RRF #2 text 20");
    CHECK(fused[2].isVis && fused[2].origId == 100u, "RRF #3 vis 100");
    CHECK(fused[3].isVis && fused[3].origId == 102u, "RRF #4 vis 102");

    /* Same (path, page) key across text #2 and vis #1 must additively boost text #2 to rank #1. */
    uint64_t tKeys[2] = { 0xAAA1u, 0xBBB2u };
    uint64_t vKeys[3] = { 0xBBB2u, 0xCCC3u, 0xDDD4u };
    uint32_t nfk = velaRrfFuseKeyed(tIds, tKeys, 2u, vIds, vKeys, vCos, 3u,
                                    0.25f, 60u, 1.0f, 0.96f, fused, 8u);
    CHECK(nfk == 3u, "keyed RRF merges matching (path,page) item");
    CHECK(!fused[0].isVis && fused[0].origId == 20u, "additive RRF boosts shared page to #1");
    CHECK(fused[0].rrfScore > fused[1].rrfScore + 1e-6f, "boosted RRF score strictly higher");

    char rawSnip[512];
    char pHex[65], iHex[65];
    memset(pHex, 'a', 64); pHex[64] = '\0';
    memset(iHex, 'b', 64); iHex[64] = '\0';
    snprintf(rawSnip, sizeof(rawSnip),
             "p.3 img1 640x480 sha:bbbbbbbbbbbbbbbb | Figure 1 | pdf256:%s img256:%s",
             pHex, iHex);
    char disp[256], outP[65], outI[65];
    velaStripProvenance(rawSnip, disp, sizeof(disp), outP, outI);
    CHECK(strcmp(disp, "p.3 img1 640x480 sha:bbbbbbbbbbbbbbbb | Figure 1") == 0,
          "stripped display snippet");
    CHECK(strcmp(outP, pHex) == 0 && strcmp(outI, iHex) == 0, "extracted full digests");

    return 0;
}

typedef struct {
    uint32_t chunks;
    uint32_t files;
    uint32_t pagesSeen[8];
    uint8_t  lastHash[VELA_HASH_BYTES];
} PdfCap;

static int onPdfChunk(void *vctx, const char *disp, uint32_t page,
                      const char *embTxt, const char *snip) {
    PdfCap *c = (PdfCap *)vctx;
    (void)disp; (void)embTxt; (void)snip;
    if (c->chunks < 8u) c->pagesSeen[c->chunks] = page;
    c->chunks++;
    return 0;
}

static int onPdfFileEnd(void *vctx, uint32_t nAdded,
                        const uint8_t hash[VELA_HASH_BYTES]) {
    PdfCap *c = (PdfCap *)vctx;
    (void)nAdded;
    memcpy(c->lastHash, hash, VELA_HASH_BYTES);
    c->files++;
    return 0;
}

static int testEndToEndBundleAndPdf(const char *tmpDir) {
    char pdfRoot[PATH_MAX], scDir[PATH_MAX], orderPath[PATH_MAX];
    joinStr(pdfRoot, sizeof(pdfRoot), tmpDir, "/pdfs");
    joinStr(scDir, sizeof(scDir), tmpDir, "/sidecars");
    joinStr(orderPath, sizeof(orderPath), tmpDir, "/order.tsv");
    CHECK(mkdir(pdfRoot, 0700) == 0 && mkdir(scDir, 0700) == 0, "mkdir pdfs/sidecars");

    char pdfFile[PATH_MAX];
    joinStr(pdfFile, sizeof(pdfFile), pdfRoot, "/doc1.pdf");
    const char *fakePdf = "%PDF-1.4\n%%EOF\n";
    CHECK(writeRawFile(pdfFile, fakePdf, strlen(fakePdf)) == 0, "write dummy pdf");
    uint8_t pdfSha[VELA_HASH_BYTES];
    char pdfHex[65];
    sha256Hash(fakePdf, strlen(fakePdf), pdfSha);
    velaHashToHex(pdfSha, pdfHex);

    /* 3 pages: page 1 non-empty, page 2 blank, page 3 non-empty. */
    const char *sidecar = "Alpha line one\nAlpha line two\f   \n\fGamma final page\n";
    uint8_t txtSha[VELA_HASH_BYTES];
    char txtHex[65];
    sha256Hash(sidecar, strlen(sidecar), txtSha);
    velaHashToHex(txtSha, txtHex);

    char scFile[PATH_MAX];
    joinStr3(scFile, sizeof(scFile), scDir, "/", pdfHex);
    joinStr(scFile, sizeof(scFile), scFile, ".vtxt");
    CHECK(writeRawFile(scFile, sidecar, strlen(sidecar)) == 0, "write sidecar");

    char orderRow[512];
    snprintf(orderRow, sizeof(orderRow), "%s\t%s\t3\tdoc1.pdf\n", pdfHex, txtHex);
    CHECK(writeRawFile(orderPath, orderRow, strlen(orderRow)) == 0, "write order.tsv");

    int rfd = open(pdfRoot, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    CHECK(rfd >= 0, "open pdfRoot");

    VelaPdfOrderCfg ocfg = {
        .rootDirFd = rfd,
        .realRoot = pdfRoot,
        .absPaths = true,
        .pdfTextDir = scDir,
        .orderTsvPath = orderPath,
        .chunkLines = 24u,
        .pdfOverlap = 1u,
        .maxPdfBytes = 256ULL << 20
    };
    PdfCap cap = {0};
    uint32_t nPdfs = 0, nChunks = 0;
    CHECK(velaPdfIngestFromOrder(&ocfg, onPdfChunk, onPdfFileEnd, &cap,
                                 &nPdfs, &nChunks) == 0, "pdf ingest ok");
    CHECK(nPdfs == 1u && nChunks == 2u && cap.files == 1u, "expected 2 chunks from 2 non-empty pages");
    CHECK(cap.pagesSeen[0] == 1u && cap.pagesSeen[1] == 3u, "exact page numbers 1 and 3");

    /* Wrong page count in ORDER.tsv must fail fast. */
    snprintf(orderRow, sizeof(orderRow), "%s\t%s\t2\tdoc1.pdf\n", pdfHex, txtHex);
    CHECK(writeRawFile(orderPath, orderRow, strlen(orderRow)) == 0, "write bad page count");
    CHECK(velaPdfIngestFromOrder(&ocfg, onPdfChunk, onPdfFileEnd, &cap,
                                 &nPdfs, &nChunks) != 0, "reject page count mismatch");

    /* Duplicate relPath in ORDER.tsv must fail fast (S-H9c). */
    char dupRows[1024];
    snprintf(dupRows, sizeof(dupRows), "%s\t%s\t3\tdoc1.pdf\n%s\t%s\t3\tdoc1.pdf\n",
             pdfHex, txtHex, pdfHex, txtHex);
    CHECK(writeRawFile(orderPath, dupRows, strlen(dupRows)) == 0, "write dup order");
    CHECK(velaPdfIngestFromOrder(&ocfg, onPdfChunk, onPdfFileEnd, &cap,
                                 &nPdfs, &nChunks) != 0, "reject duplicate relPath");

    /* Corrupted sidecar digest must fail fast. */
    char badHex[65];
    memcpy(badHex, txtHex, 65);
    badHex[0] = (badHex[0] == 'a') ? 'b' : 'a';
    snprintf(orderRow, sizeof(orderRow), "%s\t%s\t3\tdoc1.pdf\n", pdfHex, badHex);
    CHECK(writeRawFile(orderPath, orderRow, strlen(orderRow)) == 0, "write bad textSha");
    CHECK(velaPdfIngestFromOrder(&ocfg, onPdfChunk, onPdfFileEnd, &cap,
                                 &nPdfs, &nChunks) != 0, "reject sidecar sha mismatch");
    close(rfd);

    /* Pack synthetic text (INT4 768-d) + visual (INT8 768-d via pack-vecs), publish & verify bundle. */
    const uint32_t dim = 768u;
    const uint32_t nV = 8u;
    float *vecs = malloc((size_t)nV * dim * sizeof(float));
    CHECK(vecs != NULL, "alloc vecs");
    for (uint32_t v = 0; v < nV; v++) {
        double n2 = 0.0;
        for (uint32_t j = 0; j < dim; j++) {
            float x = sinf((float)(v * 31u + j) * 0.13f);
            vecs[v * dim + j] = x;
            n2 += (double)x * (double)x;
        }
        double inv = 1.0 / sqrt(n2);
        for (uint32_t j = 0; j < dim; j++) vecs[v * dim + j] = (float)((double)vecs[v * dim + j] * inv);
    }

    char fvecsPath[PATH_MAX], tsvPath[PATH_MAX], digPath[PATH_MAX];
    char textPfx[PATH_MAX], visPfx[PATH_MAX], bdlPath[PATH_MAX];
    joinStr(fvecsPath, sizeof(fvecsPath), tmpDir, "/vis.fvecs");
    joinStr(tsvPath, sizeof(tsvPath), tmpDir, "/vis.tsv");
    joinStr(digPath, sizeof(digPath), tmpDir, "/vis.sha256");
    joinStr(textPfx, sizeof(textPfx), tmpDir, "/corpus.text");
    joinStr(visPfx, sizeof(visPfx), tmpDir, "/corpus.vis");
    joinStr(bdlPath, sizeof(bdlPath), tmpDir, "/corpus.vbundle");

    /* Write .fvecs */
    size_t recBytes = sizeof(uint32_t) + dim * sizeof(float);
    uint8_t *fbuf = malloc(nV * recBytes);
    CHECK(fbuf != NULL, "alloc fbuf");
    for (uint32_t v = 0; v < nV; v++) {
        uint8_t *dst = fbuf + v * recBytes;
        memcpy(dst, &dim, sizeof(dim));
        memcpy(dst + sizeof(dim), vecs + v * dim, dim * sizeof(float));
    }
    CHECK(writeRawFile(fvecsPath, fbuf, nV * recBytes) == 0, "write fvecs");
    free(fbuf);

    /* Write .tsv + .sha256 */
    FILE *ft = fopen(tsvPath, "wb");
    FILE *fdg = fopen(digPath, "wb");
    CHECK(ft != NULL && fdg != NULL, "open tsv/dig");
    for (uint32_t v = 0; v < nV; v++) {
        if (v + 1u == nV) {
            fprintf(ft, "%s\t0\t0\timg0 100x100 sha:%.16s | loose.jpg\n",
                    pdfFile, txtHex);
            fprintf(fdg, "%s\t%s\n", txtHex, txtHex);
        } else {
            fprintf(ft, "%s\t%u\t%u\tp.%u img1 100x100 sha:%.16s | Figure %u\n",
                    pdfFile, v + 1u, v + 1u, v + 1u, txtHex, v + 1u);
            fprintf(fdg, "%s\t%s\n", pdfHex, txtHex);
        }
    }
    fclose(ft);
    fclose(fdg);

    /* Build text index (INT4) with docs */
    VelaDocsBuilder tdb;
    velaDocsBuilderInit(&tdb);
    uint32_t fIdx = 0;
    CHECK(velaDocsBuilderAddFile(&tdb, pdfFile, &fIdx) == 0, "add text file");
    for (uint32_t v = 0; v < nV; v++) {
        CHECK(velaDocsBuilderAddChunk(&tdb, fIdx, v + 1u, v + 1u, "text chunk") == 0, "add text chunk");
    }
    char tDocsPath[PATH_MAX];
    joinStr(tDocsPath, sizeof(tDocsPath), textPfx, ".vdocs");
    uint8_t tDocsHash[VELA_HASH_BYTES];
    CHECK(velaDocsBuilderWrite(&tdb, tDocsPath, tDocsHash) == 0, "write text vdocs");
    velaDocsBuilderDestroy(&tdb);

    VelaPackStats tSt = {0};
    CHECK(velaIndexPackClusteredF32(textPfx, VELA_FMT_INT4, dim, vecs, nV, 0.0f,
                                    4u, 8u, tDocsHash, NULL, &tSt) == 0, "pack text index");
    free(vecs);

    /* Build visual index (INT8) via velaPackVisualVecs */
    VelaPackVecsCfg vcfg = {
        .fvecsPath = fvecsPath,
        .docsTsvPath = tsvPath,
        .visDigestsPathOpt = digPath,
        .fmt = VELA_FMT_INT8,
        .clustersOpt = 4u,
        .outPrefix = visPfx
    };
    VelaPackStats vSt = {0};
    uint32_t vCl = 0, vFiles = 0;
    CHECK(velaPackVisualVecs(&vcfg, &vSt, &vCl, &vFiles) == 0, "pack visual vecs");
    CHECK(vCl == 4u && vFiles == 1u, "visual cluster/file counts");

    /* Publish bundle + verify immutable anchor-named generation files exist */
    uint8_t tmId[VELA_HASH_BYTES], vmId[VELA_HASH_BYTES];
    memset(tmId, 0x55, VELA_HASH_BYTES);
    memset(vmId, 0x66, VELA_HASH_BYTES);
    VelaBundlePublishCfg pcfg = {
        .textPrefix = textPfx,
        .visPrefix = visPfx,
        .textModelId = tmId,
        .visModelIdOpt = vmId,
        .visCosTau = 0.20f,
        .centerVis = true,
        .outBundlePath = bdlPath
    };
    VelaBundleHdr pubHdr;
    /* Stray vis fields without visPrefix or empty visPrefix must fail fast (S-M8c). */
    VelaBundlePublishCfg badPcfg = pcfg;
    badPcfg.visPrefix = "";
    CHECK(velaBundlePublish(&badPcfg, &pubHdr) != 0, "reject empty visPrefix");
    badPcfg.visPrefix = NULL;
    CHECK(velaBundlePublish(&badPcfg, &pubHdr) != 0, "reject stray vis args without visPrefix");
    CHECK(velaBundlePublish(&pcfg, &pubHdr) == 0, "publish bundle");

    char tAncHex[65], vAncHex[65], genTMeta[PATH_MAX], genVMeta[PATH_MAX];
    velaHashToHex(pubHdr.textAnchor, tAncHex);
    velaHashToHex(pubHdr.visAnchor, vAncHex);
    joinStr3(genTMeta, sizeof(genTMeta), tmpDir, "/corpus.text.", tAncHex);
    joinStr(genTMeta, sizeof(genTMeta), genTMeta, ".vmeta");
    joinStr3(genVMeta, sizeof(genVMeta), tmpDir, "/corpus.vis.", vAncHex);
    joinStr(genVMeta, sizeof(genVMeta), genVMeta, ".vmeta");
    struct stat gst;
    CHECK(lstat(genTMeta, &gst) == 0 && S_ISREG(gst.st_mode), "immutable text gen .vmeta exists");
    CHECK(lstat(genVMeta, &gst) == 0 && S_ISREG(gst.st_mode), "immutable vis gen .vmeta exists");

    VelaBundleVerifyReport rep = {0};
    CHECK(velaBundleVerify(bdlPath, pubHdr.bundleHash, &rep) == 0, "verify bundle pinned");
    CHECK(rep.hasVis && rep.textPages > 0u && rep.visPages > 0u, "verify report fields");

    /* Flip 1 byte in .vbundle and confirm verification rejects it */
    uint8_t rawBdl[VELA_BUNDLE_BYTES];
    memcpy(rawBdl, &pubHdr, sizeof(rawBdl));
    rawBdl[50] ^= 0x01u;
    CHECK(writeRawFile(bdlPath, rawBdl, sizeof(rawBdl)) == 0, "corrupt bundle");
    CHECK(velaBundleVerify(bdlPath, NULL, &rep) != 0, "reject corrupted bundle");

    /* Standalone loose image (page == 0) direct SHA-256 provenance verification (#109/#111). */
    char imgPath[PATH_MAX];
    joinStr(imgPath, sizeof(imgPath), tmpDir, "/standalone.jpg");
    const uint8_t fakeJpg[] = { 0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00, 0xFF, 0xD9 };
    CHECK(writeRawFile(imgPath, fakeJpg, sizeof(fakeJpg)) == 0, "write fake jpg");
    uint8_t imgSha[VELA_HASH_BYTES];
    char imgHex[65];
    sha256Hash(fakeJpg, sizeof(fakeJpg), imgSha);
    velaHashToHex(imgSha, imgHex);

    char imgSnip[512];
    snprintf(imgSnip, sizeof(imgSnip),
             "img0 64x64 sha:%.16s | standalone.jpg | pdf256:%s img256:%s",
             imgHex, imgHex, imgHex);

    int imgFd = open(imgPath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    CHECK(imgFd >= 0, "open fake jpg");
    FILE *sink = fopen("/dev/null", "wb");
    CHECK(sink != NULL, "open /dev/null");
    CHECK(velaOpenVisualVerifyFd(imgFd, 0u, imgSnip, NULL, sink) == 0,
          "verify standalone loose image page=0");

    /* Mismatched pdf256 != img256 must fail closed on page=0. */
    char badImgHex[65];
    memcpy(badImgHex, imgHex, 65u);
    badImgHex[0] = (badImgHex[0] == 'a') ? 'b' : 'a';
    char badSnip[512];
    snprintf(badSnip, sizeof(badSnip),
             "img0 64x64 sha:%.16s | standalone.jpg | pdf256:%s img256:%s",
             imgHex, badImgHex, imgHex);
    CHECK(velaOpenVisualVerifyFd(imgFd, 0u, badSnip, NULL, sink) != 0,
          "reject mismatched pdf256/img256 on page=0");

    /* Tampered image file must fail closed on page=0. */
    uint8_t badJpg[sizeof(fakeJpg)];
    memcpy(badJpg, fakeJpg, sizeof(fakeJpg));
    badJpg[6] ^= 0x01u;
    CHECK(writeRawFile(imgPath, badJpg, sizeof(badJpg)) == 0, "tamper jpg");
    close(imgFd);
    imgFd = open(imgPath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    CHECK(imgFd >= 0, "reopen tampered jpg");
    CHECK(velaOpenVisualVerifyFd(imgFd, 0u, imgSnip, NULL, sink) != 0,
          "reject tampered standalone loose image");
    close(imgFd);
    fclose(sink);

    return 0;
}

int main(void) {
    char tmpDir[] = "/tmp/vela_test_v22_XXXXXX";
    if (!mkdtemp(tmpDir)) {
        fprintf(stderr, "[FAIL] mkdtemp failed\n");
        return 1;
    }

    int rc = 0;
    if (testGate1Vectors(tmpDir) != 0) rc = 1;
    if (rc == 0 && testCorruptBundleMatrix(tmpDir) != 0) rc = 1;
    if (rc == 0 && testVisMathAndRrf() != 0) rc = 1;
    if (rc == 0 && testEndToEndBundleAndPdf(tmpDir) != 0) rc = 1;

    rmTree(tmpDir);

    if (rc == 0) {
        printf("[PASS] testV22: 4/4 v2.2 bundle, corrupt-matrix, B1-vis/RRF, and PDF/pack-vecs/gen-publish suites passed\n");
    }
    return rc;
}
