#define _GNU_SOURCE
#include "velaFormat.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void usage(void) {
    fprintf(stderr,
        "usage:\n"
        "  velaPack build  --fmt int4|int8 [--dim 128|384|768] --vecs N --seed S --out PREFIX\n"
        "  velaPack import --fvecs FILE --fmt int4|int8 [--max-vecs N] --out PREFIX\n"
        "  velaPack verify --prefix PREFIX [--anchor HEX64]\n");
}

static int parseU64Strict(const char *s, uint64_t *out) {
    if (!s || s[0] == '\0' || s[0] < '0' || s[0] > '9') return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static int cmdBuild(int argc, char **argv) {
    uint32_t fmt = VELA_FMT_INT4, dim = VELA_VEC_DIM;
    uint64_t nVecs = 0, seed = 42, dimU = 128;
    const char *outPrefix = NULL;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--fmt") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "int4") == 0) fmt = VELA_FMT_INT4;
            else if (strcmp(argv[i], "int8") == 0) fmt = VELA_FMT_INT8;
            else { usage(); return 1; }
        } else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &dimU) != 0 || dimU > VELA_MAX_DIM) { usage(); return 1; }
            dim = (uint32_t)dimU;
        } else if (strcmp(argv[i], "--vecs") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &nVecs) != 0) { usage(); return 1; }
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &seed) != 0) { usage(); return 1; }
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            outPrefix = argv[++i];
        } else { usage(); return 1; }
    }
    if (!outPrefix || nVecs == 0 || !velaDimValid(fmt, dim)) { usage(); return 1; }

    VelaPackStats st;
    if (velaPackGenerateDim(outPrefix, fmt, dim, nVecs, seed, &st) != 0) {
        fprintf(stderr, "[FAIL] velaPackGenerateDim failed\n");
        return 1;
    }
    char ancHex[65];
    velaHashToHex(st.anchorHash, ancHex);
    printf("[PASS] velaPack build: fmt=%s dim=%u vecs=%llu pages=%llu rate=%.1f MiB/s anchor=%s\n",
           (fmt == VELA_FMT_INT4) ? "int4" : "int8", dim,
           (unsigned long long)st.nVecs, (unsigned long long)st.nPages, st.packMiBS, ancHex);
    return 0;
}

static int cmdImport(int argc, char **argv) {
    uint32_t fmt = VELA_FMT_INT4;
    uint64_t maxVecs = 0;
    const char *fvecsPath = NULL, *outPrefix = NULL;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--fvecs") == 0 && i + 1 < argc) fvecsPath = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) outPrefix = argv[++i];
        else if (strcmp(argv[i], "--max-vecs") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &maxVecs) != 0) { usage(); return 1; }
        } else if (strcmp(argv[i], "--fmt") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "int4") == 0) fmt = VELA_FMT_INT4;
            else if (strcmp(argv[i], "int8") == 0) fmt = VELA_FMT_INT8;
            else { usage(); return 1; }
        } else { usage(); return 1; }
    }
    if (!fvecsPath || !outPrefix) { usage(); return 1; }

    VelaPackStats st;
    if (velaPackFromFvecs(fvecsPath, outPrefix, fmt, maxVecs, &st) != 0) {
        fprintf(stderr, "[FAIL] velaPackFromFvecs failed on %s\n", fvecsPath);
        return 1;
    }
    char ancHex[65];
    velaHashToHex(st.anchorHash, ancHex);
    printf("[PASS] velaPack import: fmt=%s dim=%u vecs=%llu pages=%llu scale=%.6f rate=%.1f MiB/s anchor=%s\n",
           (fmt == VELA_FMT_INT4) ? "int4" : "int8", st.dim,
           (unsigned long long)st.nVecs, (unsigned long long)st.nPages, st.scale, st.packMiBS, ancHex);
    return 0;
}

static int cmdVerify(int argc, char **argv) {
    const char *prefix = NULL;
    const char *ancHex = NULL;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--prefix") == 0 && i + 1 < argc) prefix = argv[++i];
        else if ((strcmp(argv[i], "--anchor") == 0 || strcmp(argv[i], "--root") == 0) && i + 1 < argc) ancHex = argv[++i];
        else { usage(); return 1; }
    }
    if (!prefix) { usage(); return 1; }

    uint8_t pinned[VELA_HASH_BYTES];
    const uint8_t *pinPtr = NULL;
    if (ancHex) {
        if (velaHexToHash(ancHex, pinned) != 0) { fprintf(stderr, "[FAIL] Invalid --anchor hex\n"); return 1; }
        pinPtr = pinned;
    }

    char shardPath[512], metaPath[512];
    if (snprintf(shardPath, sizeof(shardPath), "%s.vshard", prefix) >= (int)sizeof(shardPath) ||
        snprintf(metaPath,  sizeof(metaPath),  "%s.vmeta",  prefix) >= (int)sizeof(metaPath)) return 1;

    VelaMeta meta;
    if (velaMetaLoad(metaPath, pinPtr, &meta) != 0) {
        fprintf(stderr, "[FAIL] velaMetaLoad failed on %s\n", metaPath);
        return 1;
    }
    int fd = open(shardPath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0 || velaShardCheckFdSize(fd, &meta) != 0) {
        fprintf(stderr, "[FAIL] shard open/size check failed on %s\n", shardPath);
        if (fd >= 0) close(fd);
        velaMetaDestroy(&meta);
        return 1;
    }

    uint8_t page[VELA_PAGE_BYTES];
    int bad = 0;
    for (uint64_t p = 0; p < meta.hdr.nPages; p++) {
        size_t got = 0;
        while (got < VELA_PAGE_BYTES) {
            ssize_t r = read(fd, page + got, VELA_PAGE_BYTES - got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { bad = 1; break; }
            got += (size_t)r;
        }
        if (bad) break;
        uint8_t leaf[VELA_HASH_BYTES];
        merkleLeafHash(p, page, leaf);
        MerkleProof proof;
        if (merkleExtractProof(&meta.tree, p, &proof) != 0 ||
            !merkleVerifyProof(leaf, p, meta.hdr.nPages, &proof, meta.hdr.rootHash)) {
            fprintf(stderr, "[FAIL] Merkle mismatch at page %llu\n", (unsigned long long)p);
            bad = 1;
            break;
        }
    }
    close(fd);

    char hex[65];
    velaHashToHex(meta.hdr.anchorHash, hex);
    if (!bad) {
        printf("[PASS] velaPack verify: dim=%u %llu/%llu pages verified (pinned=%s, anchor=%s)\n",
               meta.hdr.dim, (unsigned long long)meta.hdr.nPages, (unsigned long long)meta.hdr.nPages,
               pinPtr ? "YES" : "NO", hex);
    }
    velaMetaDestroy(&meta);
    return bad ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(); return 1; }
    if (strcmp(argv[1], "build") == 0)  return cmdBuild(argc, argv);
    if (strcmp(argv[1], "import") == 0) return cmdImport(argc, argv);
    if (strcmp(argv[1], "verify") == 0) return cmdVerify(argc, argv);
    usage();
    return 1;
}
