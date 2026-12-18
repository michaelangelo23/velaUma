#include "velaFormat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(void) {
    fprintf(stderr,
        "usage:\n"
        "  velaPack build  --fmt int4|int8 --vecs N --seed S --out PREFIX\n"
        "  velaPack verify --prefix PREFIX\n");
}

static int cmdBuild(int argc, char **argv) {
    uint32_t fmt = VELA_FMT_INT4;
    uint64_t nVecs = 0, seed = 42;
    const char *outPrefix = NULL;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--fmt") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "int4") == 0) fmt = VELA_FMT_INT4;
            else if (strcmp(argv[i], "int8") == 0) fmt = VELA_FMT_INT8;
            else { usage(); return 1; }
        } else if (strcmp(argv[i], "--vecs") == 0 && i + 1 < argc) {
            nVecs = strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            outPrefix = argv[++i];
        } else {
            usage(); return 1;
        }
    }
    if (!outPrefix || nVecs == 0) { usage(); return 1; }

    VelaPackStats st;
    if (velaPackGenerate(outPrefix, fmt, nVecs, seed, &st) != 0) {
        fprintf(stderr, "[FAIL] velaPackGenerate failed\n");
        return 1;
    }
    char hex[65];
    velaHashToHex(st.rootHash, hex);
    printf("[PASS] velaPack build: fmt=%s vecs=%llu pages=%llu bytes=%llu rate=%.1f MiB/s root=%s\n",
           (fmt == VELA_FMT_INT4) ? "int4" : "int8",
           (unsigned long long)st.nVecs, (unsigned long long)st.nPages,
           (unsigned long long)st.shardBytes, st.packMiBS, hex);
    return 0;
}

static int cmdVerify(int argc, char **argv) {
    const char *prefix = NULL;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--prefix") == 0 && i + 1 < argc) prefix = argv[++i];
        else { usage(); return 1; }
    }
    if (!prefix) { usage(); return 1; }

    char shardPath[512], metaPath[512];
    if (snprintf(shardPath, sizeof(shardPath), "%s.vshard", prefix) >= (int)sizeof(shardPath) ||
        snprintf(metaPath,  sizeof(metaPath),  "%s.vmeta",  prefix) >= (int)sizeof(metaPath)) {
        return 1;
    }

    VelaMeta meta;
    if (velaMetaLoad(metaPath, &meta) != 0) {
        fprintf(stderr, "[FAIL] velaMetaLoad failed on %s\n", metaPath);
        return 1;
    }
    if (velaShardCheckSize(shardPath, &meta) != 0) {
        fprintf(stderr, "[FAIL] shard size mismatch on %s\n", shardPath);
        velaMetaDestroy(&meta);
        return 1;
    }

    FILE *fp = fopen(shardPath, "rb");
    if (!fp) { velaMetaDestroy(&meta); return 1; }

    uint8_t page[VELA_PAGE_BYTES];
    int bad = 0;
    for (uint64_t p = 0; p < meta.hdr.nPages; p++) {
        if (fread(page, 1, VELA_PAGE_BYTES, fp) != VELA_PAGE_BYTES) { bad = 1; break; }
        uint8_t leaf[VELA_HASH_BYTES];
        merkleLeafHash(p, page, leaf);
        MerkleProof proof;
        if (merkleExtractProof(&meta.tree, p, &proof) != 0 ||
            !merkleVerifyProof(leaf, &proof, meta.hdr.rootHash)) {
            fprintf(stderr, "[FAIL] Merkle mismatch at page %llu\n", (unsigned long long)p);
            bad = 1;
            break;
        }
    }
    fclose(fp);

    char hex[65];
    velaHashToHex(meta.hdr.rootHash, hex);
    if (!bad) {
        printf("[PASS] velaPack verify: %llu/%llu pages RFC 9162 verified (root=%s)\n",
               (unsigned long long)meta.hdr.nPages, (unsigned long long)meta.hdr.nPages, hex);
    }
    velaMetaDestroy(&meta);
    return bad ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(); return 1; }
    if (strcmp(argv[1], "build") == 0)  return cmdBuild(argc, argv);
    if (strcmp(argv[1], "verify") == 0) return cmdVerify(argc, argv);
    usage();
    return 1;
}
