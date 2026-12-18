#include "velaTopK.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(void) {
    fprintf(stderr, "usage: velaReplay --proof FILE.vprf --anchor HEX64 [--k N] [--nprobe N] [--require-ivf]\n");
}

int main(int argc, char **argv) {
    const char *proofPath = NULL;
    const char *ancHex = NULL;
    uint32_t expectedK = 0, expectedNProbe = 0;
    bool requireIvf = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--proof") == 0 && i + 1 < argc) proofPath = argv[++i];
        else if ((strcmp(argv[i], "--anchor") == 0 || strcmp(argv[i], "--root") == 0) && i + 1 < argc) ancHex = argv[++i];
        else if (strcmp(argv[i], "--k") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (s[0] < '1' || s[0] > '9') { usage(); return 1; }
            errno = 0;
            char *end = NULL;
            unsigned long v = strtoul(s, &end, 10);
            if (errno != 0 || !end || *end != '\0' || v == 0 || v > VELA_MAX_TOPK) { usage(); return 1; }
            expectedK = (uint32_t)v;
        } else if (strcmp(argv[i], "--nprobe") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (s[0] < '1' || s[0] > '9') { usage(); return 1; }
            errno = 0; char *end = NULL;
            unsigned long v = strtoul(s, &end, 10);
            if (errno != 0 || !end || *end != '\0' || v == 0 || v > VELA_INDEX_MAX_BUCKETS) { usage(); return 1; }
            expectedNProbe = (uint32_t)v; requireIvf = true;
        } else if (strcmp(argv[i], "--require-ivf") == 0) {
            requireIvf = true;
        } else { usage(); return 1; }
    }
    if (!proofPath || !ancHex) { usage(); return 1; }

    uint8_t anchor[VELA_HASH_BYTES];
    if (velaHexToHash(ancHex, anchor) != 0) {
        fprintf(stderr, "[FAIL] Invalid --anchor hex digest\n");
        return 1;
    }

    VelaProofReport rep = {0};
    if (velaProofVerifyOffline(proofPath, anchor, NULL, 0, expectedK, &rep) != 0 ||
        (requireIvf && !rep.ivfVerified) ||
        (expectedNProbe > 0 && rep.nProbe != expectedNProbe)) {
        fprintf(stderr, "[FAIL] Offline replay verification FAILED on %s\n", proofPath);
        return 1;
    }
    printf("[PASS] velaReplay: fmt=%s dim=%u k=%u ivf=%s(nProbe=%u) candPages=%u vecs=%llu verified bit-identical in %.2f ms (no GPU)\n",
           (rep.fmt == VELA_FMT_INT4) ? "int4" : "int8", rep.dim,
           rep.k, rep.ivfVerified ? "YES" : "NO", rep.nProbe,
           rep.nCandPages, (unsigned long long)rep.nVecsScored, rep.elapsedMs);
    return 0;
}
