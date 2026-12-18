#include "velaTopK.h"
#include <stdio.h>
#include <string.h>

static void usage(void) {
    fprintf(stderr, "usage: velaReplay --proof FILE.vprf --root HEX64\n");
}

int main(int argc, char **argv) {
    const char *proofPath = NULL;
    const char *rootHex = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--proof") == 0 && i + 1 < argc) proofPath = argv[++i];
        else if (strcmp(argv[i], "--root") == 0 && i + 1 < argc) rootHex = argv[++i];
        else { usage(); return 1; }
    }
    if (!proofPath || !rootHex) { usage(); return 1; }

    uint8_t root[VELA_HASH_BYTES];
    if (velaHexToHash(rootHex, root) != 0) {
        fprintf(stderr, "[FAIL] Invalid --root hex digest\n");
        return 1;
    }

    VelaProofReport rep = {0};
    if (velaProofVerifyOffline(proofPath, root, &rep) != 0) {
        fprintf(stderr, "[FAIL] Offline replay verification FAILED on %s\n", proofPath);
        return 1;
    }
    printf("[PASS] velaReplay: fmt=%s k=%u candPages=%u vecs=%llu verified bit-identical in %.2f ms (no GPU)\n",
           (rep.fmt == VELA_FMT_INT4) ? "int4" : "int8",
           rep.k, rep.nCandPages, (unsigned long long)rep.nVecsScored, rep.elapsedMs);
    return 0;
}
