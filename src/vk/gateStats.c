#define _GNU_SOURCE
#include "gateStats.h"
#include <glob.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const double Z_CI95 = 1.95996398454;

uint64_t nowMonoNs(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int readTrimFile(const char *path, char *buf, size_t len) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    if (!fgets(buf, (int)len, fp)) {
        fclose(fp);
        return -1;
    }
    fclose(fp);
    size_t n = strlen(buf);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
        buf[--n] = '\0';
    }
    return 0;
}

int checkFixedClocks(char *govOut, size_t govLen, char *dpmOut, size_t dpmLen) {
    if (!govOut || !dpmOut) return -1;
    govOut[0] = '\0';
    dpmOut[0] = '\0';

    if (readTrimFile("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor",
                     govOut, govLen) != 0) {
        return -1;
    }

    glob_t g;
    int dpmOk = -1;
    if (glob("/sys/class/drm/card*/device/power_dpm_force_performance_level",
             0, NULL, &g) == 0) {
        if (g.gl_pathc > 0 && readTrimFile(g.gl_pathv[0], dpmOut, dpmLen) == 0) {
            dpmOk = 0;
        }
        globfree(&g);
    }
    if (dpmOk != 0) return -1;
    return (strcmp(govOut, "performance") == 0 && strcmp(dpmOut, "high") == 0) ? 0 : -1;
}

static int cmpDbl(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

int calcStats(const double *vals, size_t n, StatSummary *out) {
    if (!vals || !out || n == 0) return -1;

    double *s = malloc(n * sizeof(double));
    if (!s) return -1;
    memcpy(s, vals, n * sizeof(double));
    qsort(s, n, sizeof(double), cmpDbl);

    double sum = 0.0;
    for (size_t i = 0; i < n; i++) sum += s[i];
    double mean = sum / (double)n;

    double var = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = s[i] - mean;
        var += d * d;
    }
    double sd = (n > 1) ? sqrt(var / (double)(n - 1)) : 0.0;
    double halfCi = (n > 1) ? (Z_CI95 * sd / sqrt((double)n)) : 0.0;

    out->minVal = s[0];
    out->maxVal = s[n - 1];
    out->median = (n & 1u) ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
    out->mean   = mean;
    out->stdDev = sd;
    out->ciLo   = mean - halfCi;
    out->ciHi   = mean + halfCi;

    free(s);
    return 0;
}
