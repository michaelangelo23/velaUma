#ifndef GATE_STATS_H
#define GATE_STATS_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    double median;
    double mean;
    double stdDev;
    double ciLo;
    double ciHi;
    double minVal;
    double maxVal;
} StatSummary;

uint64_t nowMonoNs(void);

/* Verify CPU performance governor and amdgpu DPM high; returns 0 on PASS. */
int checkFixedClocks(char *govOut, size_t govLen, char *dpmOut, size_t dpmLen);

/* Compute median, mean, stdDev, and 95% CI across n samples. */
int calcStats(const double *vals, size_t n, StatSummary *out);

#endif
