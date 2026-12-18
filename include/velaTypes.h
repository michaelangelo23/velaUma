#ifndef VELA_TYPES_H
#define VELA_TYPES_H

#include <stdint.h>
#include <stddef.h>

/* Hardware and layout constants for zero (Zen 1 + Vega 3 gfx902 + NVMe). */
enum {
    VELA_CACHE_LINE     = 64,
    VELA_PAGE_BYTES     = 4096,
    VELA_VEC_DIM        = 128,
    VELA_MAX_DIM        = 768,
    VELA_ROWS_PAGE      = 32,
    VELA_ROWS_PAGE_INT8 = 32,
    VELA_ROWS_PAGE_INT4 = 64,
    VELA_BYTES_VEC_INT8 = 128,
    VELA_BYTES_VEC_INT4 = 64,
    VELA_SLAB_BYTES     = 64 * 1024 * 1024,
    VELA_MAX_SLABS      = 2,
    VELA_FP16_CHUNK     = 32
};

typedef enum {
    slotFree = 0,
    slotClaiming,
    slotIoInflight,
    slotVerifying,
    slotGpuReady,
    slotGpuInflight,
    slotQuarantined
} SlotState;

/* Cache-line isolated slot metadata; kept outside GPU-read arena pages. */
typedef struct __attribute__((aligned(VELA_CACHE_LINE))) {
    uint64_t gen;
    uint64_t pageIdx;
    uint64_t tlTarget;
    int32_t  ioRes;
    uint32_t state;
    uint8_t  verified;
    uint8_t  pad0[3];
    uint32_t pageCnt;
    uint32_t slabIdx;
    uint32_t slotOff;
    uint8_t  pad[16];
} SlotMeta;

_Static_assert(sizeof(SlotMeta) == VELA_CACHE_LINE, "SlotMeta must be 64B");
_Static_assert(VELA_ROWS_PAGE_INT8 * VELA_BYTES_VEC_INT8 == VELA_PAGE_BYTES, "INT8 128d page must be 4096B");
_Static_assert(VELA_ROWS_PAGE_INT4 * VELA_BYTES_VEC_INT4 == VELA_PAGE_BYTES, "INT4 128d page must be 4096B");

/* Exact ranked result pair: sort by score desc, docId asc. */
typedef struct {
    int32_t  score;
    uint32_t pad;
    uint64_t docId;
} RankItem;

#endif
