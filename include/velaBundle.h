#ifndef VELA_BUNDLE_H
#define VELA_BUNDLE_H

#include "velaShaNi.h"

#include <float.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

enum {
    VELA_BUNDLE_VERSION    = 1,
    VELA_BUNDLE_HAS_VIS    = 1u << 0,
    VELA_BUNDLE_CENTER_VIS = 1u << 1,
    VELA_BUNDLE_HASH_INPUT = 160,
    VELA_BUNDLE_BYTES      = 192
};

typedef struct {
    uint8_t  magic[4];
    uint32_t version;
    uint32_t flags;
    float    visCosTau;
    uint8_t  textAnchor[VELA_HASH_BYTES];
    uint8_t  visAnchor[VELA_HASH_BYTES];
    uint8_t  textModelId[VELA_HASH_BYTES];
    uint8_t  visModelId[VELA_HASH_BYTES];
    uint8_t  reserved[16];
    uint8_t  bundleHash[VELA_HASH_BYTES];
} VelaBundleHdr;

_Static_assert(CHAR_BIT == 8, "VBDL requires 8-bit bytes");
_Static_assert(sizeof(float) == 4, "VBDL requires binary32");
_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
               FLT_MAX_EXP == 128 && FLT_MIN_EXP == -125,
               "VBDL requires IEEE binary32");
_Static_assert(VELA_HASH_BYTES == 32, "VBDL requires SHA-256");
_Static_assert(sizeof(VelaBundleHdr) == 192,
               "VelaBundleHdr must be 192B");
_Static_assert(offsetof(VelaBundleHdr, version) == 4,
               "Invalid VBDL version offset");
_Static_assert(offsetof(VelaBundleHdr, flags) == 8,
               "Invalid VBDL flags offset");
_Static_assert(offsetof(VelaBundleHdr, visCosTau) == 12,
               "Invalid VBDL tau offset");
_Static_assert(offsetof(VelaBundleHdr, textAnchor) == 16,
               "Invalid VBDL text anchor offset");
_Static_assert(offsetof(VelaBundleHdr, visAnchor) == 48,
               "Invalid VBDL visual anchor offset");
_Static_assert(offsetof(VelaBundleHdr, textModelId) == 80,
               "Invalid VBDL text model offset");
_Static_assert(offsetof(VelaBundleHdr, visModelId) == 112,
               "Invalid VBDL visual model offset");
_Static_assert(offsetof(VelaBundleHdr, reserved) == 144,
               "Invalid VBDL reserved offset");
_Static_assert(offsetof(VelaBundleHdr, bundleHash) == 160,
               "VBDL hash must follow bytes [0..159]");

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
               "VBDL requires little-endian host");
#endif

/*
 * SHA-256(0x03 || header bytes [0..159]).
 * The existing bundleHash field is ignored.
 * Returns zero on success or -1 with errno set.
 */
int velaBundleComputeHash(const VelaBundleHdr *hdr,
                          uint8_t out[VELA_HASH_BYTES]);

/*
 * Validate the supplied header and publish it atomically.
 * The caller initializes every field except bundleHash.
 * On success, hdr->bundleHash contains the published digest.
 */
int velaBundleWrite(const char *path, VelaBundleHdr *hdr);

/*
 * Validate exactly one 192-byte regular file.
 * A non-NULL expectedHashOpt pins the complete descriptor.
 * The output is assigned only on success.
 */
int velaBundleLoad(const char *path,
                   const uint8_t *expectedHashOpt,
                   VelaBundleHdr *out);

#endif
