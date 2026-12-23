#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "velaBundleOps.h"
#include "velaDocs.h"
#include "velaIndex.h"
#include "velaShaNi.h"

#include <endian.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

enum {
    VELA_BOPS_MAX_FVECS_BYTES  = 512u * 1024u * 1024u,
    VELA_BOPS_MAX_TSV_BYTES    = 128u * 1024u * 1024u,
    VELA_BOPS_MAX_DIGEST_BYTES = 64u * 1024u * 1024u,
    VELA_BOPS_MAX_ORDER_BYTES  = 64u * 1024u * 1024u,
    VELA_BOPS_MAX_SIDECAR      = 4u * 1024u * 1024u,
    VELA_BOPS_MAX_PDF_PAGES    = 2000u,
    VELA_BOPS_MAX_SNIPPET_OUT  = 4096u,
    VELA_BOPS_CHUNK_BYTES      = 1024u,
    VELA_BOPS_BYTE_OVERLAP     = 128u
};

static int failErrno(int err) {
    errno = err;
    return -1;
}

static bool allZeroBytes(const uint8_t *p, size_t n) {
    uint8_t acc = 0;
    for (size_t i = 0; i < n; i++) acc = (uint8_t)(acc | p[i]);
    return acc == 0u;
}

static bool cleanPathStr(const char *s, size_t cap) {
    if (!s || !s[0] || strnlen(s, cap) >= cap) return false;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p < 0x20u || *p == 0x7fu) return false;
    }
    return true;
}

static int joinPath(char *out, size_t cap, const char *a, const char *b) {
    size_t la = strlen(a);
    size_t lb = strlen(b);
    if (la >= cap || lb >= cap - la) return failErrno(ENAMETOOLONG);
    if (out != a) memmove(out, a, la);
    memcpy(out + la, b, lb + 1u);
    return 0;
}

static int joinPath3(char *out, size_t cap, const char *a,
                     const char *b, const char *c) {
    size_t la = strlen(a);
    size_t lb = strlen(b);
    size_t lc = strlen(c);
    if (la >= cap || lb >= cap - la || lc >= cap - la - lb) {
        return failErrno(ENAMETOOLONG);
    }
    memcpy(out, a, la);
    memcpy(out + la, b, lb);
    memcpy(out + la + lb, c, lc + 1u);
    return 0;
}

static int writeAllFd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len != 0u) {
        ssize_t w = write(fd, p, len);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return failErrno(EIO);
        p += (size_t)w;
        len -= (size_t)w;
    }
    return 0;
}

static int readAllFd(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    while (len != 0u) {
        ssize_t r = read(fd, p, len);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return failErrno(EBADMSG);
        p += (size_t)r;
        len -= (size_t)r;
    }
    return 0;
}

static int fsyncParentDir(const char *path) {
    char dirBuf[PATH_MAX];
    const char *sl = strrchr(path, '/');
    if (!sl) {
        strcpy(dirBuf, ".");
    } else if (sl == path) {
        strcpy(dirBuf, "/");
    } else {
        size_t n = (size_t)(sl - path);
        if (n >= sizeof(dirBuf)) return failErrno(ENAMETOOLONG);
        memcpy(dirBuf, path, n);
        dirBuf[n] = '\0';
    }
    int dfd = open(dirBuf, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) return -1;
    int rc;
    do {
        rc = fsync(dfd);
    } while (rc < 0 && errno == EINTR);
    int saved = errno;
    if (close(dfd) != 0 && rc == 0) {
        rc = -1;
        saved = errno;
    }
    if (rc != 0) errno = saved;
    return rc;
}

static int hashFdFromZero(int fd, uint8_t out[VELA_HASH_BYTES]) {
    if (lseek(fd, 0, SEEK_SET) != 0) return -1;
    uint8_t buf[65536];
    Sha256Ctx ctx;
    sha256Init(&ctx, true);
    for (;;) {
        ssize_t r = read(fd, buf, sizeof(buf));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        sha256Update(&ctx, buf, (size_t)r);
    }
    return sha256Final(&ctx, out) == 0 ? 0 : failErrno(EIO);
}

static int verifyExistingSame(int srcFd, uint64_t srcSize, const char *dstPath) {
    int dstFd = open(dstPath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (dstFd < 0) return -1;
    struct stat st;
    int rc = -1;
    if (fstat(dstFd, &st) == 0 && S_ISREG(st.st_mode) &&
        st.st_size >= 0 && (uint64_t)st.st_size == srcSize) {
        uint8_t hSrc[VELA_HASH_BYTES], hDst[VELA_HASH_BYTES];
        if (hashFdFromZero(srcFd, hSrc) == 0 &&
            hashFdFromZero(dstFd, hDst) == 0 &&
            sha256Equal(hSrc, hDst)) {
            rc = 0;
        } else {
            errno = EEXIST;
        }
    } else {
        errno = EEXIST;
    }
    close(dstFd);
    return rc;
}

static int checkRegularNoFollow(const char *path) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    int ok = (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) ? 0 : -1;
    int saved = ok == 0 ? 0 : EINVAL;
    close(fd);
    if (ok != 0) errno = saved;
    return ok;
}

static int publishImmutableFile(const char *srcPath, const char *dstPath,
                                bool *outCreated) {
    if (outCreated) *outCreated = false;
    if (!srcPath || !dstPath) return failErrno(EINVAL);

    int srcFd = open(srcPath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (srcFd < 0) return -1;

    struct stat sst;
    if (fstat(srcFd, &sst) != 0 || !S_ISREG(sst.st_mode) || sst.st_size < 0) {
        close(srcFd);
        return failErrno(EINVAL);
    }

    if (strcmp(srcPath, dstPath) == 0) {
        close(srcFd);
        return 0;
    }

    if (link(srcPath, dstPath) == 0) {
        if (outCreated) *outCreated = true;
        struct stat dstSt;
        bool sameInode = (lstat(dstPath, &dstSt) == 0 &&
                          S_ISREG(dstSt.st_mode) &&
                          dstSt.st_dev == sst.st_dev &&
                          dstSt.st_ino == sst.st_ino);
        close(srcFd);
        if (!sameInode) {
            (void)unlink(dstPath);
            if (outCreated) *outCreated = false;
            return failErrno(EBADMSG);
        }
        return fsyncParentDir(dstPath);
    }

    if (errno == EEXIST) {
        int same = verifyExistingSame(srcFd, (uint64_t)sst.st_size, dstPath);
        close(srcFd);
        if (same == 0) same = fsyncParentDir(dstPath);
        return same;
    }

    if (errno != EXDEV && errno != EPERM && errno != EMLINK &&
        errno != EACCES && errno != EOPNOTSUPP && errno != ENOTSUP) {
        int saved = errno;
        close(srcFd);
        return failErrno(saved);
    }

    /* Atomic copy fallback for cross-filesystem or link-restricted destinations. */
    uint8_t rnd[8];
    size_t got = 0;
    while (got < sizeof(rnd)) {
        ssize_t n = getrandom(rnd + got, sizeof(rnd) - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(srcFd);
            return -1;
        }
        if (n == 0) {
            close(srcFd);
            return failErrno(EIO);
        }
        got += (size_t)n;
    }

    static const char hex[] = "0123456789abcdef";
    char suffix[24];
    for (size_t i = 0; i < sizeof(rnd); i++) {
        suffix[2 * i]     = hex[rnd[i] >> 4];
        suffix[2 * i + 1] = hex[rnd[i] & 0x0fu];
    }
    suffix[16] = '\0';

    char tmpPath[PATH_MAX];
    if (joinPath3(tmpPath, sizeof(tmpPath), dstPath, ".", suffix) != 0 ||
        joinPath(tmpPath, sizeof(tmpPath), tmpPath, ".tmp") != 0) {
        close(srcFd);
        return failErrno(ENAMETOOLONG);
    }

    int tmpFd = open(tmpPath, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (tmpFd < 0) {
        close(srcFd);
        return -1;
    }

    int rc = 0;
    uint64_t copied = 0;
    if (lseek(srcFd, 0, SEEK_SET) != 0) rc = -1;
    uint8_t buf[65536];
    while (rc == 0) {
        ssize_t r = read(srcFd, buf, sizeof(buf));
        if (r < 0) {
            if (errno == EINTR) continue;
            rc = -1;
            break;
        }
        if (r == 0) break;
        if (writeAllFd(tmpFd, buf, (size_t)r) != 0) { rc = -1; break; }
        copied += (uint64_t)r;
    }
    if (rc == 0 && copied != (uint64_t)sst.st_size) {
        rc = failErrno(EBADMSG);
    }
    if (rc == 0) {
        int sres;
        do {
            sres = fdatasync(tmpFd);
        } while (sres < 0 && errno == EINTR);
        if (sres != 0) rc = -1;
    }
    if (close(tmpFd) != 0) rc = -1;

    if (rc == 0) {
        if (renameat2(AT_FDCWD, tmpPath, AT_FDCWD, dstPath, RENAME_NOREPLACE) == 0) {
            if (outCreated) *outCreated = true;
            rc = fsyncParentDir(dstPath);
        } else if (errno == EEXIST) {
            (void)unlink(tmpPath);
            rc = verifyExistingSame(srcFd, (uint64_t)sst.st_size, dstPath);
            if (rc == 0) rc = fsyncParentDir(dstPath);
        } else {
            int saved = errno;
            (void)unlink(tmpPath);
            errno = saved;
            rc = -1;
        }
    } else {
        int saved = errno;
        (void)unlink(tmpPath);
        errno = saved;
    }

    close(srcFd);
    return rc;
}

int velaBundleStripSuffix(const char *bundlePath, char *outBase, size_t cap) {
    static const char sfx[] = ".vbundle";
    const size_t sfxLen = sizeof(sfx) - 1u;

    if (!bundlePath || !outBase || cap == 0u || !cleanPathStr(bundlePath, PATH_MAX)) {
        return failErrno(EINVAL);
    }

    size_t len = strlen(bundlePath);
    if (len <= sfxLen || memcmp(bundlePath + (len - sfxLen), sfx, sfxLen) != 0) {
        return failErrno(EINVAL);
    }

    size_t baseLen = len - sfxLen;
    if (baseLen >= cap) return failErrno(ENAMETOOLONG);
    memcpy(outBase, bundlePath, baseLen);
    outBase[baseLen] = '\0';
    return 0;
}

int velaBundleLockShared(const char *bundlePath) {
    char base[PATH_MAX];
    char lockPath[PATH_MAX];
    if (velaBundleStripSuffix(bundlePath, base, sizeof(base)) != 0 ||
        joinPath(lockPath, sizeof(lockPath), base, ".vbundle.gc.lock") != 0) {
        return -1;
    }

    int fd = open(lockPath, O_RDONLY | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0600);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return failErrno(EINVAL);
    }

    int rc;
    do {
        rc = flock(fd, LOCK_SH);
    } while (rc < 0 && errno == EINTR);

    if (rc != 0) {
        int saved = errno;
        close(fd);
        return failErrno(saved);
    }
    return fd;
}

int velaBundleResolveSubindex(const char *bundlePath, const char *role,
                              const uint8_t anchor[VELA_HASH_BYTES],
                              char *outPrefix, size_t cap) {
    if (!bundlePath || !role || !anchor || !outPrefix || cap == 0u) {
        return failErrno(EINVAL);
    }
    if (strcmp(role, "text") != 0 && strcmp(role, "vis") != 0) {
        return failErrno(EINVAL);
    }

    char base[PATH_MAX];
    if (velaBundleStripSuffix(bundlePath, base, sizeof(base)) != 0) return -1;

    char ancHex[65];
    velaHashToHex(anchor, ancHex);

    char roleDot[16];
    if (joinPath3(roleDot, sizeof(roleDot), ".", role, ".") != 0) return -1;

    char genPrefix[PATH_MAX];
    char genMeta[PATH_MAX];
    if (joinPath3(genPrefix, sizeof(genPrefix), base, roleDot, ancHex) != 0 ||
        joinPath(genMeta, sizeof(genMeta), genPrefix, ".vmeta") != 0) {
        return -1;
    }

    struct stat st;
    if (lstat(genMeta, &st) == 0 && S_ISREG(st.st_mode)) {
        size_t gl = strlen(genPrefix);
        if (gl >= cap) return failErrno(ENAMETOOLONG);
        memcpy(outPrefix, genPrefix, gl + 1u);
        return 0;
    }

    return joinPath3(outPrefix, cap, base, ".", role);
}

static int validateSubindex(const char *prefix, const uint8_t *pinOpt,
                            bool fullMerkle, VelaMeta *outMeta,
                            bool *outHasIdx, bool *outHasDocs) {
    char shardPath[PATH_MAX], metaPath[PATH_MAX], idxPath[PATH_MAX], docsPath[PATH_MAX];
    if (joinPath(shardPath, sizeof(shardPath), prefix, ".vshard") != 0 ||
        joinPath(metaPath,  sizeof(metaPath),  prefix, ".vmeta")  != 0 ||
        joinPath(idxPath,   sizeof(idxPath),   prefix, ".vidx")   != 0 ||
        joinPath(docsPath,  sizeof(docsPath),  prefix, ".vdocs")  != 0) {
        return -1;
    }

    VelaMeta meta = {0};
    if (checkRegularNoFollow(metaPath) != 0 ||
        velaMetaLoad(metaPath, pinOpt, &meta) != 0) {
        return failErrno(EBADMSG);
    }

    int sfd = open(shardPath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (sfd < 0) {
        velaMetaDestroy(&meta);
        return -1;
    }
    struct stat sst;
    if (fstat(sfd, &sst) != 0 || !S_ISREG(sst.st_mode) ||
        velaShardCheckFdSize(sfd, &meta) != 0) {
        close(sfd);
        velaMetaDestroy(&meta);
        return failErrno(EBADMSG);
    }

    if (fullMerkle) {
        uint8_t page[VELA_PAGE_BYTES];
        for (uint64_t p = 0; p < meta.hdr.nPages; p++) {
            if (readAllFd(sfd, page, VELA_PAGE_BYTES) != 0) {
                close(sfd);
                velaMetaDestroy(&meta);
                return failErrno(EBADMSG);
            }
            uint8_t leaf[VELA_HASH_BYTES];
            merkleLeafHash(p, page, leaf);
            MerkleProof proof;
            if (merkleExtractProof(&meta.tree, p, &proof) != 0 ||
                !merkleVerifyProof(leaf, p, meta.hdr.nPages, &proof, meta.hdr.rootHash)) {
                close(sfd);
                velaMetaDestroy(&meta);
                return failErrno(EBADMSG);
            }
        }
    }
    close(sfd);

    bool hasIdx = !allZeroBytes(meta.hdr.idxHash, VELA_HASH_BYTES);
    bool hasDocs = !allZeroBytes(meta.hdr.docsHash, VELA_HASH_BYTES);

    if (hasIdx) {
        VelaIndex idx = {0};
        int irc = (checkRegularNoFollow(idxPath) == 0)
            ? velaIndexLoad(idxPath, &meta, &idx) : -1;
        velaIndexDestroy(&idx);
        if (irc != 0) {
            velaMetaDestroy(&meta);
            return failErrno(EBADMSG);
        }
    }
    if (hasDocs) {
        VelaDocs docs = {0};
        int drc = (checkRegularNoFollow(docsPath) == 0)
            ? velaDocsLoad(docsPath, meta.hdr.docsHash, &docs) : -1;
        bool ok = (drc == 0 && (uint64_t)docs.hdr.nChunks == meta.hdr.nVecs);
        velaDocsDestroy(&docs);
        if (!ok) {
            velaMetaDestroy(&meta);
            return failErrno(EBADMSG);
        }
    }

    if (outHasIdx)  *outHasIdx = hasIdx;
    if (outHasDocs) *outHasDocs = hasDocs;
    if (outMeta) {
        *outMeta = meta;
    } else {
        velaMetaDestroy(&meta);
    }
    return 0;
}

typedef struct {
    #define VELA_MAX_GEN_FILES 12u
    char   paths[VELA_MAX_GEN_FILES][PATH_MAX];
    size_t count;
} CreatedGenList;

static void rollbackCreatedGen(const CreatedGenList *cl) {
    if (!cl) return;
    for (size_t i = cl->count; i > 0u; i--) {
        (void)unlink(cl->paths[i - 1u]);
    }
}

static int publishGenerationSet(const char *srcPrefix, const char *basePrefix,
                                const char *role, const VelaMeta *meta,
                                bool hasIdx, bool hasDocs,
                                char outGenPrefix[PATH_MAX],
                                CreatedGenList *created) {
    char ancHex[65];
    velaHashToHex(meta->hdr.anchorHash, ancHex);

    char roleDot[16];
    char genPrefix[PATH_MAX];
    if (joinPath3(roleDot, sizeof(roleDot), ".", role, ".") != 0 ||
        joinPath3(genPrefix, sizeof(genPrefix), basePrefix, roleDot, ancHex) != 0) {
        return -1;
    }

    /* Publish data files first, .vmeta last so readers only see complete generations. */
    const char *exts[6];
    size_t nExt = 0;
    exts[nExt++] = ".vshard";
    if (hasIdx)  exts[nExt++] = ".vidx";
    if (hasDocs) exts[nExt++] = ".vdocs";
    char lexSrc[PATH_MAX], graphSrc[PATH_MAX];
    if (hasDocs) {
        if (joinPath(lexSrc, sizeof(lexSrc), srcPrefix, ".vlex") != 0) return -1;
        if (checkRegularNoFollow(lexSrc) == 0) {
            exts[nExt++] = ".vlex";
        } else if (errno != ENOENT) {
            return -1;
        }
        if (joinPath(graphSrc, sizeof(graphSrc), srcPrefix, ".vgraph") != 0) return -1;
        if (checkRegularNoFollow(graphSrc) == 0) {
            exts[nExt++] = ".vgraph";
        } else if (errno != ENOENT) {
            return -1;
        }
    }
    exts[nExt++] = ".vmeta";

    for (size_t i = 0; i < nExt; i++) {
        char src[PATH_MAX], dst[PATH_MAX];
        if (joinPath(src, sizeof(src), srcPrefix, exts[i]) != 0 ||
            joinPath(dst, sizeof(dst), genPrefix, exts[i]) != 0) {
            return -1;
        }
        bool made = false;
        if (publishImmutableFile(src, dst, &made) != 0) return -1;
        if (made && created && created->count < VELA_MAX_GEN_FILES) {
            size_t dl = strlen(dst);
            memcpy(created->paths[created->count], dst, dl + 1u);
            created->count++;
        }
    }

    if (outGenPrefix) {
        size_t gl = strlen(genPrefix);
        memcpy(outGenPrefix, genPrefix, gl + 1u);
    }
    return 0;
}

int velaBundlePublish(const VelaBundlePublishCfg *cfg, VelaBundleHdr *outHdr) {
    if (!cfg || !cfg->textPrefix || !cfg->textModelId || !cfg->outBundlePath) {
        return failErrno(EINVAL);
    }
    if (!cleanPathStr(cfg->textPrefix, PATH_MAX) ||
        !cleanPathStr(cfg->outBundlePath, PATH_MAX)) {
        return failErrno(EINVAL);
    }
    if (allZeroBytes(cfg->textModelId, VELA_HASH_BYTES)) return failErrno(EINVAL);

    char basePrefix[PATH_MAX];
    if (velaBundleStripSuffix(cfg->outBundlePath, basePrefix, sizeof(basePrefix)) != 0) {
        return -1;
    }

    bool hasVis = false;
    if (cfg->visPrefix != NULL) {
        if (!cleanPathStr(cfg->visPrefix, PATH_MAX)) return failErrno(EINVAL);
        hasVis = true;
    }
    if (hasVis) {
        if (!cfg->visModelIdOpt || allZeroBytes(cfg->visModelIdOpt, VELA_HASH_BYTES) ||
            !isfinite(cfg->visCosTau) || cfg->visCosTau < -1.0f || cfg->visCosTau > 1.0f) {
            return failErrno(EINVAL);
        }
    } else if (cfg->visModelIdOpt != NULL || cfg->centerVis) {
        return failErrno(EINVAL);
    }

    /* Hold shared GC lock across generation publication + atomic .vbundle rename (S-H9a). */
    int lockFd = velaBundleLockShared(cfg->outBundlePath);
    if (lockFd < 0) return -1;

    VelaMeta textMeta = {0};
    bool textHasIdx = false, textHasDocs = false;
    if (validateSubindex(cfg->textPrefix, NULL, false, &textMeta,
                         &textHasIdx, &textHasDocs) != 0) {
        close(lockFd);
        return -1;
    }

    VelaMeta visMeta = {0};
    bool visHasIdx = false, visHasDocs = false;
    if (hasVis) {
        if (validateSubindex(cfg->visPrefix, NULL, false, &visMeta,
                             &visHasIdx, &visHasDocs) != 0) {
            velaMetaDestroy(&textMeta);
            close(lockFd);
            return -1;
        }
        if (visMeta.hdr.fmt != VELA_FMT_INT8 || visMeta.hdr.dim != 768u ||
            visMeta.hdr.dim != textMeta.hdr.dim || visMeta.hdr.nVecs == 0u) {
            velaMetaDestroy(&visMeta);
            velaMetaDestroy(&textMeta);
            close(lockFd);
            return failErrno(EINVAL);
        }
    }

    CreatedGenList created = {0};
    char textGenPfx[PATH_MAX] = {0}, visGenPfx[PATH_MAX] = {0};
    int rc = publishGenerationSet(cfg->textPrefix, basePrefix, "text",
                                  &textMeta, textHasIdx, textHasDocs,
                                  textGenPfx, &created);
    if (rc == 0) {
        /* Re-verify published generation pinned to anchor (closes validate-to-link TOCTOU). */
        rc = validateSubindex(textGenPfx, textMeta.hdr.anchorHash, false, NULL, NULL, NULL);
    }
    if (rc == 0 && hasVis) {
        rc = publishGenerationSet(cfg->visPrefix, basePrefix, "vis",
                                  &visMeta, visHasIdx, visHasDocs,
                                  visGenPfx, &created);
        if (rc == 0) {
            rc = validateSubindex(visGenPfx, visMeta.hdr.anchorHash, false, NULL, NULL, NULL);
        }
    }

    VelaBundleHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "VBDL", 4);
    hdr.version = VELA_BUNDLE_VERSION;
    if (hasVis) {
        hdr.flags = (uint32_t)VELA_BUNDLE_HAS_VIS |
                    (cfg->centerVis ? (uint32_t)VELA_BUNDLE_CENTER_VIS : 0u);
        hdr.visCosTau = cfg->visCosTau;
        memcpy(hdr.visAnchor, visMeta.hdr.anchorHash, VELA_HASH_BYTES);
        memcpy(hdr.visModelId, cfg->visModelIdOpt, VELA_HASH_BYTES);
    }
    memcpy(hdr.textAnchor, textMeta.hdr.anchorHash, VELA_HASH_BYTES);
    memcpy(hdr.textModelId, cfg->textModelId, VELA_HASH_BYTES);

    velaMetaDestroy(&visMeta);
    velaMetaDestroy(&textMeta);

    if (rc == 0) {
        rc = velaBundleWrite(cfg->outBundlePath, &hdr);
    }
    if (rc != 0) {
        int saved = errno;
        rollbackCreatedGen(&created);
        close(lockFd);
        errno = saved;
        return -1;
    }

    close(lockFd);
    if (outHdr) *outHdr = hdr;
    return 0;
}

int velaBundleVerify(const char *bundlePath,
                     const uint8_t *expectedBundleHashOpt,
                     VelaBundleVerifyReport *outReport) {
    if (!bundlePath) return failErrno(EINVAL);

    int lockFd = velaBundleLockShared(bundlePath);
    if (lockFd < 0 && errno != EROFS && errno != EACCES) {
        return -1;
    }

    VelaBundleHdr hdr;
    int rc = velaBundleLoad(bundlePath, expectedBundleHashOpt, &hdr);
    if (rc != 0) {
        if (lockFd >= 0) close(lockFd);
        return -1;
    }

    char textPrefix[PATH_MAX];
    VelaMeta textMeta = {0};
    bool textHasIdx = false, textHasDocs = false;
    if (velaBundleResolveSubindex(bundlePath, "text", hdr.textAnchor,
                                  textPrefix, sizeof(textPrefix)) != 0 ||
        validateSubindex(textPrefix, hdr.textAnchor, true, &textMeta,
                         &textHasIdx, &textHasDocs) != 0) {
        if (lockFd >= 0) close(lockFd);
        return -1;
    }

    uint64_t textPages = textMeta.hdr.nPages;
    uint32_t textDim = textMeta.hdr.dim;
    velaMetaDestroy(&textMeta);

    bool hasVis = (hdr.flags & (uint32_t)VELA_BUNDLE_HAS_VIS) != 0u;
    uint64_t visPages = 0;
    bool visHasIdx = false, visHasDocs = false;
    if (hasVis) {
        char visPrefix[PATH_MAX];
        VelaMeta visMeta = {0};
        if (velaBundleResolveSubindex(bundlePath, "vis", hdr.visAnchor,
                                      visPrefix, sizeof(visPrefix)) != 0 ||
            validateSubindex(visPrefix, hdr.visAnchor, true, &visMeta,
                             &visHasIdx, &visHasDocs) != 0) {
            if (lockFd >= 0) close(lockFd);
            return -1;
        }
        if (visMeta.hdr.fmt != VELA_FMT_INT8 ||
            visMeta.hdr.dim != 768u || visMeta.hdr.dim != textDim) {
            velaMetaDestroy(&visMeta);
            if (lockFd >= 0) close(lockFd);
            return failErrno(EBADMSG);
        }
        visPages = visMeta.hdr.nPages;
        velaMetaDestroy(&visMeta);
    }

    if (lockFd >= 0) close(lockFd);

    if (outReport) {
        *outReport = (VelaBundleVerifyReport){
            .hdr = hdr,
            .textPages = textPages,
            .visPages = visPages,
            .hasVis = hasVis,
            .textHasIdx = textHasIdx,
            .textHasDocs = textHasDocs,
            .visHasIdx = visHasIdx,
            .visHasDocs = visHasDocs
        };
    }
    return 0;
}

/* ---------- Shared text/hex parsing helpers ---------- */

static char *readWholeRegular(const char *path, size_t maxBytes, size_t *outLen) {
    if (!path || !outLen) return NULL;
    *outLen = 0;

    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return NULL;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size <= 0 || (uint64_t)st.st_size > (uint64_t)maxBytes) {
        close(fd);
        errno = EINVAL;
        return NULL;
    }

    size_t sz = (size_t)st.st_size;
    char *buf = malloc(sz + 1u);
    if (!buf) {
        close(fd);
        return NULL;
    }

    if (readAllFd(fd, buf, sz) != 0) {
        free(buf);
        close(fd);
        return NULL;
    }
    uint8_t extra;
    ssize_t tail;
    do {
        tail = read(fd, &extra, 1);
    } while (tail < 0 && errno == EINTR);
    close(fd);
    if (tail != 0) {
        free(buf);
        errno = EBADMSG;
        return NULL;
    }

    if (memchr(buf, '\0', sz) != NULL) {
        free(buf);
        errno = EBADMSG;
        return NULL;
    }

    buf[sz] = '\0';
    *outLen = sz;
    return buf;
}

static int parseU32Range(const char *s, size_t len, uint32_t *out) {
    if (!s || len == 0u || len > 10u) return -1;
    uint64_t v = 0;
    for (size_t i = 0; i < len; i++) {
        if (s[i] < '0' || s[i] > '9') return -1;
        v = v * 10u + (uint64_t)(s[i] - '0');
        if (v > (uint64_t)UINT32_MAX) return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int normalizeHex64(const char *s, size_t len,
                          uint8_t outRaw[VELA_HASH_BYTES], char outLower[65]) {
    if (!s || len != 64u) return -1;
    char tmp[65];
    for (size_t i = 0; i < 64u; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c >= '0' && c <= '9') tmp[i] = (char)c;
        else if (c >= 'a' && c <= 'f') tmp[i] = (char)c;
        else if (c >= 'A' && c <= 'F') tmp[i] = (char)(c - 'A' + 'a');
        else return -1;
    }
    tmp[64] = '\0';
    if (outRaw && velaHexToHash(tmp, outRaw) != 0) return -1;
    if (outLower) memcpy(outLower, tmp, 65u);
    return 0;
}

/* ---------- O(1) path deduplication table for VelaDocsBuilder ---------- */

typedef struct {
    char    **keys;
    uint32_t *vals;
    size_t   *buckets;
    size_t    count;
    size_t    cap;
    size_t    bucketCap;
} PathMap;

static uint64_t fnv1aStr(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)*p;
        h *= 1099511628211ULL;
    }
    return h;
}

static void pathMapDestroy(PathMap *pm) {
    if (!pm) return;
    for (size_t i = 0; i < pm->count; i++) free(pm->keys[i]);
    free(pm->keys);
    free(pm->vals);
    free(pm->buckets);
    memset(pm, 0, sizeof(*pm));
}

static int pathMapRehash(PathMap *pm, size_t newCap) {
    size_t *nb = calloc(newCap, sizeof(size_t));
    if (!nb) return -1;
    size_t mask = newCap - 1u;
    for (size_t i = 0; i < pm->count; i++) {
        size_t pos = (size_t)fnv1aStr(pm->keys[i]) & mask;
        while (nb[pos] != 0u) pos = (pos + 1u) & mask;
        nb[pos] = i + 1u;
    }
    free(pm->buckets);
    pm->buckets = nb;
    pm->bucketCap = newCap;
    return 0;
}

static int pathMapInsertUnique(PathMap *pm, const char *path) {
    if (pm->bucketCap != 0u) {
        size_t mask = pm->bucketCap - 1u;
        size_t pos = (size_t)fnv1aStr(path) & mask;
        while (pm->buckets[pos] != 0u) {
            size_t idx = pm->buckets[pos] - 1u;
            if (strcmp(pm->keys[idx], path) == 0) return failErrno(EBADMSG);
            pos = (pos + 1u) & mask;
        }
    }

    if (pm->count == pm->cap) {
        size_t nc = pm->cap ? pm->cap * 2u : 64u;
        char **nk = realloc(pm->keys, nc * sizeof(char *));
        if (!nk) return -1;
        pm->keys = nk;
        pm->cap = nc;
    }
    if (pm->bucketCap == 0u || (pm->count + 1u) * 2u >= pm->bucketCap) {
        size_t nbc = pm->bucketCap ? pm->bucketCap * 2u : 128u;
        while ((pm->count + 1u) * 2u >= nbc) nbc *= 2u;
        if (pathMapRehash(pm, nbc) != 0) return -1;
    }

    char *copy = strdup(path);
    if (!copy) return -1;
    size_t idx = pm->count++;
    pm->keys[idx] = copy;

    size_t mask = pm->bucketCap - 1u;
    size_t pos = (size_t)fnv1aStr(copy) & mask;
    while (pm->buckets[pos] != 0u) pos = (pos + 1u) & mask;
    pm->buckets[pos] = idx + 1u;
    return 0;
}

static int pathMapGetOrAdd(PathMap *pm, VelaDocsBuilder *db,
                           const char *path, uint32_t *outIdx) {
    if (pm->bucketCap != 0u) {
        size_t mask = pm->bucketCap - 1u;
        size_t pos = (size_t)fnv1aStr(path) & mask;
        while (pm->buckets[pos] != 0u) {
            size_t idx = pm->buckets[pos] - 1u;
            if (strcmp(pm->keys[idx], path) == 0) {
                *outIdx = pm->vals[idx];
                return 0;
            }
            pos = (pos + 1u) & mask;
        }
    }

    uint32_t fileIdx = 0;
    if (velaDocsBuilderAddFile(db, path, &fileIdx) != 0) return -1;

    if (pm->count == pm->cap) {
        size_t nc = pm->cap ? pm->cap * 2u : 64u;
        char **nk = realloc(pm->keys, nc * sizeof(char *));
        if (!nk) return -1;
        pm->keys = nk;
        uint32_t *nv = realloc(pm->vals, nc * sizeof(uint32_t));
        if (!nv) return -1;
        pm->vals = nv;
        pm->cap = nc;
    }
    if (pm->bucketCap == 0u || (pm->count + 1u) * 2u >= pm->bucketCap) {
        size_t nbc = pm->bucketCap ? pm->bucketCap * 2u : 128u;
        while ((pm->count + 1u) * 2u >= nbc) nbc *= 2u;
        if (pathMapRehash(pm, nbc) != 0) return -1;
    }

    char *copy = strdup(path);
    if (!copy) return -1;
    size_t idx = pm->count++;
    pm->keys[idx] = copy;
    pm->vals[idx] = fileIdx;

    size_t mask = pm->bucketCap - 1u;
    size_t pos = (size_t)fnv1aStr(copy) & mask;
    while (pm->buckets[pos] != 0u) pos = (pos + 1u) & mask;
    pm->buckets[pos] = idx + 1u;

    *outIdx = fileIdx;
    return 0;
}

/* ---------- Visual pack-vecs ---------- */

static int loadNormalizedFvecs(const char *path, uint32_t fmt,
                               uint32_t *outDim, uint64_t *outNVecs,
                               float **outVecs) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < 8 || (uint64_t)st.st_size > (uint64_t)VELA_BOPS_MAX_FVECS_BYTES) {
        close(fd);
        return failErrno(EINVAL);
    }

    uint32_t dim = 0;
    if (readAllFd(fd, &dim, sizeof(dim)) != 0 ||
        dim < 128u || !velaDimValid(fmt, dim)) {
        close(fd);
        return failErrno(EBADMSG);
    }

    size_t recBytes = sizeof(uint32_t) + (size_t)dim * sizeof(float);
    if ((uint64_t)st.st_size % (uint64_t)recBytes != 0u) {
        close(fd);
        return failErrno(EBADMSG);
    }

    uint64_t nVecs = (uint64_t)st.st_size / (uint64_t)recBytes;
    if (nVecs == 0u || nVecs > (uint64_t)UINT32_MAX ||
        nVecs > (uint64_t)SIZE_MAX / ((size_t)dim * sizeof(float))) {
        close(fd);
        return failErrno(EOVERFLOW);
    }

    float *vecs = malloc((size_t)nVecs * (size_t)dim * sizeof(float));
    if (!vecs) {
        close(fd);
        return -1;
    }

    if (lseek(fd, 0, SEEK_SET) != 0) {
        free(vecs);
        close(fd);
        return -1;
    }

    for (uint64_t i = 0; i < nVecs; i++) {
        uint32_t d = 0;
        float *row = vecs + (size_t)i * (size_t)dim;
        if (readAllFd(fd, &d, sizeof(d)) != 0 || d != dim ||
            readAllFd(fd, row, (size_t)dim * sizeof(float)) != 0) {
            free(vecs);
            close(fd);
            return failErrno(EBADMSG);
        }
        double norm2 = 0.0;
        for (uint32_t j = 0; j < dim; j++) {
            if (!isfinite(row[j])) {
                free(vecs);
                close(fd);
                return failErrno(EBADMSG);
            }
            norm2 += (double)row[j] * (double)row[j];
        }
        double norm = sqrt(norm2);
        if (!isfinite(norm) || norm < 0.95 || norm > 1.05) {
            free(vecs);
            close(fd);
            return failErrno(EBADMSG);
        }
    }

    close(fd);
    *outDim = dim;
    *outNVecs = nVecs;
    *outVecs = vecs;
    return 0;
}

int velaPackVisualVecs(const VelaPackVecsCfg *cfg, VelaPackStats *outStats,
                       uint32_t *outClusters, uint32_t *outFiles) {
    if (!cfg || !cfg->fvecsPath || !cfg->docsTsvPath || !cfg->outPrefix ||
        !cleanPathStr(cfg->outPrefix, PATH_MAX)) {
        return failErrno(EINVAL);
    }
    if (cfg->fmt != VELA_FMT_INT8 && cfg->fmt != VELA_FMT_INT4) {
        return failErrno(EINVAL);
    }
    if (cfg->clustersOpt > VELA_INDEX_MAX_BUCKETS) return failErrno(EINVAL);

    uint32_t dim = 0;
    uint64_t nVecs = 0;
    float *vecs = NULL;
    if (loadNormalizedFvecs(cfg->fvecsPath, cfg->fmt, &dim, &nVecs, &vecs) != 0) {
        return -1;
    }

    size_t tsvLen = 0;
    char *tsv = readWholeRegular(cfg->docsTsvPath, VELA_BOPS_MAX_TSV_BYTES, &tsvLen);
    if (!tsv) {
        free(vecs);
        return -1;
    }

    size_t digLen = 0;
    char *dig = NULL;
    if (cfg->visDigestsPathOpt && cfg->visDigestsPathOpt[0] != '\0') {
        dig = readWholeRegular(cfg->visDigestsPathOpt, VELA_BOPS_MAX_DIGEST_BYTES, &digLen);
        if (!dig) {
            free(tsv);
            free(vecs);
            return -1;
        }
    }

    VelaDocsBuilder db;
    velaDocsBuilderInit(&db);
    PathMap pm = {0};

    int rc = 0;
    size_t tp = 0, dp = 0;
    uint64_t rows = 0;

    while (tp < tsvLen) {
        size_t te = tp;
        while (te < tsvLen && tsv[te] != '\n') te++;
        size_t lineLen = te - tp;
        const char *line = tsv + tp;
        tp = (te < tsvLen) ? (te + 1u) : tsvLen;

        if (rows >= nVecs || lineLen == 0u || memchr(line, '\r', lineLen) != NULL) {
            rc = failErrno(EBADMSG);
            break;
        }

        const char *t1 = memchr(line, '\t', lineLen);
        if (!t1) { rc = failErrno(EBADMSG); break; }
        size_t rem1 = lineLen - (size_t)(t1 - line) - 1u;
        const char *t2 = memchr(t1 + 1, '\t', rem1);
        if (!t2) { rc = failErrno(EBADMSG); break; }
        size_t rem2 = lineLen - (size_t)(t2 - line) - 1u;
        const char *t3 = memchr(t2 + 1, '\t', rem2);
        if (!t3) { rc = failErrno(EBADMSG); break; }

        size_t pathLen = (size_t)(t1 - line);
        size_t sLen = (size_t)(t2 - (t1 + 1));
        size_t eLen = (size_t)(t3 - (t2 + 1));
        const char *snip = t3 + 1;
        size_t snipLen = lineLen - (size_t)(snip - line);

        if (pathLen == 0u || pathLen >= PATH_MAX ||
            memchr(snip, '\t', snipLen) != NULL) {
            rc = failErrno(EBADMSG);
            break;
        }

        char pathBuf[PATH_MAX];
        memcpy(pathBuf, line, pathLen);
        pathBuf[pathLen] = '\0';
        if (!cleanPathStr(pathBuf, sizeof(pathBuf))) {
            rc = failErrno(EBADMSG);
            break;
        }

        uint32_t startLine = 0, endLine = 0;
        if (parseU32Range(t1 + 1, sLen, &startLine) != 0 ||
            parseU32Range(t2 + 1, eLen, &endLine) != 0 ||
            (startLine == 0u && endLine != 0u) || endLine < startLine) {
            rc = failErrno(EBADMSG);
            break;
        }

        char snipBuf[VELA_BOPS_MAX_SNIPPET_OUT];
        if (dig) {
            if (dp >= digLen) { rc = failErrno(EBADMSG); break; }
            size_t de = dp;
            while (de < digLen && dig[de] != '\n') de++;
            size_t dLineLen = de - dp;
            const char *dLine = dig + dp;
            dp = (de < digLen) ? (de + 1u) : digLen;

            if (dLineLen != 129u || dLine[64] != '\t') {
                rc = failErrno(EBADMSG);
                break;
            }
            char pdfHex[65], imgHex[65];
            if (normalizeHex64(dLine, 64u, NULL, pdfHex) != 0 ||
                normalizeHex64(dLine + 65, 64u, NULL, imgHex) != 0) {
                rc = failErrno(EBADMSG);
                break;
            }
            if (snipLen > sizeof(snipBuf) - 160u) {
                rc = failErrno(ENAMETOOLONG);
                break;
            }
            int sn = snprintf(snipBuf, sizeof(snipBuf),
                              "%.*s | pdf256:%s img256:%s",
                              (int)snipLen, snip, pdfHex, imgHex);
            if (sn <= 0 || (size_t)sn >= sizeof(snipBuf)) {
                rc = failErrno(ENAMETOOLONG);
                break;
            }
        } else {
            if (snipLen >= sizeof(snipBuf)) {
                rc = failErrno(ENAMETOOLONG);
                break;
            }
            memcpy(snipBuf, snip, snipLen);
            snipBuf[snipLen] = '\0';
        }

        uint32_t fileIdx = 0;
        if (pathMapGetOrAdd(&pm, &db, pathBuf, &fileIdx) != 0 ||
            velaDocsBuilderAddChunk(&db, fileIdx, startLine, endLine, snipBuf) != 0) {
            rc = -1;
            break;
        }
        rows++;
    }

    if (rc == 0 && (rows != nVecs || (dig && dp != digLen))) {
        rc = failErrno(EBADMSG);
    }

    free(dig);
    free(tsv);
    pathMapDestroy(&pm);

    if (rc != 0) {
        velaDocsBuilderDestroy(&db);
        free(vecs);
        return -1;
    }

    char docsPath[PATH_MAX], tmpDocsPath[PATH_MAX];
    char pidSuffix[32];
    snprintf(pidSuffix, sizeof(pidSuffix), ".vdocs.%ld.stage", (long)getpid());
    uint8_t docsHash[VELA_HASH_BYTES];
    if (joinPath(docsPath, sizeof(docsPath), cfg->outPrefix, ".vdocs") != 0 ||
        joinPath(tmpDocsPath, sizeof(tmpDocsPath), cfg->outPrefix, pidSuffix) != 0 ||
        velaDocsBuilderWrite(&db, tmpDocsPath, docsHash) != 0) {
        velaDocsBuilderDestroy(&db);
        free(vecs);
        return -1;
    }

    uint32_t nFiles = db.nFiles;
    velaDocsBuilderDestroy(&db);

    uint32_t kClusters = cfg->clustersOpt;
    if (kClusters == 0u) {
        double sq = sqrt((double)nVecs);
        kClusters = (uint32_t)(sq + 0.5);
        if (kClusters < 4u) kClusters = 4u;
        if (kClusters > 256u) kClusters = 256u;
    }
    if ((uint64_t)kClusters > nVecs) kClusters = (uint32_t)nVecs;
    if (kClusters == 0u) kClusters = 1u;

    VelaPackStats st = {0};
    rc = velaIndexPackClusteredF32(cfg->outPrefix, cfg->fmt, dim, vecs, nVecs,
                                   0.0f, kClusters, 12u, docsHash, NULL, &st);
    free(vecs);
    if (rc != 0) {
        (void)unlink(tmpDocsPath);
        return -1;
    }
    if (rename(tmpDocsPath, docsPath) != 0 || fsyncParentDir(docsPath) != 0) {
        (void)unlink(tmpDocsPath);
        return -1;
    }

    if (outStats) *outStats = st;
    if (outClusters) *outClusters = kClusters;
    if (outFiles) *outFiles = nFiles;
    return 0;
}

/* ---------- PDF ORDER.tsv + .vtxt sidecar loader & page-bounded chunker ---------- */

static size_t trimUtf8TailSafe(const char *buf, size_t len) {
    size_t i = len;
    while (i > 0u && ((unsigned char)buf[i - 1u] & 0xC0u) == 0x80u) i--;
    if (i > 0u && (unsigned char)buf[i - 1u] >= 0xC0u) {
        unsigned char lead = (unsigned char)buf[i - 1u];
        size_t need = (lead >= 0xF0u) ? 4u : (lead >= 0xE0u) ? 3u : 2u;
        if (len - (i - 1u) < need) return i - 1u;
    }
    return len;
}

static void makeAsciiSnippet(const char *txt, size_t len, char out[144]) {
    size_t o = 0;
    bool prevSp = true;
    for (size_t i = 0; i < len && o < 138u; i++) {
        unsigned char c = (unsigned char)txt[i];
        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (!prevSp) {
                out[o++] = ' ';
                prevSp = true;
            }
        } else if (c >= 0x20u && c < 0x7fu) {
            out[o++] = (char)c;
            prevSp = false;
        }
    }
    while (o > 0u && out[o - 1u] == ' ') o--;
    out[o] = '\0';
}

static bool validRelPath(const char *rel) {
    if (!cleanPathStr(rel, PATH_MAX) || rel[0] == '/') return false;
    const char *p = rel;
    for (;;) {
        const char *sl = strchr(p, '/');
        size_t n = sl ? (size_t)(sl - p) : strlen(p);
        if (n == 0u || n > NAME_MAX ||
            (n == 1u && p[0] == '.') ||
            (n == 2u && p[0] == '.' && p[1] == '.')) {
            return false;
        }
        if (!sl) break;
        p = sl + 1;
    }
    return true;
}

static int checkRelPdfUnderRoot(int rootFd, const char *relPath, uint64_t maxPdfBytes) {
    char copy[PATH_MAX];
    size_t len = strlen(relPath);
    if (len >= sizeof(copy)) return failErrno(ENAMETOOLONG);
    memcpy(copy, relPath, len + 1u);

    int curFd = fcntl(rootFd, F_DUPFD_CLOEXEC, 3);
    if (curFd < 0) return -1;

    char *p = copy;
    for (;;) {
        char *sl = strchr(p, '/');
        if (!sl) {
            int f = openat(curFd, p, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
            close(curFd);
            if (f < 0) return -1;
            struct stat st;
            int ok = (fstat(f, &st) == 0 && S_ISREG(st.st_mode) &&
                      st.st_size > 0 && (uint64_t)st.st_size <= maxPdfBytes) ? 0 : -1;
            close(f);
            if (ok != 0) return failErrno(EFBIG);
            return 0;
        }
        *sl = '\0';
        int nextFd = openat(curFd, p, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        close(curFd);
        if (nextFd < 0) return -1;
        curFd = nextFd;
        p = sl + 1;
    }
}

static bool hasNonWs(const char *s, size_t len) {
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c > 0x20u) return true;
    }
    return false;
}

static int emitPdfChunk(const char *body, size_t bodyLen, const char *dispPath,
                        uint32_t page, Sha256Ctx *hCtx,
                        VelaPdfEmitChunkFn onChunk, void *ctx, uint32_t *added) {
    if (!hasNonWs(body, bodyLen)) return 0;

    char pageTag[32];
    int ptn = snprintf(pageTag, sizeof(pageTag), " p.%u\n", page);
    if (ptn <= 0 || (size_t)ptn >= sizeof(pageTag)) return failErrno(ENAMETOOLONG);

    /* Cap embedded displayPath prefix to 256 B (tail-preserving) for token budget hygiene (S-H7). */
    size_t dispFullLen = strlen(dispPath);
    const char *embDisp = dispPath;
    size_t dispLen = dispFullLen;
    if (dispLen > 256u) {
        embDisp = dispPath + (dispFullLen - 256u);
        dispLen = 256u;
        while (dispLen > 0u && ((unsigned char)*embDisp & 0xC0u) == 0x80u) {
            embDisp++;
            dispLen--;
        }
    }
    static const char prefix[] = "search_document: ";
    const size_t pfxLen = sizeof(prefix) - 1u;
    size_t total = pfxLen + dispLen + (size_t)ptn + bodyLen;
    if (total > (size_t)UINT32_MAX) return failErrno(EOVERFLOW);

    char *embTxt = malloc(total + 1u);
    if (!embTxt) return -1;

    memcpy(embTxt, prefix, pfxLen);
    memcpy(embTxt + pfxLen, embDisp, dispLen);
    memcpy(embTxt + pfxLen + dispLen, pageTag, (size_t)ptn);
    memcpy(embTxt + pfxLen + dispLen + (size_t)ptn, body, bodyLen);
    embTxt[total] = '\0';

    uint32_t leLen = htole32((uint32_t)total);
    sha256Update(hCtx, &leLen, sizeof(leLen));
    sha256Update(hCtx, embTxt, total);

    char snip[144];
    makeAsciiSnippet(body, bodyLen, snip);

    int rc = onChunk(ctx, dispPath, page, embTxt, snip);
    free(embTxt);
    if (rc != 0) return rc;
    (*added)++;
    return 0;
}

static int emitPdfByteWindows(const char *buf, size_t b0, size_t b1,
                              const char *dispPath, uint32_t page,
                              Sha256Ctx *hCtx, VelaPdfEmitChunkFn onChunk,
                              void *ctx, uint32_t *added) {
    for (size_t pos = b0; pos < b1; ) {
        size_t take = b1 - pos;
        if (take > VELA_BOPS_CHUNK_BYTES) {
            take = trimUtf8TailSafe(buf + pos, VELA_BOPS_CHUNK_BYTES);
            if (take == 0u) take = 1u;
        }
        int rc = emitPdfChunk(buf + pos, take, dispPath, page, hCtx, onChunk, ctx, added);
        if (rc != 0) return rc;
        if (pos + take >= b1) break;
        size_t step = (take > VELA_BOPS_BYTE_OVERLAP) ? (take - VELA_BOPS_BYTE_OVERLAP) : take;
        while (step < take && ((unsigned char)buf[pos + step] & 0xC0u) == 0x80u) step++;
        if (step == 0u) step = 1u;
        pos += step;
    }
    return 0;
}

static int chunkPdfPage(const char *pageTxt, size_t pageLen, const char *dispPath,
                        uint32_t page, uint32_t chunkLines, uint32_t pdfOverlap,
                        Sha256Ctx *hCtx, VelaPdfEmitChunkFn onChunk,
                        void *ctx, uint32_t *added) {
    if (!hasNonWs(pageTxt, pageLen)) return 0;

    size_t lineCap = 64u, nLines = 0;
    size_t *lineOff = malloc(lineCap * sizeof(size_t));
    if (!lineOff) return -1;

    lineOff[nLines++] = 0u;
    for (size_t i = 0; i < pageLen; i++) {
        if (pageTxt[i] == '\n' && i + 1u < pageLen) {
            if (nLines == lineCap) {
                lineCap *= 2u;
                size_t *nl = realloc(lineOff, lineCap * sizeof(size_t));
                if (!nl) {
                    free(lineOff);
                    return -1;
                }
                lineOff = nl;
            }
            lineOff[nLines++] = i + 1u;
        }
    }

    int rc = 0;
    for (size_t l0 = 0; l0 < nLines; ) {
        size_t l1 = l0 + chunkLines;
        if (l1 > nLines) l1 = nLines;
        size_t b0 = lineOff[l0];
        size_t b1 = (l1 < nLines) ? lineOff[l1] : pageLen;
        while (l1 > l0 + 1u && (b1 - b0) > VELA_BOPS_CHUNK_BYTES) {
            l1--;
            b1 = lineOff[l1];
        }

        if ((b1 - b0) > VELA_BOPS_CHUNK_BYTES) {
            rc = emitPdfByteWindows(pageTxt, b0, b1, dispPath, page, hCtx, onChunk, ctx, added);
        } else {
            rc = emitPdfChunk(pageTxt + b0, b1 - b0, dispPath, page, hCtx, onChunk, ctx, added);
        }
        if (rc != 0) break;

        if (l1 >= nLines) break;
        size_t span = l1 - l0;
        size_t effOv = ((size_t)pdfOverlap * span) / (size_t)chunkLines;
        if (effOv >= span) effOv = (span > 1u) ? (span - 1u) : 0u;
        size_t nextL0 = l1 - effOv;
        if (nextL0 <= l0) nextL0 = l0 + 1u;
        l0 = nextL0;
    }

    free(lineOff);
    return rc;
}

static char *readSidecarChecked(int textDirFd, const char pdfHex[65],
                                const uint8_t expectedTextSha[VELA_HASH_BYTES],
                                size_t *outLen) {
    char name[80];
    int n = snprintf(name, sizeof(name), "%s.vtxt", pdfHex);
    if (n <= 0 || (size_t)n >= sizeof(name)) {
        errno = ENAMETOOLONG;
        return NULL;
    }

    int fd = openat(textDirFd, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return NULL;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size <= 0 || (uint64_t)st.st_size > (uint64_t)VELA_BOPS_MAX_SIDECAR) {
        close(fd);
        errno = EBADMSG;
        return NULL;
    }

    size_t sz = (size_t)st.st_size;
    char *buf = malloc(sz + 1u);
    if (!buf) {
        close(fd);
        return NULL;
    }

    if (readAllFd(fd, buf, sz) != 0) {
        free(buf);
        close(fd);
        return NULL;
    }
    uint8_t extra;
    ssize_t tail;
    do {
        tail = read(fd, &extra, 1);
    } while (tail < 0 && errno == EINTR);
    close(fd);
    if (tail != 0 || memchr(buf, '\0', sz) != NULL) {
        free(buf);
        errno = EBADMSG;
        return NULL;
    }

    uint8_t actualSha[VELA_HASH_BYTES];
    sha256Hash(buf, sz, actualSha);
    if (!sha256Equal(actualSha, expectedTextSha)) {
        free(buf);
        errno = EBADMSG;
        return NULL;
    }

    buf[sz] = '\0';
    *outLen = sz;
    return buf;
}

int velaPdfIngestFromOrder(const VelaPdfOrderCfg *cfg,
                           VelaPdfEmitChunkFn onChunk,
                           VelaPdfEndFileFn onFileEnd, void *ctx,
                           uint32_t *outPdfs, uint32_t *outChunks) {
    if (!cfg || !cfg->pdfTextDir || !cfg->orderTsvPath || !onChunk || !onFileEnd) {
        return failErrno(EINVAL);
    }

    uint32_t chunkLines = cfg->chunkLines ? cfg->chunkLines : 24u;
    if (chunkLines < 4u || chunkLines > 200u || cfg->pdfOverlap >= chunkLines) {
        return failErrno(EINVAL);
    }
    uint64_t maxPdfBytes = cfg->maxPdfBytes ? cfg->maxPdfBytes : (256ULL << 20);

    int textDirFd = open(cfg->pdfTextDir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (textDirFd < 0) return -1;

    size_t orderLen = 0;
    char *order = readWholeRegular(cfg->orderTsvPath, VELA_BOPS_MAX_ORDER_BYTES, &orderLen);
    if (!order) {
        close(textDirFd);
        return -1;
    }

    PathMap seenRel = {0};
    uint32_t pdfCount = 0, totalChunks = 0;
    int rc = 0;
    size_t pos = 0;

    while (pos < orderLen) {
        if (cfg->cancelFlag && *cfg->cancelFlag != 0) {
            rc = -2;
            break;
        }
        if (pdfCount >= (uint32_t)VELA_DOCS_MAX_FILES) {
            rc = failErrno(EOVERFLOW);
            break;
        }

        size_t eol = pos;
        while (eol < orderLen && order[eol] != '\n') eol++;
        size_t lineLen = eol - pos;
        const char *line = order + pos;
        pos = (eol < orderLen) ? (eol + 1u) : orderLen;

        if (lineLen == 0u || memchr(line, '\r', lineLen) != NULL) {
            rc = failErrno(EBADMSG);
            break;
        }

        const char *t1 = memchr(line, '\t', lineLen);
        if (!t1) { rc = failErrno(EBADMSG); break; }
        size_t rem1 = lineLen - (size_t)(t1 - line) - 1u;
        const char *t2 = memchr(t1 + 1, '\t', rem1);
        if (!t2) { rc = failErrno(EBADMSG); break; }
        size_t rem2 = lineLen - (size_t)(t2 - line) - 1u;
        const char *t3 = memchr(t2 + 1, '\t', rem2);
        if (!t3) { rc = failErrno(EBADMSG); break; }

        uint8_t pdfSha[VELA_HASH_BYTES], textSha[VELA_HASH_BYTES];
        char pdfHex[65];
        uint32_t pages = 0;
        if (normalizeHex64(line, (size_t)(t1 - line), pdfSha, pdfHex) != 0 ||
            normalizeHex64(t1 + 1, (size_t)(t2 - (t1 + 1)), textSha, NULL) != 0 ||
            parseU32Range(t2 + 1, (size_t)(t3 - (t2 + 1)), &pages) != 0 ||
            pages == 0u || pages > VELA_BOPS_MAX_PDF_PAGES) {
            rc = failErrno(EBADMSG);
            break;
        }

        const char *relStart = t3 + 1;
        size_t relLen = lineLen - (size_t)(relStart - line);
        if (relLen == 0u || relLen >= PATH_MAX || memchr(relStart, '\t', relLen) != NULL) {
            rc = failErrno(EBADMSG);
            break;
        }
        char relPath[PATH_MAX];
        memcpy(relPath, relStart, relLen);
        relPath[relLen] = '\0';
        if (!validRelPath(relPath) || pathMapInsertUnique(&seenRel, relPath) != 0) {
            rc = failErrno(EBADMSG);
            break;
        }

        if (cfg->rootDirFd >= 0 &&
            checkRelPdfUnderRoot(cfg->rootDirFd, relPath, maxPdfBytes) != 0) {
            rc = -1;
            break;
        }

        char dispBuf[PATH_MAX];
        const char *dispPath = relPath;
        if (cfg->absPaths && cfg->realRoot && cfg->realRoot[0] != '\0') {
            if (joinPath3(dispBuf, sizeof(dispBuf), cfg->realRoot, "/", relPath) != 0) {
                rc = -1;
                break;
            }
            dispPath = dispBuf;
        }

        size_t scLen = 0;
        char *sc = readSidecarChecked(textDirFd, pdfHex, textSha, &scLen);
        if (!sc) {
            rc = -1;
            break;
        }

        uint32_t ffCount = 0;
        for (size_t i = 0; i < scLen; i++) {
            if (sc[i] == '\f') ffCount++;
        }
        if (ffCount + 1u != pages) {
            free(sc);
            rc = failErrno(EBADMSG);
            break;
        }

        static const char domain[] = "VPDF_CHUNK_V2";
        uint32_t leOv = htole32(cfg->pdfOverlap);
        uint32_t leCl = htole32(chunkLines);
        Sha256Ctx hCtx;
        sha256Init(&hCtx, true);
        sha256Update(&hCtx, domain, sizeof(domain));
        sha256Update(&hCtx, pdfSha, VELA_HASH_BYTES);
        sha256Update(&hCtx, textSha, VELA_HASH_BYTES);
        sha256Update(&hCtx, &leOv, sizeof(leOv));
        sha256Update(&hCtx, &leCl, sizeof(leCl));
        sha256Update(&hCtx, dispPath, strlen(dispPath) + 1u);

        uint32_t added = 0;
        size_t pStart = 0;
        for (uint32_t p = 1u; p <= pages; p++) {
            if (cfg->cancelFlag && *cfg->cancelFlag != 0) {
                rc = -2;
                break;
            }
            size_t pEnd = pStart;
            while (pEnd < scLen && sc[pEnd] != '\f') pEnd++;

            rc = chunkPdfPage(sc + pStart, pEnd - pStart, dispPath, p,
                              chunkLines, cfg->pdfOverlap, &hCtx,
                              onChunk, ctx, &added);
            if (rc != 0) break;
            pStart = (pEnd < scLen) ? (pEnd + 1u) : scLen;
        }
        free(sc);
        if (rc != 0) break;

        if (added > 0u) {
            if (added > (uint32_t)VELA_DOCS_MAX_CHUNKS - totalChunks) {
                rc = failErrno(EOVERFLOW);
                break;
            }
            uint8_t contentHash[VELA_HASH_BYTES];
            if (sha256Final(&hCtx, contentHash) != 0) {
                rc = failErrno(EIO);
                break;
            }
            rc = onFileEnd(ctx, added, contentHash);
            if (rc != 0) break;
            totalChunks += added;
        }
        pdfCount++;
    }

    pathMapDestroy(&seenRel);
    free(order);
    close(textDirFd);

    if (rc != 0) return rc;
    if (outPdfs) *outPdfs = pdfCount;
    if (outChunks) *outChunks = totalChunks;
    return 0;
}
