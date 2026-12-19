#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "velaBundle.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

static int failWith(int error) {
    errno = error;
    return -1;
}

static bool littleEndianHost(void) {
    const uint16_t one = 1;
    return ((const uint8_t *)&one)[0] == 1u;
}

static bool allZero(const uint8_t *bytes, size_t count) {
    uint8_t value = 0;

    for (size_t i = 0; i < count; ++i) {
        value = (uint8_t)(value | bytes[i]);
    }

    return value == 0u;
}

static int validateFields(const VelaBundleHdr *hdr) {
    const uint32_t known =
        (uint32_t)VELA_BUNDLE_HAS_VIS |
        (uint32_t)VELA_BUNDLE_CENTER_VIS;

    if (!hdr || !littleEndianHost()) {
        return failWith(EINVAL);
    }

    if (memcmp(hdr->magic, "VBDL", 4) != 0 ||
        hdr->version != VELA_BUNDLE_VERSION ||
        (hdr->flags & ~known) != 0u ||
        !isfinite(hdr->visCosTau) ||
        hdr->visCosTau < -1.0f ||
        hdr->visCosTau > 1.0f ||
        !allZero(hdr->reserved, sizeof(hdr->reserved)) ||
        allZero(hdr->textAnchor, VELA_HASH_BYTES) ||
        allZero(hdr->textModelId, VELA_HASH_BYTES)) {
        return failWith(EINVAL);
    }

    if ((hdr->flags & VELA_BUNDLE_HAS_VIS) != 0u) {
        if (allZero(hdr->visAnchor, VELA_HASH_BYTES) ||
            allZero(hdr->visModelId, VELA_HASH_BYTES)) {
            return failWith(EINVAL);
        }
    } else {
        uint32_t tauBits = 0;

        memcpy(&tauBits, &hdr->visCosTau, sizeof(tauBits));

        if (hdr->flags != 0u ||
            tauBits != 0u ||
            !allZero(hdr->visAnchor, VELA_HASH_BYTES) ||
            !allZero(hdr->visModelId, VELA_HASH_BYTES)) {
            return failWith(EINVAL);
        }
    }

    return 0;
}

int velaBundleComputeHash(const VelaBundleHdr *hdr,
                          uint8_t out[VELA_HASH_BYTES]) {
    uint8_t input[1u + VELA_BUNDLE_HASH_INPUT];

    if (!hdr || !out || !littleEndianHost()) {
        return failWith(EINVAL);
    }

    input[0] = 0x03u;
    memcpy(input + 1, hdr, VELA_BUNDLE_HASH_INPUT);
    sha256Hash(input, sizeof(input), out);

    return 0;
}

static int writeAll(int fd, const void *data, size_t size) {
    const uint8_t *cursor = data;

    while (size != 0u) {
        ssize_t n = write(fd, cursor, size);

        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }

        if (n == 0) {
            return failWith(EIO);
        }

        cursor += (size_t)n;
        size -= (size_t)n;
    }

    return 0;
}

static int readExact(int fd, void *data, size_t size) {
    uint8_t *cursor = data;

    while (size != 0u) {
        ssize_t n = read(fd, cursor, size);

        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }

        if (n == 0) {
            return failWith(EBADMSG);
        }

        cursor += (size_t)n;
        size -= (size_t)n;
    }

    return 0;
}

static int requireEof(int fd) {
    uint8_t extra;

    for (;;) {
        ssize_t n = read(fd, &extra, 1);

        if (n == 0) {
            return 0;
        }

        if (n > 0) {
            return failWith(EBADMSG);
        }

        if (errno != EINTR) {
            return -1;
        }
    }
}

static int syncData(int fd) {
    int rc;

    do {
        rc = fdatasync(fd);
    } while (rc != 0 && errno == EINTR);

    return rc;
}

static int fsyncParentDir(int dirFd) {
    int rc;

    do {
        rc = fsync(dirFd);
    } while (rc != 0 && errno == EINTR);

    return rc;
}

static int randomBytes(uint8_t *data, size_t size) {
    while (size != 0u) {
        ssize_t n = getrandom(data, size, 0);

        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }

        if (n == 0) {
            return failWith(EIO);
        }

        data += (size_t)n;
        size -= (size_t)n;
    }

    return 0;
}

static int openParent(const char *path, char **storage,
                      const char **baseName) {
    char *copy;
    char *slash;
    const char *directory;
    const char *name;
    int fd;

    if (!path || path[0] == '\0' || !storage || !baseName) {
        return failWith(EINVAL);
    }

    copy = strdup(path);
    if (!copy) {
        return -1;
    }

    slash = strrchr(copy, '/');

    if (slash) {
        name = slash + 1;
        *slash = '\0';
        directory = (slash == copy) ? "/" : copy;
    } else {
        directory = ".";
        name = copy;
    }

    if (name[0] == '\0' ||
        strcmp(name, ".") == 0 ||
        strcmp(name, "..") == 0) {
        free(copy);
        return failWith(EINVAL);
    }

    fd = open(directory,
              O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);

    if (fd < 0) {
        int saved = errno;
        free(copy);
        return failWith(saved);
    }

    *storage = copy;
    *baseName = name;
    return fd;
}

static int createTemp(int dirFd, char name[64]) {
    static const char digits[] = "0123456789abcdef";
    static const char prefix[] = ".vbundle.tmp.";
    const size_t offset = sizeof(prefix) - 1u;

    for (unsigned attempt = 0; attempt < 64u; ++attempt) {
        uint8_t randomId[16];

        if (randomBytes(randomId, sizeof(randomId)) != 0) {
            return -1;
        }

        memcpy(name, prefix, offset);

        for (size_t i = 0; i < sizeof(randomId); ++i) {
            name[offset + 2u * i] = digits[randomId[i] >> 4u];
            name[offset + 2u * i + 1u] =
                digits[randomId[i] & 15u];
        }

        name[offset + 2u * sizeof(randomId)] = '\0';

        int fd = openat(dirFd, name,
                        O_WRONLY | O_CREAT | O_EXCL |
                        O_NOFOLLOW | O_CLOEXEC,
                        (mode_t)0600);

        if (fd >= 0) {
            return fd;
        }

        if (errno != EEXIST) {
            return -1;
        }
    }

    return failWith(EEXIST);
}

int velaBundleWrite(const char *path, VelaBundleHdr *hdr) {
    VelaBundleHdr value;
    char *storage = NULL;
    const char *baseName = NULL;
    char tempName[64] = {0};
    int dirFd = -1;
    int fd = -1;
    int saved;
    bool ownsTemp = false;

    if (!path || !hdr) {
        return failWith(EINVAL);
    }

    value = *hdr;

    if (validateFields(&value) != 0 ||
        velaBundleComputeHash(&value, value.bundleHash) != 0) {
        return -1;
    }

    dirFd = openParent(path, &storage, &baseName);
    if (dirFd < 0) {
        return -1;
    }

    fd = createTemp(dirFd, tempName);
    if (fd < 0) {
        goto failure;
    }

    ownsTemp = true;

    if (writeAll(fd, &value, sizeof(value)) != 0 ||
        syncData(fd) != 0) {
        goto failure;
    }

    if (close(fd) != 0) {
        fd = -1;
        goto failure;
    }

    fd = -1;

    if (renameat(dirFd, tempName, dirFd, baseName) != 0) {
        goto failure;
    }

    ownsTemp = false;

    if (fsyncParentDir(dirFd) != 0) {
        goto failure;
    }

    if (close(dirFd) != 0) {
        saved = errno;
        free(storage);
        return failWith(saved);
    }

    free(storage);
    *hdr = value;
    return 0;

failure:
    saved = errno;

    if (fd >= 0) {
        (void)close(fd);
    }

    if (ownsTemp) {
        (void)unlinkat(dirFd, tempName, 0);
    }

    if (dirFd >= 0) {
        (void)close(dirFd);
    }

    free(storage);
    return failWith(saved);
}

int velaBundleLoad(const char *path,
                   const uint8_t *expectedHashOpt,
                   VelaBundleHdr *out) {
    VelaBundleHdr value;
    struct stat st;
    uint8_t computed[VELA_HASH_BYTES];
    int fd;
    int saved;

    if (!path || path[0] == '\0' || !out) {
        return failWith(EINVAL);
    }

    fd = open(path,
              O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);

    if (fd < 0) {
        return -1;
    }

    if (fstat(fd, &st) != 0) {
        goto failure;
    }

    if (!S_ISREG(st.st_mode) ||
        st.st_size != (off_t)sizeof(value)) {
        errno = EBADMSG;
        goto failure;
    }

    if (readExact(fd, &value, sizeof(value)) != 0 ||
        requireEof(fd) != 0) {
        goto failure;
    }

    if (close(fd) != 0) {
        return -1;
    }

    if (validateFields(&value) != 0) {
        return failWith(EBADMSG);
    }

    if (velaBundleComputeHash(&value, computed) != 0) {
        return -1;
    }

    if (!sha256Equal(computed, value.bundleHash)) {
        return failWith(EBADMSG);
    }

    if (expectedHashOpt &&
        !sha256Equal(computed, expectedHashOpt)) {
        return failWith(EACCES);
    }

    *out = value;
    return 0;

failure:
    saved = errno;
    (void)close(fd);
    return failWith(saved);
}
