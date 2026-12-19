#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "velaVisQuery.h"
#include "velaFormat.h"
#include "velaShaNi.h"
#include "velaTypes.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

enum {
    VELA_VIS_MAX_PDF_BYTES   = 256u * 1024u * 1024u,
    VELA_VIS_MAX_OPEN_OUT    = 64u * 1024u,
    VELA_VIS_OPEN_WALL_MS    = 30000u,
    VELA_VIS_MAX_PAGE        = 2000u,
    VELA_VIS_MAX_IMG_INDEX   = 4096u,
    VELA_VIS_MAX_TMP_FILES   = 4096u,
    VELA_VIS_MAX_TMP_BYTES   = 512u * 1024u * 1024u
};

static bool isCancelled(volatile sig_atomic_t *cf) {
    return cf && *cf != 0;
}

static uint64_t visMonoMs(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

int velaVisCenterQuery(const float *raw, uint32_t dim, float *out) {
    if (!raw || !out || dim == 0u || dim > VELA_MAX_DIM) return -1;

    double sum = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        if (!isfinite(raw[i])) return -1;
        sum += (double)raw[i];
    }
    double mean = sum / (double)dim;

    double norm2 = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        double c = (double)raw[i] - mean;
        norm2 += c * c;
    }
    double norm = sqrt(norm2);
    if (!isfinite(norm) || norm <= 1e-12) return -1;

    for (uint32_t i = 0; i < dim; i++) {
        float v = (float)(((double)raw[i] - mean) / norm);
        if (!isfinite(v)) return -1;
        out[i] = v;
    }
    return 0;
}

int velaVisQuantizeQuery(const float *vec, uint32_t dim, float docScale,
                         int8_t *outQ, float *outQueryScale,
                         uint32_t *outClampedDims) {
    if (!vec || !outQ || !outQueryScale || !outClampedDims ||
        dim == 0u || dim > VELA_MAX_DIM ||
        !isfinite(docScale) || docScale <= 1e-12f) {
        return -1;
    }

    float maxAbs = 0.0f;
    uint32_t clamped = 0;
    for (uint32_t i = 0; i < dim; i++) {
        if (!isfinite(vec[i])) return -1;
        float a = fabsf(vec[i]);
        if (a > maxAbs) maxAbs = a;
        if (a / docScale >= 126.5f) clamped++;
    }

    float qScale = docScale;
    if (clamped * 100u >= dim) {
        float dyn = maxAbs / 126.0f;
        if (isfinite(dyn) && dyn > docScale) {
            qScale = dyn;
        }
        clamped = 0;
        for (uint32_t i = 0; i < dim; i++) {
            if (fabsf(vec[i]) / qScale >= 126.5f) clamped++;
        }
    }

    velaQuantizeF32ToInt8(vec, dim, qScale, outQ);
    *outQueryScale = qScale;
    *outClampedDims = clamped;
    return 0;
}

float velaVisCosEst(int32_t rawDotScore, float queryScale, float docScale) {
    if (!isfinite(queryScale) || !isfinite(docScale)) return 0.0f;
    double est = (double)rawDotScore * (double)queryScale * (double)docScale;
    if (!isfinite(est)) return 0.0f;
    return (float)est;
}

static int cmpRrfItem(const void *pa, const void *pb) {
    const VelaRrfItem *a = (const VelaRrfItem *)pa;
    const VelaRrfItem *b = (const VelaRrfItem *)pb;
    /* Strict weak ordering (no pairwise epsilon band; C11 7.22.5p4). */
    if (a->rrfScore > b->rrfScore) return -1;
    if (a->rrfScore < b->rrfScore) return 1;
    if (a->isVis != b->isVis) return a->isVis ? 1 : -1;
    if (a->origId != b->origId) return (a->origId < b->origId) ? -1 : 1;
    if (a->index != b->index) return (a->index < b->index) ? -1 : 1;
    return 0;
}

uint32_t velaRrfFuseKeyed(const uint64_t *textOrigIds,
                          const uint64_t *textKeysOpt, uint32_t nText,
                          const uint64_t *visOrigIds,
                          const uint64_t *visKeysOpt, const float *visCosEst,
                          uint32_t nVis, float visCosTau, uint32_t rrfK,
                          float wText, float wVis, VelaRrfItem *out,
                          uint32_t maxOut) {
    if (!out || maxOut == 0u) return 0u;
    if (rrfK == 0u) rrfK = 60u;
    if (!isfinite(wText) || wText < 0.0f) wText = 1.0f;
    if (!isfinite(wVis) || wVis < 0.0f) wVis = 0.5f;

    uint64_t cap = (uint64_t)nText + (uint64_t)nVis;
    if (cap == 0u || cap > (uint64_t)SIZE_MAX / sizeof(VelaRrfItem)) return 0u;

    VelaRrfItem *buf = malloc((size_t)cap * sizeof(VelaRrfItem));
    uint64_t *keys = (textKeysOpt && visKeysOpt)
        ? calloc((size_t)cap, sizeof(uint64_t)) : NULL;
    if (!buf || ((textKeysOpt && visKeysOpt) && !keys)) {
        free(keys);
        free(buf);
        return 0u;
    }

    uint32_t count = 0;
    for (uint32_t i = 0; i < nText && textOrigIds; i++) {
        float sc = wText / (float)(rrfK + i + 1u);
        if (!isfinite(sc)) continue;
        buf[count] = (VelaRrfItem){
            .index = i,
            .origId = textOrigIds[i],
            .isVis = false,
            .cosEst = 0.0f,
            .rrfScore = sc
        };
        if (keys) keys[count] = textKeysOpt[i];
        count++;
    }

    for (uint32_t i = 0; i < nVis && visOrigIds && visCosEst; i++) {
        float c = visCosEst[i];
        if (!isfinite(c) || c < visCosTau - 1e-6f) continue;
        float sc = wVis / (float)(rrfK + i + 1u);
        if (!isfinite(sc)) continue;

        /* Fuse matching (path, page) across modalities additively when keys match. */
        bool merged = false;
        if (keys && visKeysOpt[i] != 0u) {
            for (uint32_t j = 0; j < count; j++) {
                if (!buf[j].isVis && keys[j] == visKeysOpt[i]) {
                    float combined = buf[j].rrfScore + sc;
                    if (isfinite(combined)) buf[j].rrfScore = combined;
                    if (c > buf[j].cosEst) buf[j].cosEst = c;
                    merged = true;
                    break;
                }
            }
        }
        if (!merged) {
            buf[count] = (VelaRrfItem){
                .index = i,
                .origId = visOrigIds[i],
                .isVis = true,
                .cosEst = c,
                .rrfScore = sc
            };
            if (keys) keys[count] = visKeysOpt[i];
            count++;
        }
    }

    if (count > 1u) {
        qsort(buf, count, sizeof(VelaRrfItem), cmpRrfItem);
    }

    uint32_t ret = (count < maxOut) ? count : maxOut;
    if (ret > 0u) memcpy(out, buf, (size_t)ret * sizeof(VelaRrfItem));
    free(keys);
    free(buf);
    return ret;
}

uint32_t velaRrfFuse(const uint64_t *textOrigIds, uint32_t nText,
                     const uint64_t *visOrigIds, const float *visCosEst,
                     uint32_t nVis, float visCosTau, uint32_t rrfK,
                     float wText, float wVis, VelaRrfItem *out,
                     uint32_t maxOut) {
    return velaRrfFuseKeyed(textOrigIds, NULL, nText, visOrigIds, NULL,
                            visCosEst, nVis, visCosTau, rrfK, wText, wVis,
                            out, maxOut);
}

static bool hexLowerCopy(const char *src, char dst[65]) {
    for (size_t i = 0; i < 64u; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c >= '0' && c <= '9') dst[i] = (char)c;
        else if (c >= 'a' && c <= 'f') dst[i] = (char)c;
        else if (c >= 'A' && c <= 'F') dst[i] = (char)(c - 'A' + 'a');
        else return false;
    }
    dst[64] = '\0';
    return true;
}

void velaStripProvenance(const char *snippet, char *outDisplay, size_t cap,
                         char outPdfSha[65], char outImgSha[65]) {
    if (outPdfSha) outPdfSha[0] = '\0';
    if (outImgSha) outImgSha[0] = '\0';
    if (outDisplay && cap > 0u) outDisplay[0] = '\0';
    if (!snippet) return;

    /* Exact suffix format: " | pdf256:<64hex> img256:<64hex>" = 146 bytes. */
    static const char tag1[] = " | pdf256:";
    static const char tag2[] = " img256:";
    const size_t suffixLen = (sizeof(tag1) - 1u) + 64u + (sizeof(tag2) - 1u) + 64u;

    size_t len = strlen(snippet);
    size_t copyLen = len;
    if (len >= suffixLen) {
        const char *tail = snippet + (len - suffixLen);
        char pHex[65], iHex[65];
        if (memcmp(tail, tag1, sizeof(tag1) - 1u) == 0 &&
            memcmp(tail + (sizeof(tag1) - 1u) + 64u, tag2, sizeof(tag2) - 1u) == 0 &&
            hexLowerCopy(tail + (sizeof(tag1) - 1u), pHex) &&
            hexLowerCopy(tail + (sizeof(tag1) - 1u) + 64u + (sizeof(tag2) - 1u), iHex)) {
            if (outPdfSha) memcpy(outPdfSha, pHex, 65u);
            if (outImgSha) memcpy(outImgSha, iHex, 65u);
            copyLen = len - suffixLen;
        }
    }

    if (outDisplay && cap > 0u) {
        if (copyLen >= cap) copyLen = cap - 1u;
        memcpy(outDisplay, snippet, copyLen);
        outDisplay[copyLen] = '\0';
    }
}

/* ---------- TOCTOU-free sandboxed Poppler helpers ---------- */

static void printAsciiBuf(const char *buf, size_t len, FILE *out) {
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)buf[i];
        if (c == '\n' || c == '\t' || (c >= 0x20u && c <= 0x7eu)) {
            fputc((int)c, out);
        } else if (c == '\r') {
            continue;
        } else {
            fputc(' ', out);
        }
    }
    if (len > 0u && buf[len - 1u] != '\n') fputc('\n', out);
}

static int setClampedLimit(int resource, rlim_t soft, rlim_t hard) {
    struct rlimit cur;
    if (getrlimit(resource, &cur) != 0) return -1;
    if (cur.rlim_max != RLIM_INFINITY) {
        if (hard > cur.rlim_max) hard = cur.rlim_max;
        if (soft > hard) soft = hard;
    }
    struct rlimit rl = { .rlim_cur = soft, .rlim_max = hard };
    return setrlimit(resource, &rl);
}

static bool dirExceedsBudget(const char *dirPath) {
    int dfd = open(dirPath, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) return false;
    DIR *dp = fdopendir(dfd);
    if (!dp) { close(dfd); return false; }

    size_t count = 0;
    uint64_t bytes = 0;
    bool exceeded = false;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        count++;
        if (count > (size_t)VELA_VIS_MAX_TMP_FILES) { exceeded = true; break; }
        struct stat st;
        if (fstatat(dfd, de->d_name, &st, AT_SYMLINK_NOFOLLOW) == 0 && st.st_size > 0) {
            if ((uint64_t)st.st_size > (uint64_t)VELA_VIS_MAX_TMP_BYTES - bytes) {
                exceeded = true;
                break;
            }
            bytes += (uint64_t)st.st_size;
        }
    }
    closedir(dp);
    return exceeded;
}

static int runPopplerOnFd(int pdfFd, const char *exe, char *const argv[],
                          bool captureStdout, const char *watchDirOpt,
                          volatile sig_atomic_t *cancelFlag,
                          char *outBuf, size_t outCap, size_t *outLen,
                          bool *outTruncated) {
    if (outLen) *outLen = 0u;
    if (outTruncated) *outTruncated = false;
    if (isCancelled(cancelFlag)) return -2;

    int pfd[2] = { -1, -1 };
    if (captureStdout && pipe2(pfd, O_CLOEXEC | O_NONBLOCK) != 0) return -1;

    pid_t parent = getpid();
    pid_t pid = fork();
    if (pid < 0) {
        if (captureStdout) { close(pfd[0]); close(pfd[1]); }
        return -1;
    }

    if (pid == 0) {
        if (setpgid(0, 0) != 0) _exit(127);
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0) _exit(127);
        if (getppid() != parent) _exit(127);

        struct sigaction dfl = {0};
        dfl.sa_handler = SIG_DFL;
        if (sigemptyset(&dfl.sa_mask) != 0 ||
            sigaction(SIGINT, &dfl, NULL) != 0 ||
            sigaction(SIGTERM, &dfl, NULL) != 0 ||
            sigaction(SIGPIPE, &dfl, NULL) != 0 ||
            sigaction(SIGCHLD, &dfl, NULL) != 0 ||
            sigaction(SIGXCPU, &dfl, NULL) != 0) {
            _exit(127);
        }
        sigset_t empty;
        if (sigemptyset(&empty) != 0 || sigprocmask(SIG_SETMASK, &empty, NULL) != 0) {
            _exit(127);
        }

        if (setClampedLimit(RLIMIT_AS, (rlim_t)(1536ULL << 20), (rlim_t)(1536ULL << 20)) != 0 ||
            setClampedLimit(RLIMIT_CPU, 30, 31) != 0 ||
            setClampedLimit(RLIMIT_CORE, 0, 0) != 0 ||
            setClampedLimit(RLIMIT_FSIZE, (rlim_t)(256ULL << 20), (rlim_t)(256ULL << 20)) != 0) {
            _exit(127);
        }

        int devNull = open("/dev/null", O_RDWR);
        if (devNull < 0) _exit(127);

        int safePdf = fcntl(pdfFd, F_DUPFD, 4);
        int safeNull = fcntl(devNull, F_DUPFD, 4);
        int safeOut = captureStdout ? fcntl(pfd[1], F_DUPFD, 4) : safeNull;
        if (safePdf < 0 || safeNull < 0 || safeOut < 0) _exit(127);

        if (dup2(safeNull, STDIN_FILENO) < 0 ||
            dup2(safeOut, STDOUT_FILENO) < 0 ||
            dup2(safeNull, STDERR_FILENO) < 0 ||
            dup2(safePdf, 3) < 0) {
            _exit(127);
        }

        if (fcntl(3, F_SETFD, 0) != 0) _exit(127);
        int fl3 = fcntl(3, F_GETFL);
        if (fl3 >= 0) (void)fcntl(3, F_SETFL, fl3 & ~O_NONBLOCK);
        if (lseek(3, 0, SEEK_SET) != 0) _exit(127);

        if (captureStdout) {
            int flOut = fcntl(STDOUT_FILENO, F_GETFL);
            if (flOut >= 0) (void)fcntl(STDOUT_FILENO, F_SETFL, flOut & ~O_NONBLOCK);
        }

        if (close_range(4u, UINT_MAX, 0) != 0) _exit(127);

        char *envp[] = { "PATH=/usr/bin:/bin", "LC_ALL=C.UTF-8", NULL };
        execve(exe, argv, envp);
        _exit(127);
    }

    (void)setpgid(pid, pid);
    if (captureStdout) close(pfd[1]);

    uint64_t deadline = visMonoMs() + (uint64_t)VELA_VIS_OPEN_WALL_MS;
    size_t len = 0;
    bool gotEof = !captureStdout;
    bool hitCap = false;
    bool ok = true;

    if (captureStdout) {
        for (;;) {
            if (isCancelled(cancelFlag)) { ok = false; break; }
            uint64_t now = visMonoMs();
            if (now >= deadline) { ok = false; break; }

            struct pollfd prfd = { .fd = pfd[0], .events = POLLIN };
            int waitMs = (deadline - now > 50ULL) ? 50 : (int)(deadline - now);
            int pr = poll(&prfd, 1, waitMs);
            if (pr < 0) {
                if (errno == EINTR) continue;
                ok = false;
                break;
            }
            if (pr == 0) continue;

            if (len >= outCap) {
                uint8_t probeByte = 0;
                ssize_t prb = read(pfd[0], &probeByte, 1);
                if (prb > 0) hitCap = true;
                else if (prb == 0) gotEof = true;
                else if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                else ok = false;
                break;
            }
            ssize_t r = read(pfd[0], outBuf + len, outCap - len);
            if (r < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                ok = false;
                break;
            }
            if (r == 0) { gotEof = true; break; }
            len += (size_t)r;
        }
        close(pfd[0]);
    }

    /* Bounded waitid(WNOWAIT) so PGID is killed strictly BEFORE waitpid reaps PID. */
    bool exited = false;
    if (ok && gotEof && !hitCap) {
        for (;;) {
            if (isCancelled(cancelFlag)) { ok = false; break; }
            if (watchDirOpt && dirExceedsBudget(watchDirOpt)) { ok = false; break; }
            siginfo_t si;
            memset(&si, 0, sizeof(si));
            int wr = waitid(P_PID, (id_t)pid, &si, WEXITED | WNOHANG | WNOWAIT);
            if (wr == 0 && si.si_pid == pid) { exited = true; break; }
            if (wr < 0 && errno != EINTR) { ok = false; break; }
            uint64_t now = visMonoMs();
            if (now >= deadline) { ok = false; break; }
            int ms = (deadline - now > 50ULL) ? 50 : (int)(deadline - now);
            (void)poll(NULL, 0, ms);
        }
    }

    /* Kill any residual descendants in PGID strictly before reaping leader. */
    (void)kill(-pid, SIGKILL);
    if (!exited) (void)kill(pid, SIGKILL);

    int wst = 0;
    while (waitpid(pid, &wst, 0) < 0 && errno == EINTR) {}

    if (isCancelled(cancelFlag)) return -2;
    if (ok && hitCap) {
        if (outLen) *outLen = len;
        if (outTruncated) *outTruncated = true;
        return 0;
    }
    if (!ok || !WIFEXITED(wst) || WEXITSTATUS(wst) != 0) return -1;

    if (outLen) *outLen = len;
    return 0;
}

int velaOpenPdfPageFd(int pdfFd, uint32_t page,
                      volatile sig_atomic_t *cancelFlag, FILE *outStream) {
    if (pdfFd < 0 || page == 0u || page > VELA_VIS_MAX_PAGE || !outStream) return -1;

    struct stat st;
    if (fstat(pdfFd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size <= 0 || (uint64_t)st.st_size > (uint64_t)VELA_VIS_MAX_PDF_BYTES) {
        return -1;
    }

    char *buf = malloc(VELA_VIS_MAX_OPEN_OUT);
    if (!buf) return -1;

    char pStr[16];
    snprintf(pStr, sizeof(pStr), "%u", page);
    char *argv[] = {
        "pdftotext", "-q", "-enc", "UTF-8", "-f", pStr, "-l", pStr,
        "/proc/self/fd/3", "-", NULL
    };

    size_t got = 0;
    bool truncated = false;
    int rc = runPopplerOnFd(pdfFd, "/usr/bin/pdftotext", argv, true, NULL,
                            cancelFlag, buf, VELA_VIS_MAX_OPEN_OUT, &got, &truncated);
    if (rc == 0) {
        if (got == 0u) {
            fprintf(outStream, "  [empty page %u]\n", page);
        } else {
            printAsciiBuf(buf, got, outStream);
            if (truncated) {
                fprintf(outStream, "  [truncated at %u bytes]\n",
                        (unsigned)VELA_VIS_MAX_OPEN_OUT);
            }
        }
    }
    free(buf);
    return rc;
}

static int hashFdPread(int fd, uint64_t maxBytes, volatile sig_atomic_t *cancelFlag,
                       uint8_t outHash[VELA_HASH_BYTES]) {
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size <= 0 || (uint64_t)st.st_size > maxBytes) {
        return -1;
    }

    uint8_t buf[65536];
    Sha256Ctx ctx;
    sha256Init(&ctx, true);
    off_t off = 0;
    for (;;) {
        if (isCancelled(cancelFlag)) return -2;
        ssize_t r = pread(fd, buf, sizeof(buf), off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        sha256Update(&ctx, buf, (size_t)r);
        off += r;
    }
    return sha256Final(&ctx, outHash) == 0 ? 0 : -1;
}

static void cleanDirContents(const char *dirPath) {
    int dfd = open(dirPath, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) return;
    DIR *dp = fdopendir(dfd);
    if (!dp) { close(dfd); return; }

    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        (void)unlinkat(dfd, de->d_name, 0);
    }
    closedir(dp);
}

static bool parseExtractedImgNum(const char *name, uint32_t *outNum) {
    if (strncmp(name, "img-", 4) != 0) return false;
    const char *p = name + 4;
    if (*p < '0' || *p > '9') return false;
    uint32_t val = 0;
    while (*p >= '0' && *p <= '9') {
        val = val * 10u + (uint32_t)(*p++ - '0');
        if (val > VELA_VIS_MAX_IMG_INDEX) return false;
    }
    if (*p != '.') return false;
    *outNum = val;
    return true;
}

static int verifyKthExtractedImage(const char *tmpDir, uint32_t k,
                                   const uint8_t expectedImgSha[VELA_HASH_BYTES],
                                   volatile sig_atomic_t *cancelFlag) {
    if (k == 0u || k > VELA_VIS_MAX_IMG_INDEX) return -1;
    int dfd = open(tmpDir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) return -1;
    DIR *dp = fdopendir(dfd);
    if (!dp) { close(dfd); return -1; }

    /* Match Poppler numeric slot img-<N>.<ext> directly (N == k - 1; avoids strcmp mis-ordering >= 1000). */
    char matchedName[NAME_MAX + 1] = {0};
    bool found = false;
    uint32_t target = k - 1u;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        struct stat st;
        if (fstatat(dfd, de->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(st.st_mode)) {
            continue;
        }
        uint32_t num = 0;
        if (parseExtractedImgNum(de->d_name, &num) && num == target) {
            if (strlen(de->d_name) < sizeof(matchedName)) {
                strcpy(matchedName, de->d_name);
                found = true;
            }
            break;
        }
    }

    int rc = -1;
    if (found) {
        int imgFd = openat(dfd, matchedName, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (imgFd >= 0) {
            uint8_t actual[VELA_HASH_BYTES];
            rc = hashFdPread(imgFd, 128ULL << 20, cancelFlag, actual);
            close(imgFd);
            if (rc == 0 && !sha256Equal(actual, expectedImgSha)) rc = -1;
        }
    }
    closedir(dp);
    return rc;
}

static int makeSafeVisTmpDir(char outDir[PATH_MAX]) {
    const char *bases[3];
    bases[0] = getenv("TMPDIR");
    bases[1] = getenv("XDG_RUNTIME_DIR");
    bases[2] = "/tmp";

    for (size_t i = 0; i < 3u; i++) {
        const char *b = bases[i];
        if (!b || b[0] != '/') continue;
        size_t bl = strlen(b);
        while (bl > 1u && b[bl - 1u] == '/') bl--;
        if (bl + 20u >= PATH_MAX) continue;

        /* For non-/tmp bases, verify owned directory with no group/other write. */
        if (i < 2u) {
            char bCopy[PATH_MAX];
            memcpy(bCopy, b, bl);
            bCopy[bl] = '\0';
            int bfd = open(bCopy, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            if (bfd < 0) continue;
            struct stat st;
            bool good = (fstat(bfd, &st) == 0 && S_ISDIR(st.st_mode) &&
                         st.st_uid == geteuid() && (st.st_mode & (S_IWGRP | S_IWOTH)) == 0);
            close(bfd);
            if (!good) continue;
        }

        memcpy(outDir, b, bl);
        memcpy(outDir + bl, "/vela_vis_XXXXXX", 17u);
        if (mkdtemp(outDir) != NULL) {
            if (chmod(outDir, 0700) == 0) return 0;
            (void)rmdir(outDir);
        }
    }
    return -1;
}

static bool parseImgIndex(const char *disp, uint32_t *outK) {
    const char *p = strstr(disp, " img");
    if (!p) return false;
    p += 4;
    if (*p < '0' || *p > '9') return false;
    uint32_t v = 0;
    while (*p >= '0' && *p <= '9') {
        v = v * 10u + (uint32_t)(*p++ - '0');
        if (v > VELA_VIS_MAX_IMG_INDEX) return false;
    }
    if (*p != ' ' && *p != '\0') return false;
    *outK = v;
    return true;
}

int velaOpenVisualVerifyFd(int pdfFd, uint32_t page, const char *rawSnippet,
                           volatile sig_atomic_t *cancelFlag, FILE *outStream) {
    if (pdfFd < 0 || page > VELA_VIS_MAX_PAGE ||
        !rawSnippet || !outStream) {
        return -1;
    }

    char disp[4096], pdfHex[65], imgHex[65];
    velaStripProvenance(rawSnippet, disp, sizeof(disp), pdfHex, imgHex);
    if (!pdfHex[0] || !imgHex[0]) {
        fprintf(outStream, "[WARNING] Visual hit lacks full provenance digests\n  ");
        printAsciiBuf(disp, strlen(disp), outStream);
        return 0;
    }

    uint8_t expPdf[VELA_HASH_BYTES], expImg[VELA_HASH_BYTES];
    if (velaHexToHash(pdfHex, expPdf) != 0 || velaHexToHash(imgHex, expImg) != 0) {
        fprintf(outStream, "[FAIL] Malformed visual provenance digest\n");
        return -1;
    }

    /* Standalone loose image (page == 0): direct SHA-256 verification, zero subprocesses. */
    if (page == 0u) {
        if (!sha256Equal(expPdf, expImg)) {
            fprintf(outStream, "[FAIL] Inconsistent standalone image provenance digests\n");
            return -1;
        }
        uint8_t actImg[VELA_HASH_BYTES];
        int hrc = hashFdPread(pdfFd, 64ULL << 20, cancelFlag, actImg);
        if (hrc == -2) return -2;
        if (hrc == 0 && sha256Equal(actImg, expImg)) {
            fprintf(outStream,
                    "[PASS] Verified standalone image provenance (img256=%.16s...)\n  ",
                    imgHex);
            printAsciiBuf(disp, strlen(disp), outStream);
            return 0;
        }
        fprintf(outStream,
                "[FAIL] Standalone image SHA-256 mismatch (expected %.16s...)\n",
                imgHex);
        return -1;
    }

    uint8_t actPdf[VELA_HASH_BYTES];
    int hrc = hashFdPread(pdfFd, VELA_VIS_MAX_PDF_BYTES, cancelFlag, actPdf);
    if (hrc == -2) return -2;
    if (hrc != 0 || !sha256Equal(actPdf, expPdf)) {
        fprintf(outStream, "[FAIL] PDF SHA-256 mismatch (source file changed)\n");
        return -1;
    }

    uint32_t imgK = 0;
    if (!parseImgIndex(disp, &imgK)) {
        fprintf(outStream, "[FAIL] Cannot parse figure index from visual snippet\n");
        return -1;
    }

    char tmpDir[PATH_MAX];
    if (makeSafeVisTmpDir(tmpDir) != 0) return -1;

    char pStr[16];
    snprintf(pStr, sizeof(pStr), "%u", page);

    int rc = -1;
    size_t tLen = strlen(tmpDir);
    if (imgK == 0u) {
        char outPrefix[PATH_MAX], pngPath[PATH_MAX];
        if (tLen + 12u < sizeof(outPrefix)) {
            memcpy(outPrefix, tmpDir, tLen);
            memcpy(outPrefix + tLen, "/page", 6u);
            memcpy(pngPath, tmpDir, tLen);
            memcpy(pngPath + tLen, "/page.png", 10u);
            char *argv[] = {
                "pdftoppm", "-r", "100", "-png", "-cropbox", "-f", pStr, "-l", pStr,
                "-singlefile", "/proc/self/fd/3", outPrefix, NULL
            };
            rc = runPopplerOnFd(pdfFd, "/usr/bin/pdftoppm", argv, false, tmpDir,
                                cancelFlag, NULL, 0, NULL, NULL);
            if (rc == 0) {
                int imgFd = open(pngPath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
                if (imgFd < 0) {
                    rc = -1;
                } else {
                    uint8_t actImg[VELA_HASH_BYTES];
                    rc = hashFdPread(imgFd, 128ULL << 20, cancelFlag, actImg);
                    close(imgFd);
                    if (rc == 0 && !sha256Equal(actImg, expImg)) rc = -1;
                }
            }
        }
    } else {
        char outPrefix[PATH_MAX];
        if (tLen + 8u < sizeof(outPrefix)) {
            memcpy(outPrefix, tmpDir, tLen);
            memcpy(outPrefix + tLen, "/img", 5u);
            /* Primary path matches velaV22Ingest.py (`pdfimages -png -j`). */
            char *argvJ[] = {
                "pdfimages", "-f", pStr, "-l", pStr, "-png", "-j",
                "/proc/self/fd/3", outPrefix, NULL
            };
            rc = runPopplerOnFd(pdfFd, "/usr/bin/pdfimages", argvJ, false, tmpDir,
                                cancelFlag, NULL, 0, NULL, NULL);
            if (rc == 0) {
                rc = verifyKthExtractedImage(tmpDir, imgK, expImg, cancelFlag);
            }
            if (rc != 0 && rc != -2) {
                cleanDirContents(tmpDir);
                char *argvPng[] = {
                    "pdfimages", "-f", pStr, "-l", pStr, "-png",
                    "/proc/self/fd/3", outPrefix, NULL
                };
                rc = runPopplerOnFd(pdfFd, "/usr/bin/pdfimages", argvPng, false, tmpDir,
                                    cancelFlag, NULL, 0, NULL, NULL);
                if (rc == 0) {
                    rc = verifyKthExtractedImage(tmpDir, imgK, expImg, cancelFlag);
                }
            }
        }
    }

    cleanDirContents(tmpDir);
    (void)rmdir(tmpDir);

    if (rc == -2) return -2;
    if (rc == 0) {
        fprintf(outStream, "[PASS] Verified visual provenance (pdf256=%.16s... img256=%.16s...)\n  ",
                pdfHex, imgHex);
        printAsciiBuf(disp, strlen(disp), outStream);
        return 0;
    }

    fprintf(outStream, "[FAIL] Visual image SHA-256 mismatch (expected %.16s...)\n", imgHex);
    return -1;
}
