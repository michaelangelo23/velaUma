#define _GNU_SOURCE
#include "velaEmbed.h"
#include "velaTypes.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int parseLoopbackUrl(const char *url, uint16_t *outPort) {
    if (!url || !url[0]) { *outPort = 8099; return 0; }
    const char *p = url;
    if (strncmp(p, "http://", 7) == 0) p += 7;
    if (strncmp(p, "127.0.0.1:", 10) == 0) p += 10;
    else if (strncmp(p, "localhost:", 10) == 0) p += 10;
    else return -1; /* strictly loopback-only for offline security */
    char *end = NULL;
    unsigned long v = strtoul(p, &end, 10);
    if (!end || (*end != '\0' && *end != '/') || v == 0 || v > 65535UL) return -1;
    *outPort = (uint16_t)v;
    return 0;
}

static int connectLoopback(uint16_t port, int timeoutSec) {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    struct timeval tv = { .tv_sec = timeoutSec, .tv_usec = 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_port   = htons(port);
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&sin, sizeof(sin)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int sendAll(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t w = send(fd, p, len, MSG_NOSIGNAL);
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        if (w == 0) return -1;
        p += (size_t)w; len -= (size_t)w;
    }
    return 0;
}

static uint64_t monoMs(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

static bool hdrHasChunked(const char *hdrs, size_t hdrLen) {
    const char *needle = "transfer-encoding:";
    size_t nlen = strlen(needle);
    size_t pos = 0;
    while (pos < hdrLen) {
        const char *cr = memchr(hdrs + pos, '\r', hdrLen - pos);
        size_t lineLen = cr ? (size_t)(cr - (hdrs + pos)) : (hdrLen - pos);
        if (lineLen >= nlen && strncasecmp(hdrs + pos, needle, nlen) == 0) {
            for (size_t j = nlen; j + 7u <= lineLen; j++) {
                if (strncasecmp(hdrs + pos + j, "chunked", 7) == 0) {
                    bool leftOk  = (j == nlen || hdrs[pos + j - 1] == ' ' || hdrs[pos + j - 1] == '\t' || hdrs[pos + j - 1] == ',');
                    bool rightOk = (j + 7u == lineLen || hdrs[pos + j + 7u] == ' ' || hdrs[pos + j + 7u] == '\t' || hdrs[pos + j + 7u] == ',');
                    if (leftOk && rightOk) return true;
                }
            }
        }
        if (!cr) break;
        pos += lineLen + 1u;
        if (pos < hdrLen && hdrs[pos] == '\n') pos++;
    }
    return false;
}

static char *httpRequest(uint16_t port, const char *req, size_t reqLen, size_t *outBodyLen) {
    int fd = connectLoopback(port, 30);
    if (fd < 0) return NULL;
    if (sendAll(fd, req, reqLen) != 0) { close(fd); return NULL; }

    uint64_t deadlineMs = monoMs() + 120000ULL;
    size_t cap = 65536, len = 0;
    char *buf = malloc(cap);
    if (!buf) { close(fd); return NULL; }
    for (;;) {
        if (monoMs() > deadlineMs) { free(buf); close(fd); return NULL; }
        if (len + 4096 >= cap) {
            if (cap >= 64u * 1024u * 1024u) { free(buf); close(fd); return NULL; }
            cap *= 2u;
            char *nb = realloc(buf, cap);
            if (!nb) { free(buf); close(fd); return NULL; }
            buf = nb;
        }
        ssize_t r = recv(fd, buf + len, cap - len - 1u, 0);
        if (r < 0) { if (errno == EINTR) continue; free(buf); close(fd); return NULL; }
        if (r == 0) break;
        len += (size_t)r;
    }
    close(fd);
    buf[len] = '\0';

    char *sep = strstr(buf, "\r\n\r\n");
    if (!sep) { free(buf); return NULL; }
    size_t hdrLen = (size_t)(sep - buf);
    char *firstCr = memchr(buf, '\r', hdrLen);
    size_t statusLen = firstCr ? (size_t)(firstCr - buf) : hdrLen;
    if (statusLen < 12 || strncmp(buf, "HTTP/1.", 7) != 0 ||
        (buf[7] != '0' && buf[7] != '1') || strncmp(buf + 8, " 200", 4) != 0 || (statusLen > 12 && buf[12] != ' ')) {
        free(buf); return NULL;
    }

    bool isChunked = hdrHasChunked(buf, hdrLen);
    char *body = sep + 4;
    size_t bodyLen = len - (size_t)(body - buf);

    if (!isChunked) {
        char *out = malloc(bodyLen + 1u);
        if (!out) { free(buf); return NULL; }
        memcpy(out, body, bodyLen);
        out[bodyLen] = '\0';
        free(buf);
        if (outBodyLen) *outBodyLen = bodyLen;
        return out;
    }

    /* Strict HTTP/1.1 chunked body decoder (validates hex digits, payload CRLF, and final 0-chunk). */
    char *out = malloc(bodyLen + 1u);
    if (!out) { free(buf); return NULL; }
    size_t outPos = 0;
    char *p = body;
    char *end = body + bodyLen;
    bool gotZero = false;
    while (p < end) {
        char *crlf = strstr(p, "\r\n");
        if (!crlf || crlf == p) { free(out); free(buf); return NULL; }
        if (!isxdigit((unsigned char)*p)) { free(out); free(buf); return NULL; }
        errno = 0;
        char *hexEnd = NULL;
        unsigned long chunkSz = strtoul(p, &hexEnd, 16);
        if (errno != 0 || !hexEnd || hexEnd == p || (*hexEnd != '\r' && *hexEnd != ';')) {
            free(out); free(buf); return NULL;
        }
        p = crlf + 2;
        if (chunkSz == 0) {
            if ((size_t)(end - p) < 2u || p[0] != '\r' || p[1] != '\n') {
                free(out); free(buf); return NULL;
            }
            gotZero = true;
            break;
        }
        if (chunkSz > (size_t)(end - p) || (size_t)(end - p) - chunkSz < 2u ||
            p[chunkSz] != '\r' || p[chunkSz + 1u] != '\n') {
            free(out); free(buf); return NULL;
        }
        memcpy(out + outPos, p, chunkSz);
        outPos += chunkSz;
        p += chunkSz + 2u;
    }
    if (!gotZero) { free(out); free(buf); return NULL; }
    out[outPos] = '\0';
    free(buf);
    if (outBodyLen) *outBodyLen = outPos;
    return out;
}

static bool probeHealth(uint16_t port) {
    const char *req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    size_t blen = 0;
    char *resp = httpRequest(port, req, strlen(req), &blen);
    if (!resp) return false;
    bool ok = (strstr(resp, "\"status\":\"ok\"") != NULL || strstr(resp, "\"status\": \"ok\"") != NULL);
    free(resp);
    return ok;
}

static uint16_t pickFreeLoopbackPort(void) {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return 18099;
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sin.sin_port = 0;
    uint16_t port = 18099;
    if (bind(fd, (struct sockaddr *)&sin, sizeof(sin)) == 0) {
        socklen_t sl = sizeof(sin);
        if (getsockname(fd, (struct sockaddr *)&sin, &sl) == 0) port = ntohs(sin.sin_port);
    }
    close(fd);
    return port;
}

int velaEmbedOpen(const char *urlOpt, const char *modelPathOpt,
                  const char *serverBinOpt, VelaEmbedClient *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->serverPid = -1;

    const char *envUrl = getenv("VELA_EMBED_URL");
    const char *useUrl = (urlOpt && urlOpt[0]) ? urlOpt : envUrl;
    uint16_t port = 8099;
    if (parseLoopbackUrl(useUrl, &port) != 0) return -1;

    if (probeHealth(port)) {
        out->port = port;
        out->initialized = true;
        return 0;
    }

    /* Not already running -> auto-spawn local llama-server if binary + GGUF exist! */
    const char *binPath = (serverBinOpt && serverBinOpt[0]) ? serverBinOpt : getenv("VELA_LLAMA_SERVER");
    if (!binPath || !binPath[0]) binPath = "/home/zero/.local/velaLlama/llama-server";

    const char *modPath = (modelPathOpt && modelPathOpt[0]) ? modelPathOpt : getenv("VELA_EMBED_MODEL");
    if (!modPath || !modPath[0]) modPath = "/mnt/hd1/velaModels/nomic-embed-text-v1.5.Q8_0.gguf";

    if (access(binPath, X_OK) != 0 || access(modPath, R_OK) != 0) {
        fprintf(stderr, "[FAIL] velaEmbed: no server at 127.0.0.1:%u and missing bin=%s or model=%s\n",
                port, binPath, modPath);
        return -1;
    }

    uint16_t spawnPort = useUrl ? port : pickFreeLoopbackPort();
    char libDir[512];
    const char *sl = strrchr(binPath, '/');
    if (sl && (size_t)(sl - binPath) < sizeof(libDir)) {
        memcpy(libDir, binPath, (size_t)(sl - binPath));
        libDir[sl - binPath] = '\0';
    } else {
        strcpy(libDir, ".");
    }

    char portStr[16], ldEnv[560];
    snprintf(portStr, sizeof(portStr), "%u", spawnPort);
    if (snprintf(ldEnv, sizeof(ldEnv), "LD_LIBRARY_PATH=%s", libDir) >= (int)sizeof(ldEnv)) return -1;
    char *childEnvp[] = { ldEnv, "PATH=/usr/bin:/bin", NULL };
    char *childArgv[] = {
        (char *)binPath,
        "-m", (char *)modPath,
        "-t", "4",
        "-c", "4096",
        "-b", "4096",
        "-ub", "4096",
        "--embeddings",
        "--pooling", "mean",
        "--host", "127.0.0.1",
        "--port", portStr,
        NULL
    };

    pid_t parentPid = getpid();
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        (void)prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() != parentPid) _exit(127);
        int devNull = open("/dev/null", O_RDWR);
        if (devNull >= 0) {
            dup2(devNull, STDIN_FILENO);
            dup2(devNull, STDOUT_FILENO);
            dup2(devNull, STDERR_FILENO);
            if (devNull > 2) close(devNull);
        }
        execve(binPath, childArgv, childEnvp);
        _exit(127);
    }

    out->port      = spawnPort;
    out->serverPid = pid;
    out->initialized = true;

    struct timespec ts = { .tv_sec = 0, .tv_nsec = 100000000L };
    for (int tries = 0; tries < 150; tries++) {
        int st = 0;
        if (waitpid(pid, &st, WNOHANG) == pid) {
            out->serverPid = -1;
            out->initialized = false;
            return -1;
        }
        if (probeHealth(spawnPort)) return 0;
        nanosleep(&ts, NULL);
    }
    velaEmbedClose(out);
    return -1;
}

void velaEmbedClose(VelaEmbedClient *c) {
    if (!c || !c->initialized) return;
    if (c->serverPid > 0) {
        kill(c->serverPid, SIGTERM);
        int st = 0;
        for (int i = 0; i < 30; i++) {
            if (waitpid(c->serverPid, &st, WNOHANG) == c->serverPid) { c->serverPid = -1; break; }
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 50000000L };
            nanosleep(&ts, NULL);
        }
        if (c->serverPid > 0) {
            kill(c->serverPid, SIGKILL);
            while (waitpid(c->serverPid, &st, 0) < 0 && errno == EINTR) {}
        }
    }
    memset(c, 0, sizeof(*c));
    c->serverPid = -1;
}

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} StrBuf;

static int sbAppend(StrBuf *sb, const char *s, size_t n) {
    if (sb->len + n + 1u > sb->cap) {
        size_t nc = sb->cap ? sb->cap * 2u : 4096u;
        while (nc < sb->len + n + 1u) nc *= 2u;
        char *nb = realloc(sb->data, nc);
        if (!nb) return -1;
        sb->data = nb;
        sb->cap  = nc;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return 0;
}

static int sbAppendJsonStr(StrBuf *sb, const char *s) {
    if (sbAppend(sb, "\"", 1) != 0) return -1;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char ch = *p;
        if (ch == '"')      { if (sbAppend(sb, "\\\"", 2) != 0) return -1; }
        else if (ch == '\\'){ if (sbAppend(sb, "\\\\", 2) != 0) return -1; }
        else if (ch == '\n'){ if (sbAppend(sb, "\\n", 2) != 0) return -1; }
        else if (ch == '\r'){ if (sbAppend(sb, "\\r", 2) != 0) return -1; }
        else if (ch == '\t'){ if (sbAppend(sb, "\\t", 2) != 0) return -1; }
        else if (ch < 0x20u || ch == 0x7Fu) { if (sbAppend(sb, " ", 1) != 0) return -1; }
        else { char c = (char)ch; if (sbAppend(sb, &c, 1) != 0) return -1; }
    }
    return sbAppend(sb, "\"", 1);
}

int velaEmbedBatch(VelaEmbedClient *c, const char *const *texts, uint32_t nTexts,
                   uint32_t expectedDim, float *outVecs) {
    if (!c || !c->initialized || !texts || nTexts == 0 || !outVecs || expectedDim == 0) return -1;

    StrBuf body = {0};
    if (sbAppend(&body, "{\"input\":[", 10) != 0) { free(body.data); return -1; }
    for (uint32_t i = 0; i < nTexts; i++) {
        if (i > 0 && sbAppend(&body, ",", 1) != 0) { free(body.data); return -1; }
        if (!texts[i] || sbAppendJsonStr(&body, texts[i]) != 0) { free(body.data); return -1; }
    }
    if (sbAppend(&body, "]}", 2) != 0) { free(body.data); return -1; }

    char hdr[256];
    int hlen = snprintf(hdr, sizeof(hdr),
        "POST /v1/embeddings HTTP/1.1\r\n"
        "Host: 127.0.0.1:%u\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        c->port, body.len);
    if (hlen <= 0 || hlen >= (int)sizeof(hdr)) { free(body.data); return -1; }

    size_t reqLen = (size_t)hlen + body.len;
    char *req = malloc(reqLen);
    if (!req) { free(body.data); return -1; }
    memcpy(req, hdr, (size_t)hlen);
    memcpy(req + hlen, body.data, body.len);
    free(body.data);

    size_t respLen = 0;
    char *resp = httpRequest(c->port, req, reqLen, &respLen);
    free(req);
    if (!resp) return -1;

    uint8_t *seen = calloc(nTexts, 1);
    if (!seen) { free(resp); return -1; }

    const char *p = resp;
    uint32_t found = 0;
    int rc = 0;

    while (found < nTexts) {
        const char *embKey = strstr(p, "\"embedding\"");
        if (!embKey) { rc = -1; break; }

        /* First parse the embedding float array, then check "index":N right after closing ']'. */
        uint32_t idx = found;

        const char *lb = strchr(embKey, '[');
        if (!lb) { rc = -1; break; }
        const char *q = lb + 1;
        /* Handle nested [[...]] if llama-server returns token array, else flat [...]. */
        while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
        if (*q == '[') q++;

        float tmpVec[VELA_MAX_DIM];
        if (expectedDim > VELA_MAX_DIM) { rc = -1; break; }
        double norm2 = 0.0;
        for (uint32_t d = 0; d < expectedDim; d++) {
            while (*q == ' ' || *q == ',' || *q == '\t' || *q == '\r' || *q == '\n') q++;
            char *end = NULL;
            float val = strtof(q, &end);
            if (!end || end == q || !isfinite(val)) { rc = -1; break; }
            tmpVec[d] = val;
            norm2 += (double)val * (double)val;
            q = end;
        }
        if (rc != 0) break;
        while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
        if (*q != ']') { rc = -1; break; }
        /* Check trailing "index":N before next '}' (OpenAI format puts index after embedding). */
        const char *objEnd = strchr(q, '}');
        const char *idxKey = strstr(q, "\"index\"");
        if (idxKey && objEnd && idxKey < objEnd) {
            const char *col = strchr(idxKey, ':');
            if (!col || col >= objEnd) { rc = -1; break; }
            errno = 0;
            char *end = NULL;
            unsigned long v = strtoul(col + 1, &end, 10);
            if (errno != 0 || !end || end == col + 1 || v >= nTexts) { rc = -1; break; }
            idx = (uint32_t)v;
        }
        if (idx >= nTexts || seen[idx]) { rc = -1; break; }
        if (norm2 > 1e-12) {
            float inv = (float)(1.0 / sqrt(norm2));
            for (uint32_t d = 0; d < expectedDim; d++) tmpVec[d] *= inv;
        }
        memcpy(outVecs + (size_t)idx * expectedDim, tmpVec, (size_t)expectedDim * sizeof(float));
        seen[idx] = 1;
        found++;
        p = q + 1;
    }

    free(seen);
    free(resp);
    return (rc == 0 && found == nTexts) ? 0 : -1;
}
