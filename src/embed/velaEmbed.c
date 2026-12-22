#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "velaEmbed.h"
#include "velaShaNi.h"
#include "velaTypes.h"

#include <arpa/inet.h>
#include <endian.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <locale.h>
#include <math.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

enum {
    maxBody       = 64 * 1024 * 1024,
    maxHeaders    = 64 * 1024,
    maxLine       = 8192,
    ioBlock       = 16384,
    probeMs       = 2000,
    startupMs     = 30000,
    batchMs       = 120000,
    pollSliceMs   = 50,
    maxJsonDepth  = 32
};

typedef volatile sig_atomic_t CancelFlag;

typedef struct {
    char   *data;
    size_t  len;
    size_t  cap;
} Buffer;

typedef struct {
    int         fd;
    int64_t     deadline;
    CancelFlag *cf;
    size_t      pos;
    size_t      len;
    char        data[ioBlock];
} HttpIo;

typedef struct {
    bool   hasLength;
    bool   chunked;
    size_t length;
} Framing;

static bool isCancelled(CancelFlag *cf) {
    return cf && *cf != 0;
}

static int64_t monoMs(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return -1;
    if (ts.tv_sec < 0 || (uint64_t)ts.tv_sec > (uint64_t)INT64_MAX / 1000u)
        return -1;
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000L;
}

static int64_t makeDeadline(int timeoutMs, int64_t outer) {
    int64_t now = monoMs();
    if (now < 0 || timeoutMs <= 0 || now > INT64_MAX - timeoutMs)
        return -1;
    int64_t end = now + timeoutMs;
    if (outer > 0 && end > outer) end = outer;
    return end;
}

static int timeLeft(int64_t deadline) {
    int64_t now = monoMs();
    if (now < 0 || now >= deadline) return 0;
    int64_t left = deadline - now;
    return left > pollSliceMs ? pollSliceMs : (int)left;
}

static int checkIo(const HttpIo *io) {
    if (isCancelled(io->cf)) return -2;
    return timeLeft(io->deadline) > 0 ? 0 : -1;
}

static int waitFd(HttpIo *io, short events) {
    for (;;) {
        if (isCancelled(io->cf)) return -2;
        int ms = timeLeft(io->deadline);
        if (ms <= 0) return -1;

        struct pollfd pfd = {
            .fd = io->fd,
            .events = events
        };

        int rc = poll(&pfd, 1, ms);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (rc == 0) continue;
        if (isCancelled(io->cf)) return -2;
        if (pfd.revents & POLLNVAL) return -1;
        if (pfd.revents & (events | POLLERR | POLLHUP)) return 0;
    }
}

static int appendBuf(Buffer *b, const void *src, size_t n) {
    if (b->len > maxBody || n > (size_t)maxBody - b->len)
        return -1;

    size_t need = b->len + n + 1u;
    if (need > b->cap) {
        size_t cap = b->cap ? b->cap : 4096u;
        while (cap < need) {
            if (cap > ((size_t)maxBody + 1u) / 2u) {
                cap = (size_t)maxBody + 1u;
                break;
            }
            cap *= 2u;
        }

        char *p = realloc(b->data, cap);
        if (!p) return -1;
        b->data = p;
        b->cap = cap;
    }

    if (n != 0) memcpy(b->data + b->len, src, n);
    b->len += n;
    b->data[b->len] = '\0';
    return 0;
}

static int hexDigit(unsigned char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a') + 10;
    if (c >= 'A' && c <= 'F') return (int)(c - 'A') + 10;
    return -1;
}

static bool decimalDigit(unsigned char c) {
    return c >= '0' && c <= '9';
}

static int parseLoopbackUrl(const char *url, uint16_t *outPort) {
    if (!url || !*url) {
        *outPort = 8099;
        return 0;
    }

    const char *p = url;
    if (strncmp(p, "http://", 7) == 0) p += 7;

    if (strncmp(p, "127.0.0.1:", 10) == 0) p += 10;
    else if (strncmp(p, "localhost:", 10) == 0) p += 10;
    else return -1;

    if (!decimalDigit((unsigned char)*p)) return -1;

    uint32_t port = 0;
    while (decimalDigit((unsigned char)*p)) {
        uint32_t d = (uint32_t)(*p++ - '0');
        if (port > (65535u - d) / 10u) return -1;
        port = port * 10u + d;
    }

    if (*p == '/') p++;
    if (*p || port == 0) return -1;

    *outPort = (uint16_t)port;
    return 0;
}

static int connectLoopback(HttpIo *io, uint16_t port) {
    int rc = checkIo(io);
    if (rc != 0) return rc;

    io->fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (io->fd < 0) return -1;

    struct sockaddr_in addr = {
        .sin_family = AF_INET,
        .sin_port = htons(port),
        .sin_addr = { .s_addr = htonl(INADDR_LOOPBACK) }
    };

    if (connect(io->fd, (struct sockaddr *)&addr, sizeof(addr)) == 0)
        return checkIo(io);

    if (errno != EINPROGRESS && errno != EALREADY && errno != EINTR)
        return -1;

    for (;;) {
        rc = waitFd(io, POLLOUT);
        if (rc != 0) return rc;

        int err = 0;
        socklen_t len = sizeof(err);
        if (getsockopt(io->fd, SOL_SOCKET, SO_ERROR, &err, &len) < 0) {
            if (errno == EINTR) continue;
            return -1;
        }

        if (len != sizeof(err)) return -1;
        if (err == EINPROGRESS || err == EALREADY) continue;
        if (err != 0) return -1;
        return checkIo(io);
    }
}

static int sendAll(HttpIo *io, const void *data, size_t len) {
    const unsigned char *p = data;

    while (len != 0) {
        int rc = waitFd(io, POLLOUT);
        if (rc != 0) return rc;

        ssize_t n = send(io->fd, p, len, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
                continue;
            return -1;
        }
        if (n == 0) return -1;

        p += (size_t)n;
        len -= (size_t)n;
    }

    return checkIo(io);
}

/* Returns 1 for buffered data, 0 for EOF, or a negative error. */
static int fillIo(HttpIo *io) {
    if (io->pos < io->len) return 1;

    for (;;) {
        int rc = waitFd(io, POLLIN);
        if (rc != 0) return rc;

        ssize_t n = recv(io->fd, io->data, sizeof(io->data), 0);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
                continue;
            return -1;
        }
        if (n == 0) return 0;

        io->pos = 0;
        io->len = (size_t)n;
        return 1;
    }
}

static int readByte(HttpIo *io, unsigned char *out) {
    int rc = fillIo(io);
    if (rc <= 0) return rc < 0 ? rc : -1;
    *out = (unsigned char)io->data[io->pos++];
    return 0;
}

static int readHttpLine(HttpIo *io, char line[maxLine + 1],
                        size_t *budget) {
    size_t n = 0;

    for (;;) {
        unsigned char c;
        int rc = readByte(io, &c);
        if (rc != 0) return rc;

        if (*budget == 0) return -1;
        (*budget)--;

        if (c == '\r') {
            rc = readByte(io, &c);
            if (rc != 0) return rc;
            if (*budget == 0 || c != '\n') return -1;
            (*budget)--;
            line[n] = '\0';
            return 0;
        }

        if (c == '\n' || c == 0x7fu || (c < 0x20u && c != '\t'))
            return -1;
        if (n >= maxLine) return -1;
        line[n++] = (char)c;
    }
}

static bool tokenChar(unsigned char c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        decimalDigit(c))
        return true;
    return c != 0 && strchr("!#$%&'*+-.^_`|~", (int)c) != NULL;
}

static const char *skipOws(const char *p) {
    while (*p == ' ' || *p == '\t') p++;
    return p;
}

static int parseLength(const char *p, size_t *out) {
    if (!decimalDigit((unsigned char)*p)) return -1;

    size_t n = 0;
    while (decimalDigit((unsigned char)*p)) {
        size_t d = (size_t)(*p++ - '0');
        if (n > ((size_t)maxBody - d) / 10u) return -1;
        n = n * 10u + d;
    }

    if (*p) return -1;
    *out = n;
    return 0;
}

static int parseField(char *line, Framing *fr, bool trailer) {
    char *p = line;
    while (tokenChar((unsigned char)*p)) p++;
    if (p == line || *p != ':') return -1;
    *p++ = '\0';

    const char *value = skipOws(p);
    char *end = p + strlen(p);
    while (end > value && (end[-1] == ' ' || end[-1] == '\t'))
        *--end = '\0';

    if (strcasecmp(line, "Content-Length") == 0) {
        size_t n;
        if (trailer || fr->chunked || parseLength(value, &n) != 0)
            return -1;
        if (fr->hasLength && fr->length != n) return -1;
        fr->hasLength = true;
        fr->length = n;
    } else if (strcasecmp(line, "Transfer-Encoding") == 0) {
        if (trailer || fr->hasLength || fr->chunked ||
            strcasecmp(value, "chunked") != 0)
            return -1;
        fr->chunked = true;
    } else if (trailer &&
               (strcasecmp(line, "Host") == 0 ||
                strcasecmp(line, "Connection") == 0 ||
                strcasecmp(line, "Trailer") == 0 ||
                strcasecmp(line, "Upgrade") == 0 ||
                strcasecmp(line, "Content-Encoding") == 0 ||
                strcasecmp(line, "Content-Type") == 0 ||
                strcasecmp(line, "Content-Range") == 0)) {
        return -1;
    }

    return 0;
}

static int readHeaders(HttpIo *io, Framing *fr) {
    char line[maxLine + 1];
    size_t budget = maxHeaders;

    int rc = readHttpLine(io, line, &budget);
    if (rc != 0) return rc;

    size_t n = strlen(line);
    if (n < 12u || strncmp(line, "HTTP/1.", 7) != 0 ||
        (line[7] != '0' && line[7] != '1') ||
        memcmp(line + 8, " 200", 4) != 0 ||
        (n > 12u && line[12] != ' '))
        return -1;

    bool http11 = line[7] == '1';

    for (;;) {
        rc = readHttpLine(io, line, &budget);
        if (rc != 0) return rc;
        if (!line[0]) break;
        if (parseField(line, fr, false) != 0) return -1;
    }

    if (fr->chunked && !http11) return -1;
    return checkIo(io);
}

static int readExactBody(HttpIo *io, Buffer *body, size_t n) {
    if (n > (size_t)maxBody - body->len) return -1;

    while (n != 0) {
        int rc = checkIo(io);
        if (rc != 0) return rc;

        rc = fillIo(io);
        if (rc <= 0) return rc < 0 ? rc : -1;

        size_t take = io->len - io->pos;
        if (take > n) take = n;
        if (appendBuf(body, io->data + io->pos, take) != 0)
            return -1;

        io->pos += take;
        n -= take;
    }

    return 0;
}

/* Reject bytes already received past the message boundary.
   Never wait for EOF on a framed response. */
static int endMessage(HttpIo *io) {
    if (io->pos != io->len) return -1;

    for (;;) {
        int rc = checkIo(io);
        if (rc != 0) return rc;

        unsigned char extra;
        ssize_t n = recv(io->fd, &extra, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n > 0) return -1;
        if (n == 0) return 0;
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
        return -1;
    }
}

static int parseChunkSize(const char *line, size_t *out) {
    const char *p = line;
    size_t n = 0;
    int d = hexDigit((unsigned char)*p);
    if (d < 0) return -1;

    while ((d = hexDigit((unsigned char)*p)) >= 0) {
        if (n > ((size_t)maxBody - (size_t)d) / 16u) return -1;
        n = n * 16u + (size_t)d;
        p++;
    }

    while (*p) {
        p = skipOws(p);
        if (*p != ';') return -1;
        p = skipOws(p + 1);

        if (!tokenChar((unsigned char)*p)) return -1;
        while (tokenChar((unsigned char)*p)) p++;

        const char *next = skipOws(p);
        if (*next != '=') {
            p = next;
            continue;
        }

        p = skipOws(next + 1);
        if (*p == '"') {
            p++;
            while (*p && *p != '"') {
                unsigned char c = (unsigned char)*p++;
                if (c == '\\') {
                    if (!*p) return -1;
                    c = (unsigned char)*p++;
                }
                if ((c < 0x20u && c != '\t') || c == 0x7fu)
                    return -1;
            }
            if (*p != '"') return -1;
            p++;
        } else {
            if (!tokenChar((unsigned char)*p)) return -1;
            while (tokenChar((unsigned char)*p)) p++;
        }
    }

    *out = n;
    return 0;
}

static int readChunked(HttpIo *io, Buffer *body, Framing *fr) {
    char line[maxLine + 1];

    for (;;) {
        int rc = checkIo(io);
        if (rc != 0) return rc;

        size_t budget = maxLine + 2u;
        rc = readHttpLine(io, line, &budget);
        if (rc != 0) return rc;

        size_t n;
        if (parseChunkSize(line, &n) != 0) return -1;
        if (n == 0) break;

        rc = readExactBody(io, body, n);
        if (rc != 0) return rc;

        unsigned char cr, lf;
        rc = readByte(io, &cr);
        if (rc != 0) return rc;
        rc = readByte(io, &lf);
        if (rc != 0) return rc;
        if (cr != '\r' || lf != '\n') return -1;
    }

    size_t budget = maxHeaders;
    for (;;) {
        int rc = readHttpLine(io, line, &budget);
        if (rc != 0) return rc;
        if (!line[0]) break;
        if (parseField(line, fr, true) != 0) return -1;
    }

    return endMessage(io);
}

static int readResponse(HttpIo *io, Buffer *body) {
    Framing fr = {0};
    int rc = readHeaders(io, &fr);
    if (rc != 0) return rc;

    if (fr.chunked) return readChunked(io, body, &fr);

    if (fr.hasLength) {
        rc = readExactBody(io, body, fr.length);
        if (rc != 0) return rc;
        return endMessage(io);
    }

    for (;;) {
        rc = checkIo(io);
        if (rc != 0) return rc;

        rc = fillIo(io);
        if (rc < 0) return rc;
        if (rc == 0) return 0;

        size_t n = io->len - io->pos;
        if (appendBuf(body, io->data + io->pos, n) != 0)
            return -1;
        io->pos = io->len;
    }
}

/* GET when payload is NULL, POST otherwise. */
static int httpRequest(uint16_t port, const char *path,
                       const Buffer *payload, int timeoutMs,
                       int64_t outerDeadline, CancelFlag *cf,
                       Buffer *response) {
    *response = (Buffer){0};
    if (isCancelled(cf)) return -2;
    if (port == 0 || !path) return -1;

    HttpIo io = {
        .fd = -1,
        .deadline = makeDeadline(timeoutMs, outerDeadline),
        .cf = cf
    };
    if (io.deadline < 0) return -1;

    char header[384];
    int n;

    if (payload) {
        n = snprintf(header, sizeof(header),
            "POST %s HTTP/1.1\r\n"
            "Host: 127.0.0.1:%u\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n",
            path, (unsigned)port, payload->len);
    } else {
        n = snprintf(header, sizeof(header),
            "GET %s HTTP/1.1\r\n"
            "Host: 127.0.0.1:%u\r\n"
            "Connection: close\r\n\r\n",
            path, (unsigned)port);
    }

    if (n <= 0 || (size_t)n >= sizeof(header)) return -1;

    int rc = connectLoopback(&io, port);
    if (rc == 0) rc = sendAll(&io, header, (size_t)n);
    if (rc == 0 && payload)
        rc = sendAll(&io, payload->data, payload->len);
    if (rc == 0) rc = readResponse(&io, response);

    if (io.fd >= 0) close(io.fd);

    if (rc == 0 && !response->data)
        rc = appendBuf(response, "", 0);

    if (isCancelled(cf)) rc = -2;
    if (rc != 0) {
        free(response->data);
        *response = (Buffer){0};
    }
    return rc;
}

/* Validate one non-ASCII UTF-8 sequence without reading past NUL. */
static unsigned utf8Width(const unsigned char *p) {
    unsigned n;
    if (p[0] >= 0xc2u && p[0] <= 0xdfu) n = 2;
    else if (p[0] >= 0xe0u && p[0] <= 0xefu) n = 3;
    else if (p[0] >= 0xf0u && p[0] <= 0xf4u) n = 4;
    else return 0;

    for (unsigned i = 1; i < n; i++) {
        if ((p[i] & 0xc0u) != 0x80u) return 0;
    }

    if ((p[0] == 0xe0u && p[1] < 0xa0u) ||
        (p[0] == 0xedu && p[1] >= 0xa0u) ||
        (p[0] == 0xf0u && p[1] < 0x90u) ||
        (p[0] == 0xf4u && p[1] >= 0x90u))
        return 0;
    return n;
}

static int appendJsonString(Buffer *b, const char *s, CancelFlag *cf) {
    static const char hex[] = "0123456789abcdef";

    if (!s || appendBuf(b, "\"", 1) != 0) return -1;

    const unsigned char *p = (const unsigned char *)s;
    size_t checked = 0;

    while (*p) {
        if (checked >= 4096u) {
            if (isCancelled(cf)) return -2;
            checked = 0;
        }

        unsigned char c = *p;
        if (c == '"' || c == '\\') {
            char esc[2] = { '\\', (char)c };
            if (appendBuf(b, esc, sizeof(esc)) != 0) return -1;
            p++;
            checked++;
        } else if (c < 0x20u || c == 0x7fu) {
            char esc[6] = { '\\', 'u', '0', '0', hex[c >> 4], hex[c & 15u] };
            if (appendBuf(b, esc, sizeof(esc)) != 0) return -1;
            p++;
            checked++;
        } else if (c >= 0x80u) {
            unsigned n = utf8Width(p);
            if (!n) {
                static const unsigned char repl[3] = { 0xefu, 0xbfu, 0xbdu };
                if (appendBuf(b, repl, sizeof(repl)) != 0) return -1;
                p++;
                checked++;
            } else {
                if (appendBuf(b, p, n) != 0) return -1;
                p += n;
                checked += n;
            }
        } else {
            const unsigned char *start = p;
            while (*p >= 0x20u && *p < 0x7fu &&
                   *p != '"' && *p != '\\' &&
                   (size_t)(p - start) < 4096u)
                p++;

            size_t n = (size_t)(p - start);
            if (appendBuf(b, start, n) != 0) return -1;
            checked += n;
        }
    }

    return appendBuf(b, "\"", 1);
}

typedef struct {
    const char *p;
    CancelFlag *cf;
    int64_t     deadline;
    locale_t    loc;
    uint32_t    count;
    uint32_t    dim;
    uint32_t    rows;
    float      *vecs;
    uint8_t    *seen;
    bool        failed;
} Json;

static bool jsonLive(Json *j) {
    if (j->failed || isCancelled(j->cf) ||
        (j->deadline > 0 && timeLeft(j->deadline) == 0)) {
        j->failed = true;
        return false;
    }
    return true;
}

static void jsonSpace(Json *j) {
    size_t n = 0;
    while (*j->p == ' ' || *j->p == '\t' ||
           *j->p == '\r' || *j->p == '\n') {
        j->p++;
        if (++n == 4096u) {
            if (!jsonLive(j)) return;
            n = 0;
        }
    }
}

static bool jsonTake(Json *j, char c) {
    jsonSpace(j);
    if (j->failed || *j->p != c) return false;
    j->p++;
    return true;
}

static bool jsonHex4(Json *j, uint32_t *out) {
    uint32_t value = 0;
    for (unsigned i = 0; i < 4; i++) {
        int d = hexDigit((unsigned char)*j->p);
        if (d < 0) return false;
        value = value * 16u + (uint32_t)d;
        j->p++;
    }
    *out = value;
    return true;
}

/* Capture short ASCII keys while validating the entire JSON string. */
static bool jsonString(Json *j, char *out, size_t cap) {
    if (!jsonTake(j, '"')) return false;

    size_t n = 0;
    size_t checked = 0;
    bool capture = out && cap > 0;

    while (*j->p && *j->p != '"') {
        if (++checked >= 4096u) {
            if (!jsonLive(j)) return false;
            checked = 0;
        }

        uint32_t c = (unsigned char)*j->p++;
        if (c < 0x20u) return false;

        if (c == '\\') {
            unsigned char esc = (unsigned char)*j->p;
            if (!esc) return false;
            j->p++;

            switch (esc) {
                case '"': case '\\': case '/': c = esc; break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                case 'u':
                    if (!jsonHex4(j, &c)) return false;
                    if (c >= 0xd800u && c <= 0xdbffu) {
                        if (j->p[0] != '\\' || j->p[1] != 'u')
                            return false;
                        j->p += 2;
                        uint32_t low;
                        if (!jsonHex4(j, &low) ||
                            low < 0xdc00u || low > 0xdfffu)
                            return false;
                        c = 0x10000u + ((c - 0xd800u) << 10) +
                            (low - 0xdc00u);
                    } else if (c >= 0xdc00u && c <= 0xdfffu) {
                        return false;
                    }
                    break;
                default:
                    return false;
            }
        } else if (c >= 0x80u) {
            unsigned width = utf8Width((const unsigned char *)j->p - 1);
            if (!width) return false;
            j->p += width - 1u;
        }

        if (capture) {
            if (c == 0 || c > 0x7fu || n + 1u >= cap)
                capture = false;
            else
                out[n++] = (char)c;
        }
    }

    if (*j->p != '"') return false;
    j->p++;

    if (out && cap) out[capture ? n : 0] = '\0';
    return true;
}

static bool jsonNumber(Json *j, float *out) {
    jsonSpace(j);
    if (j->failed) return false;

    const char *start = j->p;
    const char *p = start;

    if (*p == '-') p++;
    if (*p == '0') {
        p++;
        if (decimalDigit((unsigned char)*p)) return false;
    } else {
        if (*p < '1' || *p > '9') return false;
        do {
            p++;
            if (p - start > 128) return false;
        } while (decimalDigit((unsigned char)*p));
    }

    if (*p == '.') {
        p++;
        if (!decimalDigit((unsigned char)*p)) return false;
        do {
            p++;
            if (p - start > 128) return false;
        } while (decimalDigit((unsigned char)*p));
    }

    if (*p == 'e' || *p == 'E') {
        p++;
        if (*p == '+' || *p == '-') p++;
        if (!decimalDigit((unsigned char)*p)) return false;
        do {
            p++;
            if (p - start > 128) return false;
        } while (decimalDigit((unsigned char)*p));
    }

    if (out) {
        char *end = NULL;
        errno = 0;
        float v = strtof_l(start, &end, j->loc);
        if (errno != 0 || end != p || !isfinite(v)) return false;
        *out = v;
    }

    j->p = p;
    return true;
}

static bool jsonIndex(Json *j, uint32_t *out) {
    jsonSpace(j);
    if (j->failed || !decimalDigit((unsigned char)*j->p)) return false;

    const char *start = j->p;
    uint32_t v = 0;

    while (decimalDigit((unsigned char)*j->p)) {
        uint32_t d = (uint32_t)(*j->p++ - '0');
        if (v > (UINT32_MAX - d) / 10u) return false;
        v = v * 10u + d;
    }

    if ((j->p - start > 1 && start[0] == '0') || v >= j->count)
        return false;

    *out = v;
    return true;
}

static bool jsonSkip(Json *j, unsigned depth) {
    if (depth > maxJsonDepth || !jsonLive(j)) return false;
    jsonSpace(j);
    if (j->failed) return false;

    if (*j->p == '"') return jsonString(j, NULL, 0);

    if (jsonTake(j, '{')) {
        if (jsonTake(j, '}')) return true;
        do {
            if (!jsonString(j, NULL, 0) || !jsonTake(j, ':') ||
                !jsonSkip(j, depth + 1u))
                return false;
        } while (jsonTake(j, ','));
        return jsonTake(j, '}');
    }

    if (jsonTake(j, '[')) {
        if (jsonTake(j, ']')) return true;
        do {
            if (!jsonSkip(j, depth + 1u)) return false;
        } while (jsonTake(j, ','));
        return jsonTake(j, ']');
    }

    if (strncmp(j->p, "true", 4) == 0) {
        j->p += 4;
        return true;
    }
    if (strncmp(j->p, "false", 5) == 0) {
        j->p += 5;
        return true;
    }
    if (strncmp(j->p, "null", 4) == 0) {
        j->p += 4;
        return true;
    }

    return jsonNumber(j, NULL);
}

static bool jsonHealth(Json *j) {
    if (!jsonTake(j, '{') || jsonTake(j, '}')) return false;

    bool found = false;
    do {
        char key[24];
        if (!jsonLive(j) || !jsonString(j, key, sizeof(key)) ||
            !jsonTake(j, ':'))
            return false;

        if (strcmp(key, "status") == 0) {
            char value[16];
            if (found || !jsonString(j, value, sizeof(value)) ||
                strcmp(value, "ok") != 0)
                return false;
            found = true;
        } else if (!jsonSkip(j, 1)) {
            return false;
        }
    } while (jsonTake(j, ','));

    if (!jsonTake(j, '}')) return false;
    jsonSpace(j);
    return found && !*j->p && jsonLive(j);
}

static bool jsonVector(Json *j, float *row) {
    if (!jsonTake(j, '[')) return false;
    bool nested = jsonTake(j, '[');

    double norm2 = 0.0;
    for (uint32_t d = 0; d < j->dim; d++) {
        if ((d & 63u) == 0 && !jsonLive(j)) return false;
        if (d && !jsonTake(j, ',')) return false;
        if (!jsonNumber(j, &row[d])) return false;
        norm2 += (double)row[d] * (double)row[d];
    }

    if (!jsonTake(j, ']') || (nested && !jsonTake(j, ']')))
        return false;
    if (!isfinite(norm2) || norm2 <= 1e-12) return false;

    double inv = 1.0 / sqrt(norm2);
    if (!isfinite(inv)) return false;

    for (uint32_t d = 0; d < j->dim; d++) {
        row[d] = (float)((double)row[d] * inv);
        if (!isfinite(row[d])) return false;
    }

    return true;
}

static bool jsonRows(Json *j);

static bool jsonRecord(Json *j, bool root) {
    if (!jsonLive(j) || !jsonTake(j, '{') || jsonTake(j, '}'))
        return false;

    float row[VELA_MAX_DIM];
    uint32_t idx = j->rows;
    bool hasIndex = false;
    bool hasVector = false;
    bool hasData = false;

    do {
        char key[24];
        if (!jsonLive(j) || !jsonString(j, key, sizeof(key)) ||
            !jsonTake(j, ':'))
            return false;

        if (strcmp(key, "embedding") == 0) {
            if (hasVector || hasData || j->rows >= j->count ||
                !jsonVector(j, row))
                return false;
            hasVector = true;
        } else if (strcmp(key, "index") == 0) {
            if (hasIndex || hasData || !jsonIndex(j, &idx))
                return false;
            hasIndex = true;
        } else if (root && strcmp(key, "data") == 0) {
            if (hasData || hasVector || hasIndex || !jsonRows(j))
                return false;
            hasData = true;
        } else if (!jsonSkip(j, 1)) {
            return false;
        }
    } while (jsonTake(j, ','));

    if (!jsonTake(j, '}')) return false;
    if (hasData) return true;

    if (!hasVector || idx >= j->count || j->seen[idx] ||
        j->rows >= j->count)
        return false;

    memcpy(j->vecs + (size_t)idx * j->dim, row,
           (size_t)j->dim * sizeof(float));
    j->seen[idx] = 1;
    j->rows++;
    return true;
}

static bool jsonRows(Json *j) {
    if (!jsonTake(j, '[') || jsonTake(j, ']')) return false;
    do {
        if (j->rows >= j->count || !jsonRecord(j, false))
            return false;
    } while (jsonTake(j, ','));
    return jsonTake(j, ']');
}

static int parseEmbeddings(const Buffer *body, uint32_t count,
                           uint32_t dim, float *out, CancelFlag *cf) {
    if (!body->data || body->len == 0 ||
        memchr(body->data, '\0', body->len))
        return -1;

    uint64_t elements = (uint64_t)count * dim;
    if (elements > SIZE_MAX / sizeof(float) ||
        elements > body->len / 2u)
        return -1;

    Json j = {
        .p = body->data,
        .cf = cf,
        .count = count,
        .dim = dim
    };

    j.loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    if (!j.loc) return -1;

    size_t bytes = (size_t)elements * sizeof(float);
    j.vecs = malloc(bytes);
    j.seen = calloc(count, sizeof(*j.seen));

    int rc = -1;

    if (j.vecs && j.seen) {
        jsonSpace(&j);
        bool ok = *j.p == '[' ? jsonRows(&j) : jsonRecord(&j, true);
        jsonSpace(&j);

        if (ok && !*j.p && !j.failed && j.rows == count &&
            !isCancelled(cf)) {
            memcpy(out, j.vecs, bytes);
            rc = 0;
        }
    }

    free(j.seen);
    free(j.vecs);
    freelocale(j.loc);
    return isCancelled(cf) ? -2 : rc;
}

static int probeHealth(uint16_t port, CancelFlag *cf, int64_t outer) {
    int64_t deadline = makeDeadline(probeMs, outer);
    if (deadline < 0) return -1;

    Buffer body = {0};
    int rc = httpRequest(port, "/health", NULL, probeMs,
                         deadline, cf, &body);
    if (rc != 0) return rc;

    Json j = {
        .p = body.data,
        .cf = cf,
        .deadline = deadline
    };

    bool ok = body.len != 0 &&
              !memchr(body.data, '\0', body.len) &&
              jsonHealth(&j);

    free(body.data);
    return isCancelled(cf) ? -2 : (ok ? 0 : -1);
}

static int pickFreeLoopbackPort(uint16_t *out) {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;

    struct sockaddr_in addr = {
        .sin_family = AF_INET,
        .sin_addr = { .s_addr = htonl(INADDR_LOOPBACK) },
        .sin_port = 0
    };

    int rc = -1;
    socklen_t len = sizeof(addr);

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0 &&
        getsockname(fd, (struct sockaddr *)&addr, &len) == 0 &&
        len == sizeof(addr) && addr.sin_family == AF_INET) {
        uint16_t port = ntohs(addr.sin_port);
        if (port != 0) {
            *out = port;
            rc = 0;
        }
    }

    close(fd);
    return rc;
}

/* Keep an exited leader waitable until its entire PGID is stopped. */
static int leaderExited(pid_t pid) {
    siginfo_t info;
    for (;;) {
        memset(&info, 0, sizeof(info));
        if (waitid(P_PID, (id_t)pid, &info,
                   WEXITED | WNOHANG | WNOWAIT) == 0)
            return info.si_pid == pid ? 1 : 0;
        if (errno != EINTR) return -1;
    }
}

static void stopServer(VelaEmbedClient *c, bool immediate) {
    pid_t pgid = c->serverPid;

    if (pgid > 1) {
        int state = leaderExited(pgid);

        if (state >= 0) {
            if (kill(-pgid, SIGTERM) < 0 && errno == ESRCH)
                (void)kill(pgid, SIGTERM);

            int64_t end = makeDeadline(1500, 0);

            while (!immediate && state == 0 &&
                   !isCancelled(c->cancelFlag)) {
                int ms = timeLeft(end);
                if (ms <= 0) break;

                int pr = poll(NULL, 0, ms);
                if (pr < 0 && errno != EINTR) break;
                state = leaderExited(pgid);
            }

            /* An exited leader can still have live descendants. */
            (void)kill(-pgid, SIGKILL);

            if (state == 0) (void)kill(pgid, SIGKILL);

            int status;
            while (waitpid(pgid, &status, 0) < 0 && errno == EINTR) {
            }
        } else if (errno == ECHILD) {
            /* A caller's SIGCHLD policy may already have reaped it. */
            (void)kill(-pgid, SIGKILL);
        } else {
            (void)kill(-pgid, SIGKILL);
            (void)kill(pgid, SIGKILL);
            int status;
            while (waitpid(pgid, &status, 0) < 0 && errno == EINTR) {
            }
        }
    }

    *c = (VelaEmbedClient){ .serverPid = -1 };
}

void velaEmbedClose(VelaEmbedClient *c) {
    if (!c) return;
    if (!c->initialized) {
        *c = (VelaEmbedClient){ .serverPid = -1 };
        return;
    }
    stopServer(c, false);
}

void velaEmbedSetCancelFlag(VelaEmbedClient *c, CancelFlag *cancelFlag) {
    if (c) c->cancelFlag = cancelFlag;
}

static void execServer(const char *bin, char *const argv[],
                       char *const envp[], pid_t parent) {
    if (setpgid(0, 0) != 0) _exit(127);
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0) _exit(127);
    if (getppid() != parent) _exit(127);

    struct sigaction sa = {0};
    sa.sa_handler = SIG_DFL;
    if (sigemptyset(&sa.sa_mask) != 0 ||
        sigaction(SIGINT, &sa, NULL) != 0 ||
        sigaction(SIGTERM, &sa, NULL) != 0 ||
        sigaction(SIGPIPE, &sa, NULL) != 0 ||
        sigaction(SIGCHLD, &sa, NULL) != 0)
        _exit(127);

    sigset_t empty;
    if (sigemptyset(&empty) != 0 ||
        sigprocmask(SIG_SETMASK, &empty, NULL) != 0)
        _exit(127);

    int nullFd = open("/dev/null", O_RDWR);
    if (nullFd < 0) _exit(127);

    for (int fd = 0; fd <= 2; fd++) {
        if (dup2(nullFd, fd) < 0) _exit(127);
    }

    if (close_range(3u, UINT_MAX, 0) != 0) _exit(127);

    execve(bin, argv, envp);
    _exit(127);
}

static const char *pathBaseName(const char *p) {
    if (!p) return "";
    const char *sl = strrchr(p, '/');
    return sl ? sl + 1 : p;
}

static bool jsonExtractFirstModelId(Json *j, char *out, size_t cap, unsigned depth) {
    if (depth > maxJsonDepth || !jsonLive(j)) return false;
    jsonSpace(j);
    if (j->failed) return false;

    if (jsonTake(j, '{')) {
        if (jsonTake(j, '}')) return false;
        do {
            char key[24];
            if (!jsonLive(j) || !jsonString(j, key, sizeof(key)) || !jsonTake(j, ':'))
                return false;
            jsonSpace(j);
            if (j->failed) return false;
            if (strcmp(key, "id") == 0 && *j->p == '"') {
                if (jsonString(j, out, cap) && out[0] != '\0') return true;
                return false;
            }
            if (strcmp(key, "data") == 0) {
                if (jsonExtractFirstModelId(j, out, cap, depth + 1u)) return true;
                if (j->failed) return false;
            } else if (!jsonSkip(j, depth + 1u)) {
                return false;
            }
        } while (jsonTake(j, ','));
        (void)jsonTake(j, '}');
        return false;
    }

    if (jsonTake(j, '[')) {
        if (jsonTake(j, ']')) return false;
        do {
            if (jsonExtractFirstModelId(j, out, cap, depth + 1u)) return true;
            if (j->failed) return false;
        } while (jsonTake(j, ','));
        (void)jsonTake(j, ']');
        return false;
    }

    (void)jsonSkip(j, depth + 1u);
    return false;
}

static int verifyLiveServerModel(uint16_t port, const char *requestedModel,
                                 CancelFlag *cf, int64_t deadline) {
    Buffer body = {0};
    int rc = httpRequest(port, "/v1/models", NULL, probeMs, deadline, cf, &body);
    if (rc == -2 || isCancelled(cf)) {
        free(body.data);
        return -2;
    }
    if (rc != 0 || body.len == 0 || memchr(body.data, '\0', body.len)) {
        free(body.data);
        fprintf(stderr,
                "[FAIL] server on port %u did not report /v1/models id for --model %s\n",
                (unsigned)port, pathBaseName(requestedModel));
        return -1;
    }

    char servedId[512] = {0};
    Json j = { .p = body.data, .cf = cf, .deadline = deadline };
    bool gotId = jsonExtractFirstModelId(&j, servedId, sizeof(servedId), 0);
    free(body.data);
    if (isCancelled(cf)) return -2;

    if (!gotId || strcmp(pathBaseName(servedId), pathBaseName(requestedModel)) != 0) {
        fprintf(stderr, "[FAIL] server on port %u serves %s, not --model %s\n",
                (unsigned)port, gotId ? pathBaseName(servedId) : "<unknown>",
                pathBaseName(requestedModel));
        return -1;
    }
    return 0;
}

int velaEmbedOpenEx(const char *urlOpt, const char *modelPathOpt,
                    const char *serverBinOpt, CancelFlag *cancelFlagOpt,
                    VelaEmbedClient *out) {
    if (!out) return -1;

    *out = (VelaEmbedClient){
        .serverPid = -1,
        .cancelFlag = cancelFlagOpt
    };

    if (isCancelled(cancelFlagOpt)) return -2;

    int64_t deadline = makeDeadline(startupMs, 0);
    if (deadline < 0) return -1;

    const char *url = urlOpt && *urlOpt ? urlOpt : getenv("VELA_EMBED_URL");
    uint16_t port;

    if (parseLoopbackUrl(url, &port) != 0) return -1;

    int rc = probeHealth(port, cancelFlagOpt, deadline);
    if (rc == -2 || isCancelled(cancelFlagOpt)) return -2;

    if (rc == 0 && timeLeft(deadline) > 0) {
        if (modelPathOpt && *modelPathOpt) {
            int mrc = verifyLiveServerModel(port, modelPathOpt, cancelFlagOpt, deadline);
            if (mrc != 0) return mrc;
        }
        out->port = port;
        out->initialized = true;
        return 0;
    }

    if (timeLeft(deadline) == 0) return -1;

    /* Refuse silent local spawn when the caller explicitly pinned an embed URL (S-H6). */
    if (url && *url) {
        fprintf(stderr,
                "[FAIL] velaEmbed: explicit --embed-url / VELA_EMBED_URL server on port %u is unreachable\n",
                (unsigned)port);
        return -1;
    }

    const char *bin = serverBinOpt && *serverBinOpt
        ? serverBinOpt : getenv("VELA_LLAMA_SERVER");
    if (!bin || !*bin) bin = "/home/zero/.local/velaLlama/llama-server";

    const char *model = modelPathOpt && *modelPathOpt
        ? modelPathOpt : getenv("VELA_EMBED_MODEL");
    static const char *const kNvmeModel =
        "/home/zero/.local/share/velaUma/models/nomic-embed-text-v1.5.Q8_0.gguf";
    static const char *const kHddModel =
        "/mnt/hd1/velaModels/nomic-embed-text-v1.5.Q8_0.gguf";
    if (!model || !*model) {
        struct stat mst;
        model = (lstat(kNvmeModel, &mst) == 0 && S_ISREG(mst.st_mode) && access(kNvmeModel, R_OK) == 0)
            ? kNvmeModel : kHddModel;
    }

    char binPath[PATH_MAX];
    struct stat st;
    if (!realpath(bin, binPath) ||
        stat(binPath, &st) != 0 || !S_ISREG(st.st_mode) ||
        access(binPath, X_OK) != 0 || access(model, R_OK) != 0) {
        if (isCancelled(cancelFlagOpt)) return -2;
        fprintf(stderr,
                "[FAIL] velaEmbed: no healthy loopback server and missing server or model\n");
        return -1;
    }

    uint16_t spawnPort = port;
    if ((!url || !*url) && pickFreeLoopbackPort(&spawnPort) != 0)
        return isCancelled(cancelFlagOpt) ? -2 : -1;

    const char *slash = strrchr(binPath, '/');
    if (!slash) return -1;

    size_t dirLen = slash == binPath ? 1u : (size_t)(slash - binPath);
    if (dirLen >= PATH_MAX ||
        memchr(binPath, ':', dirLen) ||
        memchr(binPath, ';', dirLen))
        return -1;

    char portStr[16];
    char ldEnv[PATH_MAX + 32];
    char homeEnv[PATH_MAX + 16];
    char nglStr[16];
    uint32_t nglVal = 0;

    const char *nglEnv = getenv("VELA_LLAMA_NGL");
    if (nglEnv && *nglEnv) {
        const char *np = nglEnv;
        if (!decimalDigit((unsigned char)*np)) {
            fprintf(stderr, "[FAIL] velaEmbed: invalid VELA_LLAMA_NGL\n");
            return -1;
        }
        while (decimalDigit((unsigned char)*np)) {
            uint32_t d = (uint32_t)(*np++ - '0');
            if (nglVal > (999u - d) / 10u) {
                fprintf(stderr, "[FAIL] velaEmbed: VELA_LLAMA_NGL out of range (0..999)\n");
                return -1;
            }
            nglVal = nglVal * 10u + d;
        }
        if (*np) {
            fprintf(stderr, "[FAIL] velaEmbed: invalid VELA_LLAMA_NGL\n");
            return -1;
        }
    }
    int nn = snprintf(nglStr, sizeof(nglStr), "%u", (unsigned)nglVal);
    if (nn <= 0 || (size_t)nn >= sizeof(nglStr)) return -1;
    bool useNgl = (nglVal > 0u);

    int n = snprintf(portStr, sizeof(portStr), "%u", (unsigned)spawnPort);
    if (n <= 0 || (size_t)n >= sizeof(portStr)) return -1;

    n = snprintf(ldEnv, sizeof(ldEnv), "LD_LIBRARY_PATH=%.*s",
                 (int)dirLen, binPath);
    if (n <= 0 || (size_t)n >= sizeof(ldEnv)) return -1;

    char *childEnv[8];
    size_t envN = 0;
    childEnv[envN++] = ldEnv;
    childEnv[envN++] = "PATH=/usr/bin:/bin";
    if (useNgl) {
        const char *home = getenv("HOME");
        if (home && home[0] == '/') {
            int hn = snprintf(homeEnv, sizeof(homeEnv), "HOME=%s", home);
            if (hn > 0 && (size_t)hn < sizeof(homeEnv)) {
                childEnv[envN++] = homeEnv;
            }
        }
    }
    if (envN >= sizeof(childEnv) / sizeof(childEnv[0])) return -1;
    childEnv[envN] = NULL;

    char *childArgv[24];
    size_t argN = 0;
    childArgv[argN++] = binPath;
    childArgv[argN++] = "-m";
    childArgv[argN++] = (char *)model;
    childArgv[argN++] = "-t";
    childArgv[argN++] = "4";
    childArgv[argN++] = "-c";
    childArgv[argN++] = "4096";
    childArgv[argN++] = "-b";
    childArgv[argN++] = "4096";
    childArgv[argN++] = "-ub";
    childArgv[argN++] = "4096";
    childArgv[argN++] = "-np";
    childArgv[argN++] = "1";
    childArgv[argN++] = "-ngl";
    childArgv[argN++] = nglStr;
    childArgv[argN++] = "--embeddings";
    childArgv[argN++] = "--pooling";
    childArgv[argN++] = "mean";
    childArgv[argN++] = "--host";
    childArgv[argN++] = "127.0.0.1";
    childArgv[argN++] = "--port";
    childArgv[argN++] = portStr;
    if (argN >= sizeof(childArgv) / sizeof(childArgv[0])) return -1;
    childArgv[argN] = NULL;

    if (isCancelled(cancelFlagOpt)) return -2;
    if (timeLeft(deadline) == 0) return -1;

    pid_t parent = getpid();
    pid_t pid = fork();
    if (pid < 0) return isCancelled(cancelFlagOpt) ? -2 : -1;
    if (pid == 0) {
        execServer(binPath, childArgv, childEnv, parent);
        _exit(127);
    }

    out->port = spawnPort;
    out->serverPid = pid;
    out->initialized = true;

    if (setpgid(pid, pid) != 0 && errno != EACCES && errno != ESRCH) {
        stopServer(out, true);
        return isCancelled(cancelFlagOpt) ? -2 : -1;
    }

    for (;;) {
        if (isCancelled(cancelFlagOpt)) {
            velaEmbedClose(out);
            return -2;
        }

        if (timeLeft(deadline) == 0) break;

        int state = leaderExited(pid);
        if (state != 0) break;

        rc = probeHealth(spawnPort, cancelFlagOpt, deadline);

        if (rc == -2 || isCancelled(cancelFlagOpt)) {
            velaEmbedClose(out);
            return -2;
        }

        if (timeLeft(deadline) == 0) break;

        state = leaderExited(pid);
        if (state != 0) break;

        if (rc == 0) return 0;

        int ms = timeLeft(deadline);
        if (ms <= 0) break;
        if (poll(NULL, 0, ms) < 0 && errno != EINTR) break;
    }

    stopServer(out, true);
    return isCancelled(cancelFlagOpt) ? -2 : -1;
}

int velaEmbedOpen(const char *urlOpt, const char *modelPathOpt,
                  const char *serverBinOpt, VelaEmbedClient *out) {
    return velaEmbedOpenEx(urlOpt, modelPathOpt, serverBinOpt, NULL, out);
}

int velaEmbedBatch(VelaEmbedClient *c, const char *const *texts,
                   uint32_t nTexts, uint32_t expectedDim, float *outVecs) {
    if (!c || !c->initialized || !c->port || !texts || !outVecs ||
        !nTexts || !expectedDim || expectedDim > VELA_MAX_DIM)
        return -1;

    CancelFlag *cf = c->cancelFlag;
    if (isCancelled(cf)) return -2;

    uint64_t elements = (uint64_t)nTexts * expectedDim;
    if (elements > SIZE_MAX / sizeof(float) ||
        elements > (uint64_t)maxBody / 2u ||
        nTexts > (uint32_t)maxBody / 3u)
        return -1;

    Buffer request = {0};
    Buffer response = {0};
    int rc = -1;

    static const char prefix[] = "{\"input\":[";
    if (appendBuf(&request, prefix, sizeof(prefix) - 1u) != 0)
        goto cleanup;

    for (uint32_t i = 0; i < nTexts; i++) {
        if (isCancelled(cf)) {
            rc = -2;
            goto cleanup;
        }
        if (!texts[i]) goto cleanup;
        if (i && appendBuf(&request, ",", 1) != 0) goto cleanup;

        int sr = appendJsonString(&request, texts[i], cf);
        if (sr != 0) {
            rc = sr;
            goto cleanup;
        }
    }

    if (appendBuf(&request, "]}", 2) != 0) goto cleanup;

    rc = httpRequest(c->port, "/v1/embeddings", &request,
                     batchMs, 0, cf, &response);

    free(request.data);
    request.data = NULL;

    if (rc == 0)
        rc = parseEmbeddings(&response, nTexts, expectedDim, outVecs, cf);

cleanup:
    free(request.data);
    free(response.data);
    return isCancelled(cf) ? -2 : rc;
}

static int fingerprintHash(const char *domain, uint32_t dim,
                           const void *data, size_t len,
                           CancelFlag *cf, uint8_t outHash[32]) {
    Sha256Ctx ctx;
    uint32_t leDim = htole32(dim);
    const unsigned char *p = data;

    sha256Init(&ctx, true);
    sha256Update(&ctx, domain, strlen(domain) + 1u);
    sha256Update(&ctx, &leDim, sizeof(leDim));

    while (len != 0) {
        if (isCancelled(cf)) return -2;
        size_t n = len > 65536u ? 65536u : len;
        sha256Update(&ctx, p, n);
        p += n;
        len -= n;
    }

    uint8_t digest[VELA_HASH_BYTES];
    if (sha256Final(&ctx, digest) != 0) return -1;
    if (isCancelled(cf)) return -2;

    memcpy(outHash, digest, sizeof(digest));
    return 0;
}

static int fingerprintLocalFile(const char *path, uint32_t expectedDim,
                                CancelFlag *cf, uint8_t outHash[32]) {
    char realMod[PATH_MAX];
    if (!path || !*path || !realpath(path, realMod)) return -1;

    int fd = open(realMod, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        return -1;
    }

    uint8_t *ioBuf = malloc(1024u * 1024u);
    if (!ioBuf) { close(fd); return -1; }

    Sha256Ctx fCtx;
    sha256Init(&fCtx, true);
    int rc = 0;
    for (;;) {
        if (isCancelled(cf)) { rc = -2; break; }
        ssize_t r = read(fd, ioBuf, 1024u * 1024u);
        if (r < 0) { if (errno == EINTR) continue; rc = -1; break; }
        if (r == 0) break;
        sha256Update(&fCtx, ioBuf, (size_t)r);
    }
    free(ioBuf);
    close(fd);
    if (rc != 0) return rc;

    uint8_t fileDigest[VELA_HASH_BYTES];
    if (sha256Final(&fCtx, fileDigest) != 0) return -1;
    return fingerprintHash("VEMB_GGUF_V2", expectedDim,
                           fileDigest, sizeof(fileDigest), cf, outHash);
}

int velaEmbedFingerprint(VelaEmbedClient *c, uint32_t expectedDim,
                         uint8_t outHash[32]) {
    if (!c || !c->initialized || !c->port || !outHash ||
        expectedDim == 0 || expectedDim > VELA_MAX_DIM)
        return -1;

    CancelFlag *cf = c->cancelFlag;
    if (isCancelled(cf)) return -2;

    Buffer body = {0};
    int rc = httpRequest(c->port, "/v1/models", NULL, probeMs, 0, cf, &body);
    if (rc == -2 || isCancelled(cf)) {
        free(body.data);
        return -2;
    }
    if (rc == 0 && body.len != 0 && !memchr(body.data, '\0', body.len)) {
        char servedId[PATH_MAX] = {0};
        Json j = { .p = body.data, .cf = cf, .deadline = makeDeadline(probeMs, 0) };
        bool gotId = jsonExtractFirstModelId(&j, servedId, sizeof(servedId), 0);
        free(body.data);
        if (isCancelled(cf)) return -2;
        if (gotId && servedId[0] != '\0') {
            int frc = fingerprintLocalFile(servedId, expectedDim, cf, outHash);
            if (frc == 0 || frc == -2) return frc;
            return fingerprintHash("VEMB_MODEL_ID_V2", expectedDim,
                                   servedId, strlen(servedId), cf, outHash);
        }
    } else {
        free(body.data);
    }

    const char *const canary[] = {
        "search_document: vela_model_fingerprint_v2"
    };

    float vec[VELA_MAX_DIM];
    rc = velaEmbedBatch(c, canary, 1, expectedDim, vec);
    if (rc != 0) return rc;

    uint32_t quant[VELA_MAX_DIM];
    for (uint32_t i = 0; i < expectedDim; i++) {
        if (isCancelled(cf)) return -2;
        if (!isfinite(vec[i]) || fabsf(vec[i]) > 1.00001f)
            return -1;

        int32_t q = (int32_t)llround((double)vec[i] * 10000.0);
        quant[i] = htole32((uint32_t)q);
    }

    return fingerprintHash("VEMB_CANARY_V1", expectedDim,
                           quant, (size_t)expectedDim * sizeof(quant[0]),
                           cf, outHash);
}
