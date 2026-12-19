#ifndef VELA_EMBED_H
#define VELA_EMBED_H

#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/types.h>

typedef struct {
    uint16_t port;
    pid_t    serverPid;
    bool     initialized;
    volatile sig_atomic_t *cancelFlag;
} VelaEmbedClient;

/* Connect to local loopback llama-server (--embeddings) at urlOpt (default 127.0.0.1:8099),
   or auto-spawn ephemeral llama-server in its own PGID.
   Returns 0 on success, -2 if cancelled by *cancelFlagOpt, -1 on error. */
int  velaEmbedOpen(const char *urlOpt, const char *modelPathOpt,
                   const char *serverBinOpt, VelaEmbedClient *out);
int  velaEmbedOpenEx(const char *urlOpt, const char *modelPathOpt,
                     const char *serverBinOpt,
                     volatile sig_atomic_t *cancelFlagOpt,
                     VelaEmbedClient *out);
void velaEmbedSetCancelFlag(VelaEmbedClient *c, volatile sig_atomic_t *cancelFlag);
void velaEmbedClose(VelaEmbedClient *c);

/* Compute 32-byte model identity fingerprint for an open client (queries GET /v1/models
   or /props, falling back to hashing a 1-string canary embedding if server is minimal).
   Returns 0 on success, -2 if cancelled, -1 on error. */
int  velaEmbedFingerprint(VelaEmbedClient *c, uint32_t expectedDim, uint8_t outHash[32]);

/* Embed nTexts strings into L2-normalized float32 vectors [nTexts x expectedDim].
   Returns 0 on success, -2 if aborted by *cancelFlag, or -1 on error. */
int  velaEmbedBatch(VelaEmbedClient *c, const char *const *texts, uint32_t nTexts,
                    uint32_t expectedDim, float *outVecs);

#endif
