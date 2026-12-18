#ifndef VELA_EMBED_H
#define VELA_EMBED_H

#include <stdbool.h>
#include <stdint.h>
#include <sys/types.h>

typedef struct {
    uint16_t port;
    pid_t    serverPid;
    bool     initialized;
} VelaEmbedClient;

/* Connect to a local loopback llama-server (--embeddings) at urlOpt (default http://127.0.0.1:8099).
   If not running and modelPathOpt + serverBinOpt are provided (or default zero paths exist),
   spawns an ephemeral local llama-server child process automatically and cleans it up on close. */
int  velaEmbedOpen(const char *urlOpt, const char *modelPathOpt,
                   const char *serverBinOpt, VelaEmbedClient *out);
void velaEmbedClose(VelaEmbedClient *c);

/* Embed nTexts strings (e.g. prefixed with "search_document: " or "search_query: ")
   into L2-normalized float32 vectors [nTexts x expectedDim]. */
int  velaEmbedBatch(VelaEmbedClient *c, const char *const *texts, uint32_t nTexts,
                    uint32_t expectedDim, float *outVecs);

#endif
