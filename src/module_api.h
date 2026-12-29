/* The boundary between the host program and a model module (a DLL). Plain C, so neither side sees the other's SYCL. */
#pragma once
#include <stdint.h>
#ifdef _WIN32
#define B4A_EXPORT __declspec(dllexport)
#else
#define B4A_EXPORT __attribute__((visibility("default")))
#endif
#define B4A_API_VERSION 11

typedef struct { int api; const char *name, *arch, *signature; int vocab; } B4aInfo;
typedef struct {
    int context;             /* tokens of context to reserve */
    double vram_limit_gib;   /* 0 = everything that is safe */
    double reserve_gib;      /* VRAM left for the desktop; default 1 */
    const char *profile;     /* expert usage counts, or NULL */
    int kv_in_vram;          /* tokens of KV cache kept in VRAM, the rest in system RAM; 0 = all */
    double rope_scale;       /* YaRN factor for positions past the trained context; 0 = only as needed */
    const char *kv;          /* KV cache format: int8, int8/int4, int4, tq4, tq4/tq3, tq3, tq3/tq2 or tq2 */
    int fixed_experts;       /* 1 = leave unused cache empty instead of keeping experts in it until the context needs it */
    const char *mtp;         /* GGUF with the MTP draft layer or a DFlash2 drafter, or NULL */
    int batch;               /* tokens per pass when reading a prompt: a multiple of 32 up to 2048, or 0 to read 4 at a time */
    double vram_try_gib;     /* VRAM use that worked last time: the first try, to save the steps down to it; 0 = none */
} B4aOptions;
typedef struct B4aEngine B4aEngine;
typedef struct B4aMark B4aMark; /* a checkpoint */
typedef struct { int pos, context, resident, experts, experts_in_ram, lodging, mark_mib; double vram_gib, runtime_gib, dense_gib, experts_gib, free_gib;
    double expert_uses, expert_uses_ram, experts_copied; /* expert runs since loading, those from system RAM, experts copied from RAM */
    double experts_cpu; /* of those from system RAM, runs that the CPU computed; a module that does not say leaves it as it was */ } B4aStatus;

typedef struct {
    B4aInfo (*info)(void);
    /* On failure returns NULL and writes a message. refused = 1 when it would not fit safely. */
    B4aEngine *(*open)(const char *gguf, const B4aOptions *, char *err, int err_len, int *refused);
    /* Feeds n tokens. next: the most likely next token. logits: NULL, or vocab floats for the last token. 0 = ok. */
    int (*eval)(B4aEngine *, const int *tokens, int n, int *next, float *logits, char *err, int err_len);
    void (*reset)(B4aEngine *);
    /* Continues at `position` with `cached` tokens in the KV cache; added rows are blank. For long-context tests. */
    int (*seek)(B4aEngine *, int cached, int position, char *err, int err_len);
    /* Feeds one token and guesses up to `size` (1 to 15) more. out: the n (1 to size + 1) tokens that really follow, by greedy choice.
       All but the last are then in the context. Fewer are guessed where the model cannot check that many. Without a drafter, or when the context is nearly full, n is 1. */
    int (*draft)(B4aEngine *, int token, int size, int *out, int *n, char *err, int err_len);
    /* Saves the conversation to a file, or restores it. next: the most likely next token. */
    int (*session)(B4aEngine *, const char *path, int save, int *next, char *err, int err_len);
    int (*save_profile)(B4aEngine *, const char *path);
    /* Runs one token kernel by kernel and prints each layer's output, for comparison with llama.cpp. */
    int (*trace)(B4aEngine *, int token, char *err, int err_len);
    const char *(*stats)(B4aEngine *);
    void (*close)(B4aEngine *);

    /* For a server. read: feeds n prompt tokens (a multiple of 32, up to the batch size) and makes no prediction. */
    int (*read)(B4aEngine *, const int *tokens, int n, char *err, int err_len);
    /* draft in two steps, for sampling. t[0] = token, t[1..n] = the guesses; logits: vocab floats after each of t[0..n], valid until the next call.
       accept then keeps the first `keep` (1 to n + 1) of them. size 0 = no guesses. */
    int (*propose)(B4aEngine *, int token, int size, int *t, int *n, const float **logits, char *err, int err_len);
    int (*accept)(B4aEngine *, int keep, char *err, int err_len);
    /* A checkpoint of the conversation, in system RAM. rewind goes back to it; it stays usable until tokens before it are replaced, or reset. */
    /* whole = 1 keeps the KV cache in it too (bytes() says how much that takes), so that it is always usable. */
    B4aMark *(*mark)(B4aEngine *, int whole, char *err, int err_len);
    uint64_t (*bytes)(B4aEngine *);
    int (*rewind)(B4aEngine *, B4aMark *, char *err, int err_len);
    void (*unmark)(B4aMark *);
    void (*status)(B4aEngine *, B4aStatus *);
    /* For keeping checkpoints in files. pack: the checkpoint as a small header and its data, both valid until unmark.
       unpack: a checkpoint from such a header, with room for `size` bytes of data that the caller then fills in (where: *data).
       NULL when the header does not fit this engine. The caller makes sure that model, cache format and context are the same. */
    void (*pack)(B4aMark *, const void **head, uint64_t *head_size, const void **data, uint64_t *size);
    B4aMark *(*unpack)(B4aEngine *, const void *head, uint64_t head_size, void **data, uint64_t size, char *err, int err_len);
    /* For images: like read (n a multiple of 32), or up to 4 tokens, without a prediction. A token below 0 stands for row -1 - token of `rows`,
       which is used in place of its embedding. at: each token's three positions (time, row, column). then: the position of the token after them. */
    int (*feed)(B4aEngine *, const int *tokens, int n, const float *rows, const int *at, int then, char *err, int err_len);
} B4aModule;

/* Every module exports: const B4aModule *b4a_module(void); */
