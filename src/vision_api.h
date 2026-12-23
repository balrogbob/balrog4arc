/* The boundary between the host program and a vision module (a DLL): turns an image into the rows a language model reads in place of tokens. */
#pragma once
#include <stdint.h>
#include "module_api.h"
#define B4A_VISION_VERSION 2

typedef struct B4aVision B4aVision;
typedef struct {
    int api;
    /* most: the most tokens one image may take. Its work space in VRAM is reserved here, the weights stay in system RAM. */
    B4aVision *(*open)(const char *mmproj, int most, char *err, int err_len);
    /* The length of one row, the size in pixels that one token covers along each side, the rows that follow after each line of the image (Hy4: 1), and the VRAM in use. */
    void (*about)(B4aVision *, int *row, int *cell, int *extra, uint64_t *vram);
    /* rgb: width x height pixels of 3 bytes, both sides a multiple of the cell. out: (width / cell + extra) * (height / cell) rows. 0 = ok. */
    int (*encode)(B4aVision *, const uint8_t *rgb, int width, int height, float *out, char *err, int err_len);
    void (*close)(B4aVision *);
} B4aVisionModule;

/* Every vision module exports: const B4aVisionModule *b4a_vision(void); */
