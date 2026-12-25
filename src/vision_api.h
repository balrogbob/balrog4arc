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

/* A module that also hears or speaks exports: const B4aSoundModule *b4a_sound(void); its functions take what open() of the vision part returned. */
#define B4A_SOUND_VERSION 1
typedef struct {
    int api;
    /* What the opened file can do: 1 = see, 2 = hear, 4 = speak, added up. */
    int (*can)(B4aVision *);
    /* How many rows a recording becomes. */
    int (*hear_rows)(B4aVision *, int samples);
    /* pcm: 16,000 samples a second, -1 to 1. out: hear_rows() rows. 0 = ok. */
    int (*hear)(B4aVision *, const float *pcm, int samples, float *out, char *err, int err_len);
    /* Speech, 80 ms at a time. start: temperature < 0 takes the file's own. step: hidden is the language model's state after its last norm, back the row it reads next
       in place of a token, pcm (room for 2,048 samples, 24,000 a second) the sound. over = 1: the speech has ended; then stop() gives the rest of the sound. */
    int (*start)(B4aVision *, double temperature, unsigned seed, char *err, int err_len);
    int (*step)(B4aVision *, const float *hidden, float *back, float *pcm, int *samples, int *over, char *err, int err_len);
    int (*stop)(B4aVision *, float *pcm, int *samples, char *err, int err_len);
    /* The sound of 80 ms whose codes are given (as many as the model has for a step). step() does this by itself. */
    int (*sound)(B4aVision *, const int *codes, float *pcm, int *samples, char *err, int err_len);
} B4aSoundModule;
