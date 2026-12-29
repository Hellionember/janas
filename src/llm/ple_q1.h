/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
#ifndef JANAS_LLM_PLE_Q1_H
#define JANAS_LLM_PLE_Q1_H

#include "quant.h"

/* ggml Q1_0 is only accepted for this Qwen4-HC embedding table. */
enum {
    JANAS_PLE_Q1_TYPE = 41,
    JANAS_PLE_Q1_WIDTH = 128,
    JANAS_PLE_Q1_BYTES = 18
};
#define JANAS_PLE_Q1_TENSOR "per_layer_token_embd.weight"
#define JANAS_PLE_Q1_ARCH "qwen4exp"

/* Check every occurrence before any GGUF string is copied into a C string. */
struct janas_gguf;
int janas_ple_q1_arch_ok(const struct janas_gguf *g);

static inline void janas_ple_q1_decode(const uint8_t *row, float *out)
{
    uint16_t scale = (uint16_t)(row[0] | (uint16_t)row[1] << 8);
    float d = janas_fp16_to_fp32(scale);
    for (unsigned i = 0; i < JANAS_PLE_Q1_WIDTH; i++)
        out[i] = (row[2 + i / 8] & (1u << (i % 8))) ? d : -d;
}

#endif
