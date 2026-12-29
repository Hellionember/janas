/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
#ifndef JANAS_EXPERT_IQ_VIEW_H
#define JANAS_EXPERT_IQ_VIEW_H

#include <stddef.h>

#include "jns.h"

struct janas_iq_view {
    /* IQ2_T offsets use the prepared buffer. Other offsets use the raw slot. */
    struct janas_jns_matrix mx[3];
    uint64_t bytes; /* prepared buffer capacity, rounded to JANAS_JNS_ALIGN */
};

/* Returns 1 with a plan, or 0 to use the ordinary path. */
int janas_iq_view_plan(const struct janas_jns_layer *ly,
                       struct janas_iq_view *view);

/* raw must provide ly->slot_bytes readable bytes. dst must provide capacity
   writable bytes, aligned for IQ2_T blocks and separate from the metadata.
   Returns 0 on success or -1 before writing anything on invalid input. */
int janas_iq_view_pack(const struct janas_jns_layer *ly,
                       const struct janas_iq_view *view, const uint8_t *raw,
                       uint8_t *dst, size_t capacity);

#endif
