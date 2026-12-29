/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
#ifndef JANAS_LLM_EXPERT_CACHE_LAYOUT_H
#define JANAS_LLM_EXPERT_CACHE_LAYOUT_H

#include "expert_cache.h"

/* Exact slot bytes, or zero for incompatible geometry. The caller checks
   CPU-only operation, MTP, and IQ_FAST options. */
uint64_t janas_ec_full_room(const struct janas_jns *j, uint32_t n_layer,
                            uint32_t n_main, int level);

struct janas_ec_layout;
/* 1 with a complete layout, 0 to use the standard layout instead. */
int janas_ec_layout_full(const struct janas_jns *j, uint32_t n_layer,
                         uint32_t n_main, int level, uint64_t budget,
                         struct janas_ec_layout *o);

/* used_full, when supplied, reports the layout created. */
struct janas_expert_cache *
janas_expert_cache_create_full(const struct janas_jns *j, uint32_t n_layer,
                               uint32_t n_main, uint64_t budget_bytes,
                               int level, struct janas_pool *io, char *err,
                               size_t err_len, int *used_full);

#endif
