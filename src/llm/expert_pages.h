/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
#ifndef JANAS_LLM_EXPERT_PAGES_H
#define JANAS_LLM_EXPERT_PAGES_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN64) && defined(__x86_64__)
struct janas_expert_cache;
struct janas_jns;
struct janas_pool;
struct janas_ec_part;

struct janas_ec_pages {
    uint64_t limit, raw, hot, peak;
    int dynamic;
    uint64_t full_bytes;
    uint64_t *layer_bytes; /* charge of an expert in each layer */
    uint64_t *slot_bytes;  /* currently committed prefix of each slot */
    int32_t free_head;
};

/* Snapshot between requests. A virtual slot is neither an occupied slot
   nor a charge against the cache limit. */
struct janas_ec_page_usage {
    uint64_t raw, hot, peak, limit;
    size_t occupied;
};
int janas_ec_pages_usage(const struct janas_expert_cache *c,
                         struct janas_ec_page_usage *usage);

/* The caller must enforce the Windows CPU memory guard before creation. */
struct janas_expert_cache *
janas_expert_cache_create_pages(const struct janas_jns *j, uint64_t budget,
                                int dynamic, struct janas_pool *io, char *err,
                                size_t err_len);

/* Under api_lock, after all current hits have been stamped. */
int janas_ec_pages_room(struct janas_expert_cache *c, uint64_t extra);
/* Charge of distinct, currently missing experts (a validated request). */
uint64_t janas_ec_pages_need(const struct janas_expert_cache *c, uint32_t layer,
                             const uint32_t *ids, size_t n);

/* Geometry and page operations used by the cache's slot lifecycle. */
struct janas_ec_pages *janas_ec_pages_plan(const struct janas_jns *j,
                                           uint64_t budget, int dynamic,
                                           struct janas_ec_part *part,
                                           char *err, size_t err_len);
uint8_t *janas_ec_pages_reserve(uint64_t bytes);
void janas_ec_pages_free(struct janas_ec_pages *p, uint8_t *arena);
int janas_ec_pages_resize(struct janas_ec_pages *p, uint8_t *addr, int32_t s,
                          uint64_t charge);
#endif
#endif
