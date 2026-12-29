/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
#ifndef JANAS_LLM_EXPERT_HOT_H
#define JANAS_LLM_EXPERT_HOT_H

#if defined(_WIN64) && defined(__x86_64__)
#include <stddef.h>
#include <stdint.h>

struct janas_jns_matrix;
struct janas_expert_cache;

struct janas_hot_stats {
    uint64_t built, uses, dropped, refused;
};

/* Shared with the estimate. Never displace a complete raw placement. */
static inline uint64_t janas_ec_hot_limit(uint64_t budget, uint64_t raw_full)
{
    uint64_t cap = budget / 8;
    if (raw_full <= budget && cap > budget - raw_full)
        cap = budget - raw_full;
    return cap;
}

int janas_ec_hot_supported(void);
/* Once, on a fresh page cache. 0 keeps ordinary products. */
int janas_ec_hot_start(struct janas_expert_cache *c);
void janas_ec_hot_free(struct janas_expert_cache *c);

/* Under api_lock. Forget the copy before the raw slot gets a new identity.
   Give pages back for the next packet before any new reads are queued. */
void janas_ec_hot_forget(struct janas_expert_cache *c, int32_t slot);
void janas_ec_hot_prepare(struct janas_expert_cache *c, uint32_t layer,
                          const uint32_t *ids, size_t n);

/* Single-token hits ONLY, between begin and finish. The view and its
   pointers live through the current run. 0 keeps all arguments intact. */
int janas_ec_hot_apply(struct janas_expert_cache *c, uint32_t layer,
                       uint32_t expert, const uint8_t **base,
                       const struct janas_jns_matrix **mx);
void janas_ec_hot_stats(const struct janas_expert_cache *c,
                        struct janas_hot_stats *out);
#endif
#endif
