/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/* Internal Windows CPU budget. All amounts are bytes. */
#ifndef JANAS_LLM_WIN_BUDGET_H
#define JANAS_LLM_WIN_BUDGET_H
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN64) && defined(__x86_64__)
struct janas_jns;
struct janas_budget_memory {
    uint64_t total, ram, commit; /* physical capacity and current headrooms */
};
struct janas_budget_request {
    uint64_t reserve, cache; /* zero means automatic */
    uint32_t ctx, min_block;
    int kv_mode, full, dynamic, hot_iq;
};
struct janas_budget_model {
    uint64_t resident, table, skip; /* skip is the eligible PLE page span */
    uint64_t kv, qsa, attention, state, scratch, margin;
    uint64_t room, grouped, slot, keys, least;
    uint64_t page_indices; /* part of margin, pending at cache admission */
    int kv_mode;
};
struct janas_budget_result {
    uint64_t reserve, fixed, cache, used, slots, required;
    uint64_t ram_short, commit_short;
    int grouped, sparse, fits;
};
/* Read once, before model I/O. Both the API and the estimate carry these
   options through to the same budget calculation. */
const char *janas_budget_experts(int guarded, struct janas_budget_request *q);
const char *janas_budget_profile(int eco, int kv_mode);
/* A snapshot is an estimate, never a promise of future availability. */
int janas_budget_memory(struct janas_budget_memory *mem);
int janas_budget_model(const struct janas_jns *j,
                       const struct janas_budget_request *q,
                       struct janas_budget_model *m, char *err, size_t len);
int janas_budget_plan(const struct janas_budget_memory *mem,
                      const struct janas_budget_model *m,
                      const struct janas_budget_request *q, int sparse,
                      struct janas_budget_result *r, char *err, size_t len);
#endif
#endif
