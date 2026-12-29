/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/* Windows reservation and page accounting for the raw expert cache. */
#if defined(_WIN64) && defined(__x86_64__)
#include "expert_pages.h"
#include "expert_cache_impl.h"
#include "jns_gguf.h"
#include "quant.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

int janas_ec_pages_usage(const struct janas_expert_cache *c,
                         struct janas_ec_page_usage *usage)
{
    if (!c || !c->pages)
        return 0;
    struct janas_expert_cache *m = (struct janas_expert_cache *)c;
    pthread_mutex_lock(&m->api_lock);
    const struct janas_ec_pages *p = c->pages;
    *usage = (struct janas_ec_page_usage){p->raw, p->hot, p->peak, p->limit,
                                          c->filled};
    pthread_mutex_unlock(&m->api_lock);
    return 1;
}

static int valid_layer(const struct janas_jns_layer *ly, uint32_t width)
{
    uint64_t slot = ly->slot_bytes;
    if (!slot || slot % JANAS_JNS_ALIGN || ly->level_bytes[0] != slot ||
        ly->level_bytes[1] != slot || ly->level_bytes[2] != slot ||
        ly->plane[0].type || ly->plane[0].bytes || ly->plane[1].type ||
        ly->plane[1].bytes)
        return 0;
    const struct janas_jns_matrix *gate = &ly->m[JANAS_JNS_GATE];
    const struct janas_jns_matrix *up = &ly->m[JANAS_JNS_UP];
    const struct janas_jns_matrix *down = &ly->m[JANAS_JNS_DOWN];
    if (gate->cols != width || up->cols != width || down->rows != width ||
        !gate->rows || up->rows != gate->rows || down->cols != gate->rows)
        return 0;
    uint64_t end = 0;
    for (int i = 0; i < 3; i++) {
        const struct janas_jns_matrix *m = &ly->m[i];
        if (m->type == JANAS_JNS_LAMQ || m->type > INT_MAX || !m->rows ||
            m->offset < end || m->offset > slot || m->bytes > slot - m->offset)
            return 0;
        size_t row = janas_qtype_row_bytes((int)m->type, m->cols);
        if (!row || m->bytes % m->rows || m->bytes / m->rows != row)
            return 0;
        end = m->offset + m->bytes;
    }
    return 1;
}

struct janas_ec_pages *janas_ec_pages_plan(const struct janas_jns *j,
                                           uint64_t budget, int dynamic,
                                           struct janas_ec_part *part,
                                           char *err, size_t err_len)
{
    SYSTEM_INFO sys;
    GetSystemInfo(&sys);
    if (sys.dwPageSize != JANAS_JNS_ALIGN || !j || !j->gg ||
        strncmp(j->h.arch, "qwen4exp", sizeof(j->h.arch)) || !j->layers ||
        !j->expert_offset || j->slot_grow || !j->h.d_model || !j->h.n_layer ||
        !j->h.n_expert || !j->h.n_expert_used ||
        j->h.n_expert_used > j->h.n_expert || j->h.n_expert_used > 256 ||
        janas_gg_parts(j->gg) < 1 || janas_gg_parts(j->gg) > 256) {
        snprintf(err, err_len,
                 "page cache requires an unmodified Qwen4-HC GGUF");
        return NULL;
    }

    uint64_t keys = (uint64_t)j->h.n_layer * j->h.n_expert;
    if (keys > INT32_MAX) {
        snprintf(err, err_len, "too many keys for the expert page cache");
        return NULL;
    }
    uint64_t min = UINT64_MAX, stride = 0, sum = 0;
    for (uint32_t l = 0; l < j->h.n_layer; l++) {
        const struct janas_jns_layer *ly = &j->layers[l];
        uint64_t size = ly->slot_bytes;
        if (!valid_layer(ly, j->h.d_model) || size > UINT64_MAX - sum) {
            snprintf(err, err_len, "invalid expert page geometry at layer %u",
                     l);
            return NULL;
        }
        if (size < min)
            min = size;
        if (size > stride)
            stride = size;
        sum += size;
    }
    if (stride > SIZE_MAX / keys) {
        snprintf(err, err_len, "expert page reservation is too large");
        return NULL;
    }
    if (!dynamic) {
        min = stride;
        sum = stride * j->h.n_layer;
    }
    if (budget / stride < j->h.n_expert_used) {
        snprintf(err, err_len,
                 "expert page budget cannot fit one routed packet");
        return NULL;
    }

    uint64_t n = budget / min;
    if (n > keys)
        n = keys;
    struct janas_ec_pages *p = calloc(1, sizeof(*p));
    if (p) {
        p->layer_bytes = malloc((size_t)j->h.n_layer * sizeof(*p->layer_bytes));
        p->slot_bytes = calloc((size_t)n, sizeof(*p->slot_bytes));
    }
    if (!p || !p->layer_bytes || !p->slot_bytes) {
        janas_ec_pages_free(p, NULL);
        snprintf(err, err_len, "cannot allocate expert page metadata");
        return NULL;
    }
    p->limit = budget;
    p->dynamic = !!dynamic;
    p->full_bytes = sum * j->h.n_expert;
    for (uint32_t l = 0; l < j->h.n_layer; l++)
        p->layer_bytes[l] = dynamic ? j->layers[l].slot_bytes : stride;

    *part = (struct janas_ec_part){
        .n_layer = j->h.n_layer,
        .n_cls = 1,
        .cls = {{.size = stride,
                 .keys = (size_t)keys,
                 .n = (size_t)n,
                 .layer_max = j->h.n_expert}},
    };
    return p;
}

uint8_t *janas_ec_pages_reserve(uint64_t bytes)
{
    return VirtualAlloc(NULL, (SIZE_T)bytes, MEM_RESERVE, PAGE_NOACCESS);
}

void janas_ec_pages_free(struct janas_ec_pages *p, uint8_t *arena)
{
    if (arena)
        VirtualFree(arena, 0, MEM_RELEASE);
    if (p) {
        free(p->layer_bytes);
        free(p->slot_bytes);
        free(p);
    }
}

int janas_ec_pages_resize(struct janas_ec_pages *p, uint8_t *addr, int32_t s,
                          uint64_t charge)
{
    uint64_t old = p->slot_bytes[s];
    if (charge > old) {
        uint64_t delta = charge - old;
        if (delta > p->limit - p->raw - p->hot ||
            !VirtualAlloc(addr + old, (SIZE_T)delta, MEM_COMMIT,
                          PAGE_READWRITE))
            return -1;
        p->raw += delta;
    } else if (old > charge) {
        uint64_t delta = old - charge;
        if (!VirtualFree(addr + charge, (SIZE_T)delta, MEM_DECOMMIT))
            return -1;
        p->raw -= delta;
    }
    p->slot_bytes[s] = charge;
    if (p->raw + p->hot > p->peak)
        p->peak = p->raw + p->hot;
    return 0;
}
#endif
