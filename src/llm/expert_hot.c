/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/* A CPU-only cache of disposable IQ2_T products' operands. The GGUF
   backing slot stays intact. Only hits from the current request may
   obtain a view and no displacement can touch an active view. */
#if defined(_WIN64) && defined(__x86_64__)
#include "expert_hot.h"
#include "expert_cache_impl.h"
#include "expert_iq_view.h"
#include "quant.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#define NONE JANAS_EC_NONE
#define HOT_HITS 16

struct candidate {
    uint8_t *copy;
    uint64_t bytes, last;
    int32_t prev, next;
    unsigned hits;
};

struct janas_ec_hot {
    struct janas_iq_view *views;
    struct candidate *slot;
    uint64_t cap;
    int32_t head, tail;
    int blocked;
    struct janas_hot_stats stats;
};

_Static_assert(sizeof(struct candidate) <= 64, "update budget per expert");
_Static_assert(sizeof(struct janas_iq_view) <= 128, "update budget per layer");

int janas_ec_hot_supported(void)
{
    /* Match the active Janas dispatch. JANAS_KERNELS=avx2 can override
       hardware capability even on an AVX-VNNI CPU. */
    const char *name = janas_q4k_kernel_name();
    return name && (!strcmp(name, "avx-vnni") ||
                    !strcmp(name, "avx-vnni (512-bit tiles)"));
}

int janas_ec_hot_start(struct janas_expert_cache *c)
{
    if (!c || !c->pages || c->pages->prepared || c->filled || c->outstanding ||
        !janas_ec_hot_supported())
        return 0;
    struct janas_ec_pages *p = c->pages;
    struct janas_ec_hot *h = calloc(1, sizeof(*h));
    if (!h)
        return 0;
    h->cap = janas_ec_hot_limit(p->limit, p->full_bytes);
    h->head = h->tail = NONE;

    h->views = calloc(c->n_layer, sizeof(*h->views));
    int any = 0;
    if (h->views)
        for (uint32_t l = 0; l < c->n_layer; l++) {
            /* The page cache validates room for a full routed packet.
               A view must coexist with every raw slot of that packet. */
            uint64_t packet = p->layer_bytes[l] * c->j->h.n_expert_used;
            struct janas_iq_view v;
            if (janas_iq_view_plan(&c->j->layers[l], &v) && v.bytes <= h->cap &&
                v.bytes <= p->limit - packet) {
                h->views[l] = v;
                any = 1;
            }
        }
    if (!any || !(h->slot = calloc(c->n_slots, sizeof(*h->slot)))) {
        free(h->views);
        free(h);
        return 0;
    }
    p->prepared = h;
    return 1;
}

static void detach(struct janas_ec_hot *h, int32_t i)
{
    struct candidate *s = &h->slot[i];
    if (s->prev != NONE)
        h->slot[s->prev].next = s->next;
    else
        h->head = s->next;
    if (s->next != NONE)
        h->slot[s->next].prev = s->prev;
    else
        h->tail = s->prev;
}

static void prepend(struct janas_ec_hot *h, int32_t i)
{
    h->slot[i].prev = NONE;
    h->slot[i].next = h->head;
    if (h->head != NONE)
        h->slot[h->head].prev = i;
    else
        h->tail = i;
    h->head = i;
}

void janas_ec_hot_forget(struct janas_expert_cache *c, int32_t i)
{
    struct janas_ec_pages *p = c->pages;
    struct janas_ec_hot *h = p->prepared;
    struct candidate *s = &h->slot[i];
    if (s->copy) {
        if (!VirtualFree(s->copy, 0, MEM_RELEASE)) {
            /* No further use, including after this slot changes identity.
               Keep the failed allocation charged until teardown. */
            h->blocked = 1;
            return;
        }
        p->hot -= s->bytes;
        detach(h, i);
        h->stats.dropped++;
    }
    *s = (struct candidate){0};
}

/* Hits have been stamped. Neither reads nor consumers for this packet have
   started yet, so any prepared copy can be retired to fit the raw data. */
void janas_ec_hot_prepare(struct janas_expert_cache *c, uint32_t layer,
                          const uint32_t *ids, size_t n)
{
    struct janas_ec_pages *p = c->pages;
    struct janas_ec_hot *h = p->prepared;

    if (!p->hot || h->blocked)
        return;
    uint64_t need = janas_ec_pages_need(c, layer, ids, n);
    if (!need)
        return;
    while (h->tail != NONE && !h->blocked && need > p->limit - p->raw - p->hot)
        janas_ec_hot_forget(c, h->tail);
}

/* Do not rotate a full set of genuinely hot views on every request.
   A cold tail may be replaced after 16 passes worth of layer requests. */
static int make_room(struct janas_expert_cache *c, uint64_t bytes)
{
    struct janas_ec_pages *p = c->pages;
    struct janas_ec_hot *h = p->prepared;
    /* A copy may replace an idle copy, never a raw slot. A full raw
       working set stays intact even if all its keys are frequent. */
    uint64_t available = p->limit - p->raw;
    if (available > h->cap)
        available = h->cap;
    if (bytes > available)
        return 0;
    while (bytes > available - p->hot) {
        int32_t i = h->tail;
        if (i == NONE || c->stamp[i] == c->request ||
            c->request - h->slot[i].last <= (uint64_t)c->n_layer * 16)
            return 0;
        janas_ec_hot_forget(c, i);
        if (h->blocked)
            return 0;
    }
    return 1;
}

int janas_ec_hot_apply(struct janas_expert_cache *c, uint32_t layer,
                       uint32_t expert, const uint8_t **base,
                       const struct janas_jns_matrix **mx)
{
    if (!c || !c->pages || !c->pages->prepared || !c->outstanding || c->lost ||
        layer != c->cur_layer || layer >= c->n_layer ||
        expert >= c->j->h.n_expert)
        return 0;
    struct janas_ec_pages *p = c->pages;
    struct janas_ec_hot *h = p->prepared;
    const struct janas_iq_view *v = &h->views[layer];
    if (!v->bytes || h->blocked)
        return 0;
    const struct janas_jns_layer *ly = &c->j->layers[layer];
    size_t key = (size_t)layer * c->j->h.n_expert + expert;
    int32_t i = c->where[key];
    if (i == NONE || c->stamp[i] != c->request || *mx != ly->m ||
        base[0] != c->arena + (size_t)i * c->slot_bytes || base[1] != base[0] ||
        base[2] != base[0])
        return 0;

    /* begin stamps misses too. Even an accidental call on pass zero
       must not read a pending async write or count it as a hit. */
    for (size_t r = 0; r < c->n_req_new; r++)
        if (c->req_new[r] == i)
            return 0;
    struct candidate *s = &h->slot[i];
    if (s->last == c->request)
        return 0;
    if (c->request - s->last > (uint64_t)c->n_layer * 16)
        s->hits = 0;
    s->last = c->request;
    if (!s->copy) {
        if (++s->hits < HOT_HITS)
            return 0;
        /* Back off on a capacity miss or an allocation failure. */
        s->hits = 0;
        if (!make_room(c, v->bytes)) {
            h->stats.refused++;
            return 0;
        }
        s->copy = VirtualAlloc(NULL, (SIZE_T)v->bytes, MEM_RESERVE | MEM_COMMIT,
                               PAGE_READWRITE);
        if (!s->copy) {
            h->stats.refused++;
            return 0;
        }
        s->bytes = v->bytes;
        prepend(h, i);
        p->hot += s->bytes;
        if (p->raw + p->hot > p->peak)
            p->peak = p->raw + p->hot;
        if (janas_iq_view_pack(ly, v, base[0], s->copy, (size_t)s->bytes)) {
            janas_ec_hot_forget(c, i);
            h->stats.refused++;
            return 0;
        }
        h->stats.built++;
    } else if (h->head != i) {
        detach(h, i);
        prepend(h, i);
    }
    for (int k = 0; k < 3; k++)
        if (v->mx[k].type == JANAS_IQ2_T)
            base[k] = s->copy;
    *mx = v->mx;
    h->stats.uses++;
    return 1;
}

void janas_ec_hot_stats(const struct janas_expert_cache *c,
                        struct janas_hot_stats *out)
{
    *out = (struct janas_hot_stats){0};
    if (!c || !c->pages || !c->pages->prepared)
        return;
    struct janas_expert_cache *m = (struct janas_expert_cache *)c;
    pthread_mutex_lock(&m->api_lock);
    *out = c->pages->prepared->stats;
    pthread_mutex_unlock(&m->api_lock);
}

void janas_ec_hot_free(struct janas_expert_cache *c)
{
    struct janas_ec_hot *h = c->pages->prepared;
    if (!h)
        return;
    if (getenv("JANAS_CACHE_VERBOSE"))
        fprintf(stderr,
                "janas: hot IQ built=%" PRIu64 " uses=%" PRIu64
                " dropped=%" PRIu64 " refused=%" PRIu64 " hot=%" PRIu64
                " bytes\n",
                h->stats.built, h->stats.uses, h->stats.dropped,
                h->stats.refused, c->pages->hot);
    for (int32_t i = h->head; i != NONE; i = h->slot[i].next)
        VirtualFree(h->slot[i].copy, 0, MEM_RELEASE);
    free(h->slot);
    free(h->views);
    free(h);
    c->pages->prepared = NULL;
    c->pages->hot = 0;
}
#endif
