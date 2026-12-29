/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/* Windows x64 CPU planning for the disk-backed Qwen4-HC profile.
   Metadata, counter sampling and policy are separate so a no-load
   command and the loader can use the same calculation. */
#include "win_budget.h"
#if defined(_WIN64) && defined(__x86_64__)
#include "common/aligned.h"
#include "expert_cache_impl.h"
#include "expert_cache_layout.h"
#include "kv_format.h"
#include "model.h"
#include "ple_win.h"
#include "ple_q1.h"
#include "attention.h"
#include "lamq.h"
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <psapi.h>

#define MIB (1ull << 20)
#define GIB (1ull << 30)

static uint64_t smaller(uint64_t a, uint64_t b)
{
    return a < b ? a : b;
}

static int bad(char *err, size_t len, const char *why)
{
    snprintf(err, len, "CPU memory estimate unavailable: %s", why);
    return -1;
}

const char *janas_budget_experts(int guarded, struct janas_budget_request *q)
{
    const char *d = getenv("JANAS_EXPERT_DYNAMIC");
    if (d && strcmp(d, "0") && strcmp(d, "1"))
        return "JANAS_EXPERT_DYNAMIC must be 0 or 1";
    const char *h = getenv("JANAS_HOT_IQ");
    if (h && strcmp(h, "0") && strcmp(h, "1"))
        return "JANAS_HOT_IQ must be 0 or 1";
    q->dynamic = d && !strcmp(d, "1");
    q->hot_iq = h && !strcmp(h, "1");
    if ((q->dynamic || q->hot_iq) && !guarded)
        return "paged experts require JANAS_COMMIT_GUARD=1";
    return NULL;
}

/* Common environment checks for a guarded API open and guarded preflight.
   Only the API has an explicit ECO mode. An explicit KV choice must not
   silently turn into another representation when reading JANAS_KV. */
const char *janas_budget_profile(int eco, int kv_mode)
{
    const char *gpu = getenv("JANAS_GPU"), *npu = getenv("JANAS_NPU");
    if (gpu ? strcmp(gpu, "0") != 0 : !eco)
        return "set JANAS_GPU=0 for CPU only";
    if (!npu || strcmp(npu, "0"))
        return "set JANAS_NPU=0 for CPU only";
    if (getenv("JANAS_EXPERTS"))
        return "expert count overrides are unsupported";
    const char *off[] = {"JANAS_PLE_RAM", "JANAS_IQ_FAST", "JANAS_MISS_SKIP",
                         NULL};
    for (int i = 0; off[i]; i++) {
        const char *v = getenv(off[i]);
        if (v && strcmp(v, "0"))
            return "requires disk PLE, IQ_FAST off and no miss skipping";
    }
    const char *ec = getenv("JANAS_EXPERT_CLASSES"),
               *sp = getenv("JANAS_PLE_SPARSE"), *kv = getenv("JANAS_KV");
    int mode = janas_kv_mode_parse(kv);
    if ((ec && strcmp(ec, "full") && strcmp(ec, "off")) ||
        (sp && strcmp(sp, "0") && strcmp(sp, "1")) || (kv && mode < 0))
        return "unknown cache, sparse reservation or KV option";
    if (kv && kv_mode != JANAS_KV_AUTO && mode != kv_mode)
        return "JANAS_KV conflicts with the requested KV mode";
    return NULL;
}

int janas_budget_memory(struct janas_budget_memory *mem)
{
    MEMORYSTATUSEX os = {.dwLength = sizeof(os)};
    PERFORMANCE_INFORMATION pi = {.cb = sizeof(pi)};
    if (!GlobalMemoryStatusEx(&os) || !GetPerformanceInfo(&pi, sizeof(pi)) ||
        !os.ullTotalPhys || !pi.PageSize || !pi.CommitLimit ||
        pi.CommitTotal > pi.CommitLimit ||
        pi.CommitLimit - pi.CommitTotal > UINT64_MAX / pi.PageSize)
        return -1;
    mem->total = os.ullTotalPhys;
    mem->ram = os.ullAvailPhys;
    /* No prospective page file growth. Respect the lower process limit. */
    mem->commit = smaller(os.ullAvailPageFile,
                          (pi.CommitLimit - pi.CommitTotal) * pi.PageSize);
    return 0;
}

/* Model sizes are independently bounded before multiplication. Saturate
   additive overflow, including user-supplied reserve and cache limits. */
static uint64_t plus(uint64_t a, uint64_t b)
{
    return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

static uint64_t huge_charge(uint64_t bytes)
{
    const uint64_t h = JANAS_HUGE_PAGE;
    return plus(plus(bytes, h - 1) & ~(h - 1),
                h + sizeof(struct janas_align_tag));
}

int janas_budget_plan(const struct janas_budget_memory *mem,
                      const struct janas_budget_model *m,
                      const struct janas_budget_request *q, int sparse,
                      struct janas_budget_result *r, char *err, size_t len)
{
    memset(r, 0, sizeof(*r));
    if (!mem->total || mem->ram > mem->total || !m->resident ||
        m->table > m->resident || m->skip > m->table || !m->slot || !m->keys ||
        !m->least || m->least > m->keys || m->keys > UINT64_MAX / m->slot ||
        m->room != m->slot * m->keys || m->grouped > m->room)
        return bad(err, len, "invalid counters or slot geometry");
    r->reserve = q->reserve ? q->reserve : mem->total / 5;
    if (!q->reserve && r->reserve < 2 * GIB)
        r->reserve = 2 * GIB;
    r->sparse = sparse && m->skip;
    /* Charge conventional allocation to both limits when sparse
       reservation is unavailable. Actual working set may be smaller. */
    r->fixed = r->sparse ? m->resident - m->skip : huge_charge(m->resident);
    r->fixed = plus(r->fixed, plus(m->kv, m->qsa));
    r->fixed = plus(r->fixed, plus(m->attention, m->state));
    r->fixed = plus(r->fixed, plus(m->scratch, m->margin));
    uint64_t base = plus(r->fixed, r->reserve);
    uint64_t limit = smaller(mem->ram, mem->commit);
    uint64_t at_least = m->least * m->slot;
    uint64_t all = (q->full || q->dynamic) && m->grouped ? m->grouped : m->room;
    if (q->hot_iq && !(q->full && m->grouped)) {
        /* Copy allowance is at most 1/8 of the total, so there is no use
           pricing more than 8/7 of full raw placement. Honour explicit
           headroom. Never raise automatic sizing beyond ordinary room. */
        all = plus(all, all / 7);
        if (!q->cache)
            all = smaller(all, m->room);
        all = all / JANAS_JNS_ALIGN * JANAS_JNS_ALIGN;
    }
    if (q->cache) {
        if (q->cache < at_least && q->cache < all)
            return bad(err, len,
                       "explicit cache cannot serve one expert request");
        r->cache = q->cache;
    } else {
        /* Invert huge_charge(used + arena guard). Select an affordable
           budget, retaining the normal 1 GiB floor for automatic caching
           unless the entire model needs less. Report a shortfall at that
           floor rather than allocating it on an overcommitted machine. */
        const uint64_t h = JANAS_HUGE_PAGE,
                       pad = h + sizeof(struct janas_align_tag);
        uint64_t room = limit > base ? limit - base : 0;
        room = room > pad ? (room - pad) & ~(h - 1) : 0;
        room = room > JANAS_ARENA_GUARD ? room - JANAS_ARENA_GUARD : 0;
        if (room < GIB)
            room = GIB;
        if (room < at_least)
            room = at_least;
        r->cache = smaller(room, all);
    }
    r->grouped = q->full && m->grouped && r->cache >= m->grouped;
    r->slots = r->grouped ? m->keys : smaller(m->keys, r->cache / m->slot);
    r->used = r->grouped ? m->grouped : r->slots * m->slot;
    if ((q->dynamic || q->hot_iq) && !r->grouped) {
        /* A smaller slot or an IQ view may use the last few pages. */
        r->used = smaller(r->cache, all) / JANAS_JNS_ALIGN * JANAS_JNS_ALIGN;
        if (q->dynamic && m->grouped && r->used >= m->grouped)
            r->slots = m->keys;
    }
    uint64_t arena = huge_charge(plus(r->used, JANAS_ARENA_GUARD));
    r->required = plus(r->fixed, arena);
    uint64_t need = plus(r->required, r->reserve);
    if (need == UINT64_MAX || r->slots < m->least)
        return bad(err, len, "overflow or insufficient slots");
    r->ram_short = need > mem->ram ? need - mem->ram : 0;
    r->commit_short = need > mem->commit ? need - mem->commit : 0;
    r->fits = !r->ram_short && !r->commit_short;
    return 0;
}

/* This profile deliberately bounds every dimension before evaluating
   products. Reject unfamiliar layouts rather than guessing dimensions.
   Follow model_load.c, model_qsa.c and model_hc.c for one CPU sequence. */
static uint64_t page_charge(uint64_t bytes)
{
    uint64_t p = JANAS_JNS_ALIGN;
    return ((bytes ? bytes : 1) + p - 1) / p * p + p +
           sizeof(struct janas_align_tag);
}

static int qsa_bytes(const struct janas_jns *j, uint64_t ctx, uint64_t block,
                     uint64_t interval, uint64_t heads, uint64_t hd,
                     uint64_t *bytes)
{
    uint32_t ix = 0, dim = 0, top = 0;
    *bytes = 0;
    if (janas_jns_meta_u32(j, "qwen4exp.attention.indexer.head_count", &ix) ||
        !ix)
        return 0;
    uint64_t ratio = 0;
    for (uint32_t l = 0; l < j->h.n_layer; l++) {
        uint64_t v = 0;
        if (janas_jns_meta_uint_at(j, "qwen4exp.attention.compress_ratios", l,
                                   &v, NULL))
            return -1;
        if ((l + 1) % interval || !v)
            continue;
        if ((ratio && ratio != v) || v > 64)
            return -1;
        ratio = v;
    }
    if (!ratio)
        return 0;
    if (janas_jns_meta_u32(j, "qwen4exp.attention.indexer.key_length", &dim) ||
        janas_jns_meta_u32(j, "qwen4exp.attention.indexer.top_k", &top) ||
        !dim || dim > hd || dim % 8 || ix > 64 || !top || top % ratio ||
        top + ratio > 8192)
        return -1;
    uint64_t n = j->h.n_layer / interval, nb = (ctx + ratio - 1) / ratio;
    *bytes = page_charge(n * ctx * dim * 2) + page_charge(n * nb * dim * 4) +
             4 * (block * ((uint64_t)(ix + 1) * dim + j->h.d_model) + 2 * nb +
                  1 + (top + ratio) * (1 + heads) + 2 * heads +
                  ((top + ratio + 127) / 128) * heads * hd);
    return 0;
}

int janas_budget_model(const struct janas_jns *j,
                       const struct janas_budget_request *q,
                       struct janas_budget_model *m, char *err, size_t len)
{
    memset(m, 0, sizeof(*m));
    /* These optional probes or side models allocate outside this budget. */
    const char *extras[] = {"JANAS_LANGFIX",
                            "JANAS_ANA_MODE",
                            "JANAS_ANA_FRAMES",
                            "JANAS_DOUBT_STATS",
                            "JANAS_DOUBT_X",
                            "JANAS_DOUBT_RES",
                            NULL};
    for (int i = 0; extras[i]; i++) {
        const char *val = getenv(extras[i]);
        if (val && *val) {
            snprintf(err, len, "CPU memory estimate excludes %s", extras[i]);
            return -1;
        }
    }
    if ((q->dynamic || q->hot_iq) && !j->gg)
        return bad(err, len, "paged experts require Qwen4-HC GGUF");
    const uint64_t layers = j->h.n_layer, dm = j->h.d_model, ne = j->h.n_expert,
                   k = j->h.n_expert_used, ctx = q->ctx;
    if (strncmp(j->h.arch, "qwen4exp", sizeof(j->h.arch)) || !j->layers ||
        !layers || layers > 256 || !ne || ne > 4096 || !k || k > 64 || k > ne ||
        !dm || dm % JANAS_QK || dm > 16384 || j->slot_grow ||
        janas_llm_main_layers(j) != layers)
        return bad(err, len, "requires Qwen4-HC, CPU, no MTP or IQ growth");
    const struct janas_jns_tensor *t =
        janas_jns_tensor(j, "per_layer_token_embd.weight");
    if (!t || !t->bytes || t->offset < j->h.resident_offset ||
        (t->type != JANAS_IQ4_NL && t->type != JANAS_PLE_Q1_TYPE &&
         !(t->type == JANAS_LAMQ_PLE && j->fd >= 0 && !j->gg)))
        return bad(err, len, "missing or unsupported disk PLE");
    uint64_t first = t->offset - j->h.resident_offset;
    m->resident = j->h.resident_bytes;
    m->table = t->bytes;
    if (first > m->resident || m->table > m->resident - first)
        return bad(err, len, "PLE exceeds resident range");
    uint64_t last = (first + m->table) / JANAS_JNS_ALIGN * JANAS_JNS_ALIGN;
    if (janas_ple_eligible(j, t, first, last))
        m->skip = last - first;

    uint32_t train = 0, original = 0;
    char scaling[16] = "";
    if (janas_jns_meta_u32(j, "qwen4exp.context_length", &train) || !train)
        return bad(err, len, "missing context length");
    if (!janas_jns_meta_str(j, "qwen4exp.rope.scaling.type", scaling,
                            sizeof scaling) &&
        *scaling && strcmp(scaling, "none") &&
        !janas_jns_meta_u32(j, "qwen4exp.rope.scaling.original_context_length",
                            &original) &&
        original && original < train)
        train = original;
    if (!ctx || ctx > train || ctx > (1u << 24)) {
        snprintf(err, len,
                 "context %u exceeds supported range 1..%u; no truncation",
                 q->ctx, train < (1u << 24) ? train : (1u << 24));
        return -1;
    }

    uint32_t nh = 0, kh = 0, hd = 0, interval = 4, hc = 0, rank = 0, ng = 0,
             nk = 0;
    uint32_t ds = 0, groups = 0, v = 0, inner = 0, kernel = 0;
#define META(key, dest) janas_jns_meta_u32(j, "qwen4exp." key, &(dest))
    META("full_attention_interval", interval);
    uint64_t ple_layer = 0, count = 0;
    if (META("attention.head_count", nh) ||
        META("attention.head_count_kv", kh) ||
        META("attention.key_length", hd) || !nh || nh > 256 || !kh || nh % kh ||
        !hd || hd > 512 || hd % 8 || !interval || META("ssm.state_size", ds) ||
        META("ssm.group_count", groups) || META("ssm.time_step_rank", v) ||
        META("ssm.inner_size", inner) || META("ssm.conv_kernel", kernel) ||
        !ds || ds % 32 || ds > 256 || !groups || !v || v > 4096 || v % groups ||
        inner != (uint64_t)v * ds || kernel < 2 || kernel > 8 ||
        META("hyper_connection.count", hc) ||
        META("hyper_connection.low_rank", rank) || hc < 2 || hc > 16 || !rank ||
        rank > hc * dm || META("ple.ngram_size", ng) || ng < 2 || ng > 4 ||
        META("ple.conv_kernel", nk) || nk < 2 || nk > 8 ||
        janas_jns_meta_uint_at(j, "qwen4exp.ple.layers", 0, &ple_layer,
                               &count) ||
        count != 1 || ple_layer >= layers)
        return bad(err, len, "missing or inconsistent layer metadata");
#undef META
    int mode = q->kv_mode == JANAS_KV_AUTO ? JANAS_KV_8 : q->kv_mode;
    if (mode < JANAS_KV_8 || mode > JANAS_KV_BF16 ||
        !janas_kv_mode_fits(mode, hd))
        return bad(err, len, "KV mode incompatible with the attention heads");
    m->kv_mode = mode;
    uint64_t na = layers / interval, nr = layers - na, rows = na * ctx * kh;
    m->kv = page_charge(rows * janas_kv_row_bytes(janas_kv_ktype(mode), hd)) +
            page_charge(rows * janas_kv_row_bytes(janas_kv_vtype(mode), hd)) +
            2 * page_charge(rows * sizeof(float));
    uint64_t B = janas_llm_prefill_block(j, q->min_block);
    if (!B || B > 4096 || qsa_bytes(j, ctx, B, interval, nh, hd, &m->qsa))
        return bad(err, len, "unsupported block or sparse attention layout");
    m->attention = janas_attn_part_bytes(nh, kh, hd, q->ctx);
    /* Two banks, convolution history, rollback log, and block workspace. */
    uint64_t ch = 2ull * groups * ds + inner, log = JANAS_LLM_MAX_BLOCK;
    m->state = nr * (4ull * v * ds * ds + 8 * ch * (kernel - 1) +
                     4 * log * (ch + 2 * v)) +
               8 * B * v + 8 * (log + B) * (ch + v);
    uint64_t ff = 0, extra = 0;
    for (uint32_t l = 0; l < layers; l++) {
        const struct janas_jns_layer *ly = &j->layers[l];
        uint64_t size = ly->slot_bytes;
        if (!size || size % JANAS_JNS_ALIGN || size != ly->level_bytes[2] ||
            ly->plane[0].type || ly->plane[1].type ||
            ly->m[JANAS_JNS_GATE].type == JANAS_JNS_LAMQ)
            return bad(err, len,
                       "needs fixed-size, non-planar experts per layer");
        if (m->slot < size)
            m->slot = size;
        if (ff < ly->m[JANAS_JNS_GATE].rows)
            ff = ly->m[JANAS_JNS_GATE].rows;
        char key[64];
        snprintf(key, sizeof key, "blk.%u.ffn_gate_shexp.weight", l);
        const struct janas_jns_tensor *shared = janas_jns_tensor(j, key);
        if (shared && shared->dims[1] > ff)
            ff = shared->dims[1];
    }
    if (!ff || ff > 65536 || m->slot > UINT64_MAX / (layers * ne))
        return bad(err, len, "unsupported expert dimensions");
    m->keys = layers * ne;
    m->least = k;
    m->room = m->slot * m->keys;
    if (janas_expert_cache_room(j, (uint32_t)layers, (uint32_t)layers, 3) !=
        m->room)
        return bad(err, len, "unrecognized expert cache layout");
    m->grouped = janas_ec_full_room(j, (uint32_t)layers, (uint32_t)layers, 3);

    /* Start from the regular scratch allowance. Also cover quantized
       pair vectors, history, large projections, and the router. */
    ff = (ff + JANAS_QK - 1) / JANAS_QK * JANAS_QK;
    uint64_t pairs = B * (k + 1), width = (uint64_t)nh * hd;
    m->scratch =
        4 * (pairs * (3 * ff + dm) + B * (32 * dm + 8 * hc * dm + 4 * dm)) +
        2 * pairs * (dm + ff) + 4 * (B + ng * nk) * (hc * dm + 1) +
        4 * B * (ne + 2 * rank + 4 * width + 2 * inner + ch);
    const struct janas_jns_tensor *emb =
        janas_jns_tensor(j, "token_embd.weight");
    if (!emb || !emb->dims[1] || emb->dims[1] > (1u << 22))
        return bad(err, len, "unknown vocabulary size");
    for (uint64_t i = 0; i < j->h.n_tensor; i++) {
        const struct janas_jns_tensor *x = &j->tensors[i];
        if (x == t)
            continue;
        if (x->type == JANAS_JNS_LAMQ)
            return bad(err, len, "LAMQ expansion outside this profile");
        if ((x->type == 1 || x->type == 30) &&
            (x == emb || !strcmp(x->name, "output.weight"))) {
            uint64_t tmp = x->bytes / 64 * sizeof(struct janas_block_q8_0);
            if (extra < tmp)
                extra = tmp;
        }
    }
    /* Allow for cache indices and queued reads even if every key fits.
       256 MiB is a policy margin for metadata, runtime, workers and
       transients, not a measured upper bound for arbitrary applications. */
    uint64_t indices = m->keys * (64 + 3 * sizeof(struct janas_ec_read));
    /* Count these allocations in the initial estimate. They are still
       pending at the second sample, after reading the resident weights.
       The raw and hot weight pages share a separate limit, r->used. */
    if (q->dynamic || q->hot_iq) {
        indices += 64 * 1024 + m->keys * 16 + layers * 16;
        if (q->hot_iq)
            indices += m->keys * 64 + layers * 128;
        m->page_indices = indices;
    }
    m->margin = plus(256 * MIB + 8 * emb->dims[1] + indices, extra);
    return 0;
}
#endif
