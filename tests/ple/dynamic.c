/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/* Exercise guarded public opening and real one-token CPU expert inference. */
#include "common/aligned.h"
#include "llm/chat.h"
#include "llm/expert_cache_impl.h"
#include "llm/expert_hot.h"
#include "llm/expert_iq_view.h"
#include "llm/expert_pages.h"
#include "llm/kv_format.h"
#include "llm/model_impl.h"
#include "llm/win_budget.h"

#include <inttypes.h>
#include <io.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <winternl.h>

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "%s:%d: %s\n", __func__, __LINE__, #condition);    \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

enum {
    LAYERS = 3,
    EXPERTS = 12,
    VOCAB = 257,
    CTX_TOKENS = 192,
    PAGE = 4096,
    IQ2_SLOT = 13 * PAGE,
    MIXED_SLOT = 43 * PAGE,
    Q8_SLOT = 51 * PAGE,
    BUDGET = 24 * Q8_SLOT,
    EXACT = EXPERTS * (IQ2_SLOT + MIXED_SLOT + Q8_SLOT),
    REPEATS = 144,
    SWITCH = REPEATS,
    SWEEP = EXPERTS - 2,
    STEPS = REPEATS + 1 + SWEEP + 1
};
_Static_assert(STEPS <= CTX_TOKENS, "trace must fit in the context");
_Static_assert(BUDGET < EXACT,
               "working set must exceed even the dynamic cache");

static unsigned memory_samples, page_attempts;
static uint64_t second_commit = UINT64_MAX, second_ram = UINT64_MAX;
static bool fail_pack, pack_failed;
static const uint8_t *failed_raw;
static uint8_t raw_snapshot[IQ2_SLOT];
static void *failed_dst;
static void *hot_allocations[256];
static size_t hot_allocation_count;
static const void *raw_arena;

int __real_janas_iq_view_pack(const struct janas_jns_layer *ly,
                              const struct janas_iq_view *view,
                              const uint8_t *raw, uint8_t *dst,
                              size_t capacity);
int __wrap_janas_iq_view_pack(const struct janas_jns_layer *ly,
                              const struct janas_iq_view *view,
                              const uint8_t *raw, uint8_t *dst, size_t capacity)
{
    MEMORY_BASIC_INFORMATION region;
    CHECK(VirtualQuery(dst, &region, sizeof(region)) == sizeof(region));
    CHECK(region.State == MEM_COMMIT && region.AllocationBase == dst);
    CHECK(region.AllocationBase != raw_arena && region.RegionSize >= capacity);
    if (fail_pack && !pack_failed) {
        CHECK(ly->slot_bytes == sizeof(raw_snapshot));
        memcpy(raw_snapshot, raw, sizeof(raw_snapshot));
        failed_raw = raw;
        failed_dst = dst;
        pack_failed = true;
        return -1;
    }
    int rc = __real_janas_iq_view_pack(ly, view, raw, dst, capacity);
    if (!rc) {
        CHECK(hot_allocation_count <
              sizeof(hot_allocations) / sizeof(hot_allocations[0]));
        hot_allocations[hot_allocation_count++] = dst;
    }
    return rc;
}

static void check_released(const void *address)
{
    MEMORY_BASIC_INFORMATION region;
    CHECK(VirtualQuery(address, &region, sizeof(region)) == sizeof(region));
    CHECK(region.State == MEM_FREE);
}

int __real_janas_budget_memory(struct janas_budget_memory *mem);
int __wrap_janas_budget_memory(struct janas_budget_memory *mem)
{
    memory_samples++;
    int rc = __real_janas_budget_memory(mem);
    if (!rc && memory_samples == 2) {
        if (second_commit < mem->commit)
            mem->commit = second_commit;
        if (second_ram < mem->ram)
            mem->ram = second_ram;
    }
    return rc;
}

struct janas_expert_cache *__real_janas_expert_cache_create_pages(
    const struct janas_jns *j, uint64_t budget, int dynamic,
    struct janas_pool *io, char *err, size_t err_len);
struct janas_expert_cache *__wrap_janas_expert_cache_create_pages(
    const struct janas_jns *j, uint64_t budget, int dynamic,
    struct janas_pool *io, char *err, size_t err_len)
{
    page_attempts++;
    return __real_janas_expert_cache_create_pages(j, budget, dynamic, io, err,
                                                  err_len);
}

struct result {
    float logits[STEPS][VOCAB];
    int32_t greedy[STEPS];
};

static void check_file_mode(int fd, bool overlap)
{
    typedef NTSTATUS(NTAPI * query_fn)(HANDLE, PIO_STATUS_BLOCK, PVOID, ULONG,
                                       FILE_INFORMATION_CLASS);
    FARPROC symbol =
        GetProcAddress(GetModuleHandleA("ntdll.dll"), "NtQueryInformationFile");
    query_fn query;
    memcpy(&query, &symbol, sizeof(query));
    CHECK(query);
    intptr_t handle = _get_osfhandle(fd);
    CHECK(handle != -1);
    IO_STATUS_BLOCK status;
    ULONG mode;
    /* FileModeInformation is 16. Check buffered I/O and both sync flags. */
    CHECK(query((HANDLE)handle, &status, &mode, sizeof(mode),
                (FILE_INFORMATION_CLASS)16) == 0);
    CHECK(!(mode & 0x08));
    CHECK(!!(mode & 0x30) == !overlap);
}

static janas_llm *open_model(const char *path, uint64_t budget, bool dynamic,
                             bool hot, const char *failure)
{
    CHECK(_putenv_s("JANAS_EXPERT_DYNAMIC", dynamic ? "1" : "0") == 0);
    CHECK(_putenv_s("JANAS_HOT_IQ", hot ? "1" : "0") == 0);
    struct janas_llm_params p;
    janas_llm_params_default(&p);
    p.n_ctx = CTX_TOKENS;
    p.no_mtp = p.no_preload = 1;
    p.mode = JANAS_LLM_MODE_ECO;
    p.kv_mode = JANAS_KV_8;
    p.cache_bytes = budget;
    p.reserve_bytes = 128u << 20;
    janas_llm *llm = NULL;
    memory_samples = page_attempts = 0;
    int rc = janas_llm_open(path, &p, &llm);
    if (failure) {
        CHECK(rc != 0 && !llm);
        CHECK(strstr(janas_llm_last_error(), failure));
        return NULL;
    }
    if (rc)
        fprintf(stderr, "%s\n", janas_llm_last_error());
    CHECK(rc == 0 && llm);
    CHECK(memory_samples >= 2);
    CHECK(llm->cache_bytes == budget && llm->n_ctx == CTX_TOKENS);
    CHECK(janas_llm_kv_mode(llm) == JANAS_KV_8);
    return llm;
}

static void check_layout(const struct janas_llm_model *m)
{
    const struct janas_expert_cache *c = m->cache;
    CHECK(!m->gpu && !m->npu && c && c->n_gfd == 1 && c->level == 3 &&
          !c->n_virt);
    CHECK(m->n_layer == LAYERS && m->n_expert == EXPERTS &&
          m->n_vocab == VOCAB);
    CHECK(m->k == 1 && m->k_use == 1 && !m->miss_skip);
    CHECK(m->j.layers[0].slot_bytes == IQ2_SLOT);
    CHECK(m->j.layers[1].slot_bytes == MIXED_SLOT);
    CHECK(m->j.layers[2].slot_bytes == Q8_SLOT);
    for (unsigned part = 0; part < 3; part++) {
        const struct janas_jns_matrix *mat = &m->j.layers[0].m[part];
        CHECK(mat->type == JANAS_IQ2_XXS && mat->bytes == 256 * 66);
        CHECK(mat->offset == part * mat->bytes);
    }
    const char *ring = getenv("JANAS_URING");
    CHECK(ring && !!c->ring == (strcmp(ring, "1") == 0));
    check_file_mode(c->gfd[0], !!c->ring);
    check_file_mode(c->fd, !!c->ring);
}

static void check_pages(const struct janas_ec_pages *pages, bool dynamic)
{
    CHECK(pages->limit == BUDGET && !!pages->dynamic == dynamic);
    CHECK(pages->raw > 0 && pages->raw <= pages->limit);
    CHECK(pages->hot <= pages->limit / 8);
    CHECK(pages->raw + pages->hot <= pages->peak &&
          pages->peak <= pages->limit);
}

/* Count committed bytes and occupied slots by walking the Windows arena.
   The hot copies live outside it and have their own page charge. */
static size_t check_report(janas_llm *llm, const char *phase)
{
    const struct janas_expert_cache *c = llm->m->cache;
    CHECK(c->pages);
    uint64_t raw = 0;
    size_t occupied = 0;
    for (size_t s = 0; s < c->n_slots; s++) {
        const uint8_t *start = c->arena + s * c->slot_bytes;
        const uint8_t *end = start + c->slot_bytes;
        uint64_t committed = 0;
        for (const uint8_t *at = start; at < end;) {
            MEMORY_BASIC_INFORMATION region;
            CHECK(VirtualQuery(at, &region, sizeof(region)) != 0);
            CHECK(region.AllocationBase == c->arena);
            const uint8_t *next =
                (const uint8_t *)region.BaseAddress + region.RegionSize;
            CHECK(next > at);
            if (next > end)
                next = end;
            CHECK(region.State == MEM_COMMIT || region.State == MEM_RESERVE);
            if (region.State == MEM_COMMIT)
                committed += (uint64_t)(next - at);
            at = next;
        }
        raw += committed;
        occupied += committed != 0;
    }
    CHECK(raw == c->pages->raw);
    uint64_t hot = 0;
    for (size_t i = 0; i < hot_allocation_count; i++) {
        MEMORY_BASIC_INFORMATION region;
        const void *p = hot_allocations[i];
        size_t j = 0;
        while (j < i && hot_allocations[j] != p)
            j++;
        if (j != i)
            continue;
        CHECK(VirtualQuery(p, &region, sizeof(region)) == sizeof(region));
        if (region.State == MEM_FREE)
            continue;
        CHECK(region.State == MEM_COMMIT && region.AllocationBase == p);
        hot += region.RegionSize;
    }
    CHECK(hot == c->pages->hot);
    uint64_t bytes = UINT64_MAX;
    CHECK(janas_llm_memory(llm, NULL, &bytes, NULL) == 0);
    CHECK(bytes == raw + hot);

    struct janas_llm_monitor monitor = {.size = sizeof(monitor)};
    CHECK(janas_llm_monitor(llm, &monitor) == 0);
    CHECK(monitor.cache_slots == occupied);
    CHECK(monitor.slot_bytes == (occupied ? raw / occupied : 0));
    printf("  %s: %zu raw slots, %" PRIu64 " raw + %" PRIu64 " hot bytes\n",
           phase, occupied, raw, c->pages->hot);
    return occupied;
}

static void check_description(janas_llm *llm)
{
    char desc[4096] = {0};
    int32_t n = 0;
    CHECK(janas_llm_describe(llm, desc, sizeof(desc), &n) == 0);
    CHECK(n > 0 && strstr(desc, "on demand"));
    CHECK(!strstr(desc, "whole model in memory") &&
          !strstr(desc, "GB in memory"));
}

static void check_admission(const char *path)
{
    hot_allocation_count = 0;
    CHECK(_putenv_s("JANAS_EXPERT_CLASSES", "full") == 0);
    janas_llm *llm = open_model(path, EXACT, true, false, NULL);
    struct janas_expert_cache *c = llm->m->cache;
    CHECK(!c->pages && !page_attempts);
    CHECK(janas_expert_cache_classes(c) == LAYERS);
    uint64_t bytes = 0;
    uint64_t all = 0;
    CHECK(janas_expert_cache_holds_all(c, &bytes, &all));
    CHECK(bytes == EXACT && all == EXACT);
    CHECK(janas_expert_cache_slots(c) == LAYERS * EXPERTS);
    janas_llm_close(llm);
    printf("  exact full layout takes priority at %u bytes\n", (unsigned)EXACT);

    llm = open_model(path, EXACT - 1, true, false, NULL);
    c = llm->m->cache;
    CHECK(c->pages && page_attempts == 1 && c->pages->dynamic);
    CHECK(c->pages->limit == EXACT - JANAS_JNS_ALIGN);
    CHECK(janas_expert_cache_classes(c) == 1);
    CHECK(!janas_expert_cache_holds_all(c, NULL, NULL));
    CHECK(check_report(llm, "one byte below exact") == 0);
    janas_llm_close(llm);

    /* The second sample must cover the cache indices still to allocate.
       No other arena charges beyond this estimate on this tiny fixture. */
    const uint64_t indices =
        64 * 1024 + LAYERS * 16 +
        LAYERS * EXPERTS * (64 + 3 * sizeof(struct janas_ec_read) + 16);
    const uint64_t padded = EXACT - PAGE + JANAS_ARENA_GUARD;
    const uint64_t arena =
        ((padded + JANAS_HUGE_PAGE - 1) / JANAS_HUGE_PAGE + 1) *
            JANAS_HUGE_PAGE +
        sizeof(struct janas_align_tag);
    const uint64_t minimum = arena + (128u << 20) + indices;
    for (int ram = 0; ram <= 1; ram++) {
        uint64_t *sample = ram ? &second_ram : &second_commit;
        *sample = minimum - 1;
        CHECK(!open_model(path, EXACT - 1, true, false,
                          ram ? "RAM below reserve plus arena"
                              : "Commit below reserve plus arena"));
        CHECK(memory_samples == 2 && page_attempts == 0);
        *sample = minimum;
        llm = open_model(path, EXACT - 1, true, false, NULL);
        CHECK(memory_samples == 2 && page_attempts == 1);
        check_description(llm);
        janas_llm_close(llm);
        *sample = UINT64_MAX;
    }
    puts("  second RAM and Commit samples include the pending cache indices");
    CHECK(_putenv_s("JANAS_EXPERT_CLASSES", "off") == 0);
    for (int h = 0; h <= 1; h++) {
        llm = open_model(path, EXACT, true, h, NULL);
        c = llm->m->cache;
        CHECK(c->pages && c->pages->limit == EXACT);
        check_description(llm);
        CHECK(janas_expert_cache_holds_all(c, &bytes, &all));
        CHECK(bytes == EXACT && all == EXACT);
        for (int pass = 0; pass < 2; pass++) {
            for (unsigned l = 0; l < LAYERS; l++)
                for (uint32_t e = 0; e < EXPERTS; e++) {
                    const uint8_t *slot = NULL;
                    CHECK(janas_expert_cache_fetch(c, l, &e, 1, &slot) == 0);
                    CHECK(slot);
                }
            struct janas_expert_cache_stats stats;
            janas_expert_cache_stats(c, &stats);
            CHECK(stats.misses == LAYERS * EXPERTS);
            CHECK(stats.hits == (uint64_t)pass * LAYERS * EXPERTS);
            CHECK(c->pages->raw == EXACT && !c->pages->hot);
        }
        CHECK(check_report(llm, "two full passes") == LAYERS * EXPERTS);
        janas_llm_close(llm);
    }
}

static int32_t forward(struct janas_llm_model *m, int32_t token, unsigned pos,
                       float *scores)
{
    for (unsigned i = 0; i < VOCAB; i++)
        scores[i] = NAN;
    CHECK(janas_llm_model_forward(m, &token, 1, pos, scores, 1) == 0);
    int32_t greedy = 0;
    for (unsigned i = 0; i < VOCAB; i++) {
        CHECK(isfinite(scores[i]));
        if (scores[i] > scores[greedy])
            greedy = (int32_t)i;
    }
    return greedy;
}

static void evaluate(const char *path, bool dynamic, bool hot,
                     bool inject_failure, struct result *out)
{
    printf("Guarded open: dynamic=%d hot=%d\n", dynamic, hot);
    janas_llm *llm = open_model(path, BUDGET, dynamic, hot, NULL);
    struct janas_llm_model *m = llm->m;
    struct janas_expert_cache *c = m->cache;
    check_layout(m);
    const bool expect_hot = hot && janas_ec_hot_supported();
    CHECK(!inject_failure || expect_hot);
    fail_pack = inject_failure;
    pack_failed = false;
    failed_raw = NULL;
    failed_dst = NULL;
    raw_arena = c->arena;
    hot_allocation_count = 0;
    bool failure_checked = false, retried = false;
    CHECK(!!c->pages == (dynamic || expect_hot));
    CHECK(page_attempts == (unsigned)(dynamic || expect_hot));
    if (c->pages)
        CHECK(check_report(llm, "before reads") == 0);
    if (hot && !expect_hot)
        puts("  AVX-VNNI unavailable, checking fallback");

    /* Cold token 1 selects expert 0 in all layers. Its greedy continuation
       keeps routing to expert 0 as position advances, qualifying for IQ2_T. */
    out->greedy[0] = forward(m, 1, 0, out->logits[0]);
    struct janas_expert_cache_stats cold;
    janas_expert_cache_stats(c, &cold);
    CHECK(cold.misses == LAYERS && cold.hits == 0);
    CHECK(cold.bytes_read == IQ2_SLOT + MIXED_SLOT + Q8_SLOT);
    CHECK(!!c->via_ring == !!c->ring);
    struct janas_hot_stats first = {0};
    janas_ec_hot_stats(c, &first);
    CHECK(first.built == 0 && first.uses == 0);
    if (c->pages) {
        CHECK(check_report(llm, "after cold read") == LAYERS);
        check_pages(c->pages, dynamic);
        CHECK(c->pages->raw ==
              (dynamic ? IQ2_SLOT + MIXED_SLOT + Q8_SLOT : LAYERS * Q8_SLOT));
    }
    for (unsigned pos = 1; pos < REPEATS; pos++) {
        CHECK(out->greedy[pos - 1] == 1);
        out->greedy[pos] =
            forward(m, out->greedy[pos - 1], pos, out->logits[pos]);
        if (inject_failure && pack_failed) {
            struct janas_hot_stats state = {0};
            janas_ec_hot_stats(c, &state);
            if (!failure_checked) {
                CHECK(state.refused == 1 && state.built == 0 &&
                      state.uses == 0);
                CHECK(c->pages->hot == 0);
                CHECK(memcmp(failed_raw, raw_snapshot, sizeof(raw_snapshot)) ==
                      0);
                check_released(failed_dst);
                failure_checked = true;
            } else if (!state.built) {
                CHECK(state.uses == 0 && state.refused == 1);
                CHECK(memcmp(failed_raw, raw_snapshot, sizeof(raw_snapshot)) ==
                      0);
            } else {
                CHECK(state.uses > 0);
                retried = true;
            }
        }
    }
    if (inject_failure)
        CHECK(pack_failed && failure_checked && retried);

    struct janas_expert_cache_stats warm;
    janas_expert_cache_stats(c, &warm);
    CHECK(warm.misses == cold.misses && warm.hits == LAYERS * (REPEATS - 1));
    struct janas_hot_stats reused = {0};
    janas_ec_hot_stats(c, &reused);
    if (expect_hot) {
        CHECK(reused.built > 0 && reused.uses > 0);
        CHECK(c->pages->hot > 0);
    } else {
        CHECK(reused.built == 0 && reused.uses == 0);
    }
    if (c->pages) {
        check_pages(c->pages, dynamic);
        CHECK(check_report(llm, "after warm repeats") == LAYERS);
    }

    /* Token 2 selects expert 1, which cannot use expert 0's transformed
       weights. Then visit the other cold keys and return to token 1. */
    out->greedy[SWITCH] = forward(m, 2, SWITCH, out->logits[SWITCH]);
    struct janas_hot_stats switched = {0};
    janas_ec_hot_stats(c, &switched);
    CHECK(switched.uses == reused.uses);
    struct janas_expert_cache_stats new_key;
    janas_expert_cache_stats(c, &new_key);
    CHECK(new_key.misses == warm.misses + LAYERS);
    CHECK(memcmp(out->logits[SWITCH], out->logits[SWITCH - 1],
                 sizeof(out->logits[0])) != 0);

    for (unsigned e = 0; e < SWEEP; e++) {
        unsigned pos = SWITCH + 1 + e;
        out->greedy[pos] = forward(m, (int32_t)e + 3, pos, out->logits[pos]);
        if (c->pages)
            check_pages(c->pages, dynamic);
    }
    struct janas_expert_cache_stats swept;
    janas_expert_cache_stats(c, &swept);
    CHECK(swept.misses == LAYERS * EXPERTS);
    if (c->pages)
        CHECK(check_report(llm, "after evictions") < LAYERS * EXPERTS);
    out->greedy[STEPS - 1] = forward(m, 1, STEPS - 1, out->logits[STEPS - 1]);
    if (c->pages)
        check_pages(c->pages, dynamic);
    printf("  warm built=%" PRIu64 " uses=%" PRIu64 ", switched uses=%" PRIu64
           "\n",
           reused.built, reused.uses, switched.uses);
    janas_llm_close(llm);
    for (size_t i = 0; i < hot_allocation_count; i++)
        check_released(hot_allocations[i]);
    fail_pack = false;
    raw_arena = NULL;
}

/* Eight routed experts per layer. Warm with one token, then ask for
   four different experts in the same call as four surviving hits. The
   prompt block that follows must use the original GGUF matrices. */
static void check_packet(const char *path, unsigned slots)
{
    enum { WARM = 24, BLOCK = 3, ROWS = WARM + 1 + BLOCK + 1 };
    const int32_t tokens[BLOCK] = {1, 5, 1};
    static float reference[ROWS][VOCAB], scores[ROWS][VOCAB];
    for (unsigned flags = 0; flags < 4; flags++) {
        const int use_hot = (flags & 2) && janas_ec_hot_supported();
        janas_llm *llm =
            open_model(path, slots * Q8_SLOT, flags & 1, flags & 2, NULL);
        struct janas_llm_model *m = llm->m;
        struct janas_expert_cache *c = m->cache;
        CHECK(m->k_use == 8 && janas_llm_model_max_block(m) >= BLOCK);
        hot_allocation_count = 0;
        raw_arena = c->arena;
        for (size_t r = 0; r < ROWS; r++)
            for (size_t v = 0; v < VOCAB; v++)
                scores[r][v] = NAN;
        for (unsigned pos = 0; pos < WARM; pos++)
            forward(m, 1, pos, scores[pos]);
        CHECK(scores[0][1] > 0.0f);
        struct janas_expert_cache_stats before, after;
        struct janas_hot_stats a, b, d;
        janas_expert_cache_stats(c, &before);
        janas_ec_hot_stats(c, &a);
        CHECK(before.misses == LAYERS * 8 &&
              before.hits == LAYERS * 8 * (WARM - 1));
        CHECK(use_hot ? a.built > 1 && a.uses > a.built : !a.built && !a.uses);
        if (c->pages)
            CHECK(check_report(llm, "top eight warm") == 8 * LAYERS);
        forward(m, 5, WARM, scores[WARM]);
        janas_expert_cache_stats(c, &after);
        janas_ec_hot_stats(c, &b);
        CHECK(after.misses == before.misses + 4 * LAYERS);
        CHECK(after.hits == before.hits + 4 * LAYERS);
        if (use_hot && flags == 2 && slots == 28) {
            /* The first four new fixed slots consume *all* remaining
               room. Even copies of surviving hits must yield first. */
            CHECK(b.uses == a.uses && b.dropped == a.built && !c->pages->hot);
        } else {
            CHECK(use_hot ? b.uses > a.uses : !b.uses);
        }
        CHECK(janas_llm_model_forward(m, tokens, BLOCK, WARM + 1,
                                      scores[WARM + 1], 1) == 0);
        janas_ec_hot_stats(c, &d);
        CHECK(d.uses == b.uses);
        forward(m, 1, ROWS - 1, scores[ROWS - 1]);
        if (c->pages)
            check_report(llm, "top eight after prompt");
        for (size_t r = 0; r < ROWS; r++)
            for (size_t v = 0; v < VOCAB; v++)
                CHECK(isfinite(scores[r][v]));
        if (!flags)
            memcpy(reference, scores, sizeof(scores));
        else
            CHECK(!memcmp(reference, scores, sizeof(scores)));
        printf("  top eight capacity=%u flags=%u, warm uses=%" PRIu64
               ", mixed uses=%" PRIu64 ", prompt uses=%" PRIu64 "\n",
               slots, flags, a.uses, b.uses - a.uses, d.uses - b.uses);
        janas_llm_close(llm);
        for (size_t i = 0; i < hot_allocation_count; i++)
            check_released(hot_allocations[i]);
        raw_arena = NULL;
    }
}

/* A single view must fit alongside the whole routed packet. Only the
   first layer in this fixture has IQ2 matrices, 21 pages when packed. */
static void check_packet_room(const char *path)
{
    if (!janas_ec_hot_supported())
        return;
    const uint64_t raw = 8 * Q8_SLOT;
    const uint64_t copy = 21 * PAGE;
    const uint64_t budgets[] = {raw, raw + copy - 1, raw + copy};
    for (unsigned i = 0; i < sizeof budgets / sizeof *budgets; i++) {
        janas_llm *llm = open_model(path, budgets[i], false, true, NULL);
        const struct janas_ec_pages *p = llm->m->cache->pages;
        CHECK(llm->m->k_use == 8 && p && !p->dynamic);
        CHECK((p->prepared != NULL) == (budgets[i] >= raw + copy));
        janas_llm_close(llm);
    }
    /* The same packet in the IQ2 layer has a smaller dynamic charge. */
    janas_llm *llm = open_model(path, raw, true, true, NULL);
    const struct janas_ec_pages *p = llm->m->cache->pages;
    CHECK(p && p->dynamic && p->prepared);
    janas_llm_close(llm);
    puts("  hot IQ admission includes one complete routed packet");
}

/* A decoded pass can ask for more than fits. With equal charges the
   page cache must retain Janas' layer-aware replacement. */
static void check_passes(const char *path)
{
    enum { PASSES = 12 };
    uint64_t fixed = 0;
    float reference[PASSES][VOCAB], scores[PASSES][VOCAB];
    for (unsigned flags = 0; flags < 4; flags++) {
        janas_llm *llm =
            open_model(path, 16 * Q8_SLOT, flags & 1, flags & 2, NULL);
        hot_allocation_count = 0;
        raw_arena = llm->m->cache->arena;
        for (unsigned pos = 0; pos < PASSES; pos++)
            forward(llm->m, 1, pos, scores[pos]);
        struct janas_expert_cache_stats s;
        janas_expert_cache_stats(llm->m->cache, &s);
        printf("  three layers flags=%u hits=%" PRIu64 " bytes=%" PRIu64 "\n",
               flags, s.hits, s.bytes_read);
        CHECK(s.requests == 8 * LAYERS * PASSES);
        if (!flags) {
            CHECK(s.hits > 0);
            fixed = s.bytes_read;
            memcpy(reference, scores, sizeof(scores));
        } else {
            CHECK(!memcmp(reference, scores, sizeof(scores)));
            CHECK((flags & 1) ? s.bytes_read <= fixed : s.bytes_read == fixed);
        }
        janas_llm_close(llm);
        raw_arena = NULL;
    }
}

int main(int argc, char **argv)
{
    CHECK(argc == 4);
    setvbuf(stdout, NULL, _IONBF, 0);
    static struct result reference, out;

    evaluate(argv[1], false, false, false, &reference);
    janas_llm *zero = open_model(argv[2], BUDGET, false, false, NULL);
    float zero_scores[VOCAB];
    CHECK(forward(zero->m, 1, 0, zero_scores) == 0);
    CHECK(zero_scores[1] == 0.0f && reference.logits[0][1] > 0.0f);
    printf("  IQ2 score %.9g versus zero-expert score %.9g at token 1\n",
           reference.logits[0][1], zero_scores[1]);
    janas_llm_close(zero);

    for (unsigned flags = 1; flags <= 3; flags++) {
        evaluate(argv[1], flags & 1, flags & 2, false, &out);
        for (unsigned pos = 0; pos < STEPS; pos++) {
            int difference = memcmp(reference.logits[pos], out.logits[pos],
                                    sizeof(out.logits[pos]));
            if (difference)
                fprintf(stderr, "Logits differ at position %u\n", pos);
            CHECK(difference == 0);
            CHECK(reference.greedy[pos] == out.greedy[pos]);
        }
    }
    if (janas_ec_hot_supported()) {
        evaluate(argv[1], true, true, true, &out);
        for (unsigned pos = 0; pos < STEPS; pos++) {
            CHECK(memcmp(reference.logits[pos], out.logits[pos],
                         sizeof(out.logits[pos])) == 0);
            CHECK(reference.greedy[pos] == out.greedy[pos]);
        }
    } else {
        puts("  hot pack failure case skipped: active kernel lacks AVX-VNNI");
    }
    check_admission(argv[1]);
    check_packet_room(argv[3]);
    check_passes(argv[3]);
    check_packet(argv[3], 28);
    check_packet(argv[3], 30);
    puts(
        "Dynamic GGUF integration: identical cold, warm and switched logits and tokens");
    return 0;
}
