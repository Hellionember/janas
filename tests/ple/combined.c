/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/* Real CPU admission, GGUF reads and forward on synthetic qwen4exp weights.
   The GNU link wrapper counts real Windows memory samples for each case. */
#include "llm/chat.h"
#include "llm/expert_cache_impl.h"
#include "llm/kv_format.h"
#include "llm/model_impl.h"
#include "llm/win_budget.h"

#include <inttypes.h>
#include <io.h>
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
    EXPERTS = 4,
    VOCAB = 257,
    CTX_TOKENS = 64,
    DECODE = 2,
    KEYS = LAYERS * EXPERTS,
    STEPS = EXPERTS + DECODE,
    PAGE = 4096,
    SMALL = 27 * PAGE,
    MIDDLE = 43 * PAGE,
    LARGE = 51 * PAGE,
    EXACT = EXPERTS * (SMALL + MIDDLE + LARGE),
    UNIFORM = KEYS * LARGE,
    PARTIAL = (EXACT - 1) / LARGE
};
static const uint64_t sizes[LAYERS] = {SMALL, MIDDLE, LARGE};
static unsigned memory_samples;

int __real_janas_budget_memory(struct janas_budget_memory *mem);
int __wrap_janas_budget_memory(struct janas_budget_memory *mem)
{
    memory_samples++;
    return __real_janas_budget_memory(mem);
}

struct result {
    float logits[STEPS][VOCAB];
    int32_t tokens[DECODE];
};

static void check_file_mode(int fd, bool asynchronous)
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
    /* FileModeInformation is 16. The synchronous I/O mode bits are 0x10 and
       0x20, and FILE_NO_INTERMEDIATE_BUFFERING is 0x08. */
    CHECK(query((HANDLE)handle, &status, &mode, sizeof(mode),
                (FILE_INFORMATION_CLASS)16) == 0);
    CHECK(!(mode & 0x08));
    CHECK(!!(mode & 0x30) == !asynchronous);
}

static void check_slots(struct janas_llm_model *m, bool active)
{
    const uint32_t ids[EXPERTS] = {3, 0, 2, 1};
    for (unsigned l = 0; l < LAYERS; l++) {
        CHECK(m->j.layers[l].slot_bytes == sizes[l]);
        const uint8_t *slots[EXPERTS];
        CHECK(janas_expert_cache_fetch(m->cache, l, ids, EXPERTS, slots) == 0);
        for (unsigned i = 0; i < EXPERTS; i++) {
            uint64_t offset = 0;
            for (unsigned part = 0; part < 3; part++) {
                const struct janas_jns_matrix *mat = &m->j.layers[l].m[part];
                int iq4 = l == 0 || (l == 1 && part == 2);
                size_t block = iq4 ? 18 : 34;
                CHECK(mat->type == (iq4 ? JANAS_IQ4_NL : JANAS_Q8_0));
                CHECK(mat->offset == offset && mat->bytes == 2048 * block);
                offset += mat->bytes;
                const uint8_t *bytes = slots[i] + mat->offset;
                uint16_t scale =
                    active ? janas_fp32_to_fp16(
                                 (float)((ids[i] + 1) * (l + 1)) / 8.0f)
                           : 0;
                CHECK(bytes[0] == (scale & 255) && bytes[1] == (scale >> 8));
                for (uint64_t k = 2; k < mat->bytes; k++) {
                    int want = active && k < block ? (iq4 ? 0x88 : 1) : 0;
                    CHECK(bytes[k] == want);
                }
            }
            CHECK(offset == sizes[l]);
        }
    }
}

static void check_layout(const struct janas_llm_model *m, bool full,
                         bool overlap)
{
    struct janas_expert_cache *c = m->cache;
    CHECK(c->n_gfd == 1 && c->level == 3 && !c->n_virt);
    const char *ring = getenv("JANAS_URING");
    CHECK(ring && !!c->ring == (strcmp(ring, "1") == 0));
    check_file_mode(c->gfd[0], overlap);
    check_file_mode(c->fd, overlap);

    const unsigned count = full ? KEYS : PARTIAL;
    CHECK(janas_expert_cache_classes(c) == (full ? LAYERS : 1));
    CHECK(janas_expert_cache_holds_all(c, NULL, NULL) == full);
    CHECK(janas_expert_cache_slots(c) == count);
    CHECK(janas_expert_cache_request_max(c) == count);
    uint64_t arena_size;
    CHECK(janas_expert_cache_arena(c, &arena_size));
    CHECK(arena_size ==
          (uint64_t)(full ? EXACT : count * LARGE) + JANAS_ARENA_GUARD);
    for (int k = 0; k < (full ? LAYERS : 1); k++) {
        uint64_t slot_bytes;
        size_t slots, keys;
        CHECK(janas_expert_cache_class(c, k, &slot_bytes, &slots, &keys) == 0);
        CHECK(slot_bytes == sizes[full ? k : 2]);
        CHECK(slots == (full ? EXPERTS : count));
        CHECK(keys == (full ? EXPERTS : KEYS));
    }
    printf("  %s, %d classes, %u slots, arena %" PRIu64 " bytes\n",
           overlap ? "buffered overlapped" : "buffered synchronous",
           janas_expert_cache_classes(c), count, arena_size);
}

static void evaluate(struct janas_llm_model *m, bool full, bool overlap,
                     bool active, struct result *out)
{
    /* A missing output must not inherit the previous run's finite score. */
    memset(out, 0xff, sizeof(*out));
    CHECK(m && !m->gpu && !m->npu);
    /* Check the actual Windows mapping as well as the cache geometry. */
    const bool sparse = getenv("JANAS_PLE_SPARSE") == NULL;
    MEMORY_BASIC_INFORMATION info;
    CHECK(m->res_hole[0] && m->res_hole[0] < m->res_hole[1]);
    CHECK((m->resident_reservation != NULL) == sparse);
    CHECK(VirtualQuery((uint8_t *)m->resident + m->res_hole[0], &info,
                       sizeof info) != 0);
    CHECK(info.State == (sparse ? MEM_RESERVE : MEM_COMMIT));
    CHECK(m->n_layer == LAYERS && m->n_expert == EXPERTS &&
          m->n_vocab == VOCAB);
    CHECK(m->j.h.experts_bytes == EXACT && m->n_ctx == CTX_TOKENS);
    CHECK(m->k == 1 && m->k_use == 1 && !m->miss_skip);
    check_layout(m, full, overlap);

    /* Each of the four prompt tokens routes to a different expert in each
       layer. Greedy continuation exercises hits and, with 9 slots, eviction. */
    const int32_t prompt[EXPERTS] = {1, 2, 3, 4};
    CHECK(janas_llm_model_forward(m, prompt, EXPERTS, 0, out->logits[0], 1) ==
          0);
    struct janas_expert_cache *c = m->cache;
    struct janas_expert_cache_stats stats;
    janas_expert_cache_stats(c, &stats);
    CHECK(stats.misses == KEYS && stats.hits == 0 && stats.bytes_read == EXACT);
    CHECK(!!c->via_ring == !!c->ring);
    for (unsigned step = 0; step < DECODE; step++) {
        unsigned pos = EXPERTS + step;
        const float *prev = out->logits[pos - 1];
        unsigned best = 0;
        for (unsigned i = 1; i < VOCAB; i++)
            if (prev[i] > prev[best])
                best = i;
        CHECK(best == (active ? 1u : 0u));
        out->tokens[step] = best;
        CHECK(janas_llm_model_forward(m, out->tokens + step, 1, pos,
                                      out->logits[pos], 1) == 0);
    }
    for (unsigned step = 0; step < STEPS; step++) {
        for (unsigned i = 0; i < VOCAB; i++) {
            float score = out->logits[step][i];
            CHECK(active && i == 1 ? isfinite(score) && score > 0.0f
                                   : score == 0.0f);
        }
    }
    janas_expert_cache_stats(c, &stats);
    CHECK(stats.requests == KEYS + LAYERS * DECODE);
    CHECK(stats.misses == KEYS + (full ? 0u : 1u));
    CHECK(stats.hits == (unsigned)(LAYERS * DECODE) - (full ? 0u : 1u));
    CHECK(stats.bytes_read == EXACT + (full ? 0u : SMALL));

    /* Fetch all slot bytes in a non-monotone expert order. A swapped
       destination or a stale slot fails even if the logits look alike. */
    check_slots(m, active);
    janas_expert_cache_stats(c, &stats);
    CHECK(stats.requests == 2 * KEYS + LAYERS * DECODE);
    if (full)
        CHECK(stats.misses == KEYS && stats.hits == KEYS + LAYERS * DECODE);
    else
        CHECK(stats.misses > KEYS + 1);
    printf("  verified all expert matrix bytes (%" PRIu64 " misses, %" PRIu64
           " hits after verification)\n",
           stats.misses, stats.hits);
}

static void setting(const char *name, const char *value)
{
    CHECK(_putenv_s(name, value) == 0);
}

static void public_case(const char *path, uint64_t requested, bool guarded,
                        bool classes, bool overlap, bool active,
                        struct result *out)
{
    setting("JANAS_COMMIT_GUARD", guarded ? "1" : "0");
    setting("JANAS_EXPERT_CLASSES", classes ? "full" : "");
    setting("JANAS_GGUF_OVERLAPPED", overlap ? "1" : "0");
    struct janas_llm_params p;
    janas_llm_params_default(&p);
    p.n_ctx = CTX_TOKENS;
    p.no_mtp = p.no_preload = 1;
    p.mode = JANAS_LLM_MODE_ECO;
    p.kv_mode = JANAS_KV_8;
    p.cache_bytes = requested;
    p.reserve_bytes = 128u << 20;
    printf("public open: guard=%d classes=%s requested=%" PRIu64 " active=%d\n",
           guarded, classes ? "full" : "default", requested, active);
    janas_llm *llm = NULL;
    memory_samples = 0;
    int rc = janas_llm_open(path, &p, &llm);
    if (rc)
        fprintf(stderr, "%s\n", janas_llm_last_error());
    CHECK(rc == 0 && llm);
    CHECK(guarded ? memory_samples >= 2 : memory_samples == 0);
    const uint64_t budget = requested ? requested : (guarded ? EXACT : UNIFORM);
    CHECK(llm->cache_bytes == budget && llm->n_ctx == CTX_TOKENS);
    CHECK(janas_llm_kv_mode(llm) == JANAS_KV_8);
    evaluate(llm->m, classes && budget >= EXACT, overlap, active, out);
    janas_llm_close(llm);
}

static void low_level_case(const char *path, struct result *out)
{
    puts("low-level load: no_npu=1 without JANAS_NPU");
    setting("JANAS_COMMIT_GUARD", "0");
    setting("JANAS_EXPERT_CLASSES", "full");
    setting("JANAS_GGUF_OVERLAPPED", "1");
    setting("JANAS_NPU", "");
    const struct janas_llm_options opt = {
        .cache_bytes = EXACT,
        .n_ctx = CTX_TOKENS,
        .kv_mode = JANAS_KV_8,
        .n_compute = 1,
        .n_io = 2,
        .no_mtp = 1,
        .no_npu = 1,
    };
    char err[512] = {0};
    struct janas_llm_model *m =
        janas_llm_model_load(path, &opt, err, sizeof(err));
    if (!m)
        fprintf(stderr, "%s\n", err);
    evaluate(m, true, true, true, out);
    janas_llm_model_free(m);
}

static void same_result(const struct result *reference,
                        const struct result *out)
{
    CHECK(memcmp(reference->logits, out->logits, sizeof(out->logits)) == 0);
    CHECK(memcmp(reference->tokens, out->tokens, sizeof(out->tokens)) == 0);
}

int main(int argc, char **argv)
{
    CHECK(argc == 3);
    setvbuf(stdout, NULL, _IONBF, 0);
    struct result baseline = {0}, out = {0};

    setting("JANAS_PLE_SPARSE", "0");
    public_case(argv[1], EXACT - 1, false, false, false, true, &baseline);
    setting("JANAS_PLE_SPARSE", "");
    /* Keep the same explicit budget for all eight switch combinations. */
    for (int guarded = 0; guarded <= 1; guarded++)
        for (int classes = 0; classes <= 1; classes++)
            for (int overlap = 0; overlap <= 1; overlap++) {
                public_case(argv[1], EXACT, guarded, classes, overlap, true,
                            &out);
                same_result(&baseline, &out);
            }
    for (int overlap = 0; overlap <= 1; overlap++) {
        public_case(argv[1], EXACT - 1, true, true, overlap, true, &out);
        same_result(&baseline, &out);
    }
    public_case(argv[1], 0, false, true, true, true, &out);
    same_result(&baseline, &out);
    public_case(argv[1], 0, true, true, true, true, &out);
    same_result(&baseline, &out);
    public_case(argv[2], EXACT, true, true, true, false, &out);
    low_level_case(argv[1], &out);
    same_result(&baseline, &out);
    puts(
        "Combined GGUF integration: identical logits and tokens, zero-expert control differs");
    return 0;
}
