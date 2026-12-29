/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/* Linked with two GNU --wrap hooks. Private, generated data only. */
#include "janas/llm.h"
#include "llm/kv_format.h"
#include "llm/ple_win.h"
#include "llm/win_budget.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x)                                                               \
    do {                                                                       \
        if (!(x)) {                                                            \
            fprintf(stderr, "admission line %d: %s (%s)\n", __LINE__, #x,      \
                    janas_llm_last_error());                                   \
            exit(1);                                                           \
        }                                                                      \
    } while (0)
static struct janas_budget_memory snapshot;
static int unavailable, fail_reserve, pressure, samples, attempts;
int __wrap_janas_budget_memory(struct janas_budget_memory *mem)
{
    samples++;
    *mem = snapshot;
    if (pressure && samples > 1)
        mem->commit = 0;
    return unavailable ? -1 : 0;
}
uint8_t *__real_janas_ple_reserve(const struct janas_jns *j,
                                  const struct janas_jns_tensor *t, uint64_t a,
                                  uint64_t b, void **base);
uint8_t *__wrap_janas_ple_reserve(const struct janas_jns *j,
                                  const struct janas_jns_tensor *t, uint64_t a,
                                  uint64_t b, void **base)
{
    attempts++;
    *base = NULL;
    return fail_reserve ? NULL : __real_janas_ple_reserve(j, t, a, b, base);
}
static void check(const char *path, struct janas_llm_params *p,
                  const char *reason)
{
    samples = attempts = 0;
    janas_llm *llm = NULL;
    int rc = janas_llm_open(path, p, &llm);
    if (reason) {
        CHECK(rc != 0 && !llm && strstr(janas_llm_last_error(), reason));
        printf("refused: %s\n", reason);
    } else {
        CHECK(!rc && llm);
        CHECK(janas_llm_kv_mode(llm) == JANAS_KV_8);
        janas_llm_close(llm);
        puts("opened and closed");
    }
}
int main(int argc, char **argv)
{
    CHECK(argc == 2);
    struct janas_budget_request q = {.ctx = 64,
                                     .kv_mode = JANAS_KV_8,
                                     .cache = 4u << 20,
                                     .reserve = 128u << 20};
    struct janas_budget_model m;
    struct janas_budget_result r, o;
    char err[256] = "";
    struct janas_jns j;
    CHECK(!janas_jns_open(argv[1], &j, err, sizeof err));
    /* Hooks simulate headroom. Restrict this driver to the tiny fixture. */
    CHECK(j.h.n_layer == 1 && j.h.n_expert == 1 && j.h.d_model == 256);
    CHECK(j.h.resident_bytes <= (16u << 20) && j.h.experts_bytes < (1u << 20));
    CHECK(!janas_budget_model(&j, &q, &m, err, sizeof err));
    janas_jns_close(&j);
    snapshot.total = snapshot.ram = snapshot.commit = 32ull << 30;
    CHECK(!janas_budget_plan(&snapshot, &m, &q, 1, &r, err, sizeof err));
    CHECK(!janas_budget_plan(&snapshot, &m, &q, 0, &o, err, sizeof err));
    CHECK(r.sparse && o.required > r.required);
    struct janas_llm_params p;
    janas_llm_params_default(&p);
    p.n_ctx = q.ctx;
    p.cache_bytes = q.cache;
    p.reserve_bytes = q.reserve;
    p.no_mtp = 1;
    p.no_preload = 1;
    p.mode = JANAS_LLM_MODE_ECO;
    uint64_t lim = r.required + r.reserve;
    snapshot.ram = snapshot.commit = lim;
    _putenv_s("JANAS_COMMIT_GUARD", "0");
    _putenv_s("JANAS_EXPERT_DYNAMIC", "1");
    check(argv[1], &p, "JANAS_COMMIT_GUARD");
    CHECK(!samples && !attempts);
    _putenv_s("JANAS_EXPERT_DYNAMIC", "0");
    _putenv_s("JANAS_HOT_IQ", "1");
    check(argv[1], &p, "JANAS_COMMIT_GUARD");
    CHECK(!samples && !attempts);
    _putenv_s("JANAS_HOT_IQ", "0");
    check(argv[1], &p, NULL);
    CHECK(!samples);
    _putenv_s("JANAS_COMMIT_GUARD", "1");
    _putenv_s("JANAS_EXPERT_DYNAMIC", "auto");
    check(argv[1], &p, "JANAS_EXPERT_DYNAMIC");
    CHECK(!samples && !attempts);
    _putenv_s("JANAS_EXPERT_DYNAMIC", "");
    /* An explicit KV choice must survive the transition from preflight
       to the API. Reject a conflict before sampling or reserving. */
    _putenv_s("JANAS_KV", "8");
    p.kv_mode = JANAS_KV_FP16;
    check(argv[1], &p, "JANAS_KV");
    CHECK(!samples && !attempts);
    p.kv_mode = JANAS_KV_8;
    check(argv[1], &p, NULL);
    CHECK(samples && attempts == 1);
    p.kv_mode = JANAS_KV_AUTO;
    check(argv[1], &p, NULL);
    CHECK(samples && attempts == 1);
    _putenv_s("JANAS_KV", "");
    snapshot.ram--;
    check(argv[1], &p, "RAM");
    CHECK(samples && !attempts);
    snapshot.ram++;
    snapshot.commit--;
    check(argv[1], &p, "Commit");
    CHECK(samples && !attempts);
    snapshot.commit++;
    unavailable = 1;
    check(argv[1], &p, "counters");
    CHECK(!attempts);
    unavailable = 0;
    check(argv[1], &p, NULL);
    CHECK(attempts == 1);
    pressure = 1;
    check(argv[1], &p, "before expert cache");
    CHECK(samples == 2 && attempts == 1);
    pressure = 0;
    fail_reserve = 1;
    check(argv[1], &p, "fallback");
    CHECK(attempts == 1 && samples >= 2);
    snapshot.ram = snapshot.commit = o.required + o.reserve;
    check(argv[1], &p, NULL);
    CHECK(attempts == 1 && samples >= 2);
    fail_reserve = 0;
    _putenv_s("JANAS_PLE_SPARSE", "0");
    snapshot.ram = snapshot.commit = lim;
    check(argv[1], &p, "RAM");
    CHECK(!attempts);
    _putenv_s("JANAS_PLE_SPARSE", "");
    p.n_ctx++;
    check(argv[1], &p, "no truncation");
    CHECK(!attempts);
    p.n_ctx--;
    _putenv_s("JANAS_GPU", "1");
    check(argv[1], &p, "JANAS_GPU");
    CHECK(!attempts);
    _putenv_s("JANAS_GPU", "0");
    _putenv_s("JANAS_NPU", "invalid");
    check(argv[1], &p, "JANAS_NPU");
    _putenv_s("JANAS_NPU", "0");
    _putenv_s("JANAS_MISS_SKIP", "0.1");
    check(argv[1], &p, "miss skipping");
    _putenv_s("JANAS_MISS_SKIP", "0");
    _putenv_s("JANAS_COMMIT_GUARD", "bad");
    check(argv[1], &p, "JANAS_COMMIT_GUARD");
    _putenv_s("JANAS_COMMIT_GUARD", "1");
    p.draft_path = "deliberately-absent";
    check(argv[1], &p, "draft");
    p.draft_path = NULL;
    _putenv_s("JANAS_LANGFIX", "unused");
    check(argv[1], &p, "JANAS_LANGFIX");
    CHECK(!attempts);
    _putenv_s("JANAS_LANGFIX", "");
    _putenv_s("JANAS_ANA_MODE", "1");
    check(argv[1], &p, "JANAS_ANA_MODE");
    CHECK(!attempts);
    _putenv_s("JANAS_ANA_MODE", "");
    p.cache_bytes = 0;
    check(argv[1], &p, NULL);
    CHECK(attempts == 1);
    puts("CPU admission: ok");
    return 0;
}
