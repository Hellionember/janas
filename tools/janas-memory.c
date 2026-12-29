/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <inttypes.h>
#include <string.h>
#if defined(_WIN64) && defined(__x86_64__)
#include "llm/chat.h"
#include "llm/expert_hot.h"
#include "llm/jns.h"
#include "llm/kv_format.h"
#include "llm/win_budget.h"
#define MIB UINT64_C(1048576)
static void help(FILE *f)
{
    fputs("Usage: janas-memory <path> [--ctx N] [--reserve-mib N]\n"
          "       [--cache-mib N|auto] [--kv 8|16|k8v4|fp16|bf16]\n"
          "       [--classes full|off] [--json]\n\n"
          "Estimate one Windows x64 CPU session with disk PLE, IQ_FAST off,\n"
          "no MTP or GPU. No inference. Defaults are 16384 tokens, automatic\n"
          "reserve and cache, KV 8 and standard slots. JANAS_KV,\n"
          "JANAS_EXPERT_CLASSES and JANAS_PLE_SPARSE are honored.\n"
          "With JANAS_COMMIT_GUARD=1 use JANAS_GPU=0 and JANAS_NPU=0.\n"
          "JANAS_EXPERT_DYNAMIC=1 or JANAS_HOT_IQ=1 requires this guard\n"
          "and a GGUF. The estimate includes extra index memory.\n"
          "Exit status: 0 estimated fit, 3 defer, 2 invalid or unknown.\n",
          f);
}
static int number(const char *s, uint64_t max, uint64_t *v)
{
    uint64_t n = 0;
    if (!s || !*s)
        return -1;
    for (; *s; s++) {
        unsigned d;
        if (*s < '0' || *s > '9')
            return -1;
        d = (unsigned)(*s - '0');
        if (n > (max - d) / 10)
            return -1;
        n = n * 10 + d;
    }
    *v = n;
    return 0;
}
static const char *layout(const struct janas_budget_result *r,
                          const struct janas_budget_request *q)
{
    if (r->grouped)
        return "full";
    return q->dynamic ? "paged-dynamic" : "paged-fixed";
}

static uint64_t hot_limit(const struct janas_budget_result *r,
                          const struct janas_budget_request *q,
                          const struct janas_budget_model *m)
{
    if (!q->hot_iq || r->grouped)
        return 0;
    uint64_t full = q->dynamic && m->grouped ? m->grouped : m->room;
    uint64_t cap = janas_ec_hot_limit(r->used, full);
    return cap / JANAS_JNS_ALIGN * JANAS_JNS_ALIGN;
}

static void result_json(const struct janas_budget_result *r,
                        const struct janas_budget_request *q,
                        const struct janas_budget_model *m)
{
    if (q->dynamic || q->hot_iq)
        printf("{\"planned_layout\":\"%s\",\"hot_iq_ceiling_bytes\":%" PRIu64
               ",",
               layout(r, q), hot_limit(r, q, m));
    else
        putchar('{');
    printf("\"reserve_bytes\":%" PRIu64 ",\"fixed_bytes\":%" PRIu64
           ",\"cache_bytes\":%" PRIu64 ",\"used_bytes\":%" PRIu64
           ",\"slots\":%" PRIu64 ",\"required_bytes\":%" PRIu64
           ",\"ram_short_bytes\":%" PRIu64 ",\"commit_short_bytes\":%" PRIu64
           ",\"grouped\":%s,\"sparse\":%s,\"fits\":%s}",
           r->reserve, r->fixed, r->cache, r->used, r->slots, r->required,
           r->ram_short, r->commit_short, r->grouped ? "true" : "false",
           r->sparse ? "true" : "false", r->fits ? "true" : "false");
}
static double gib(uint64_t bytes)
{
    return (double)bytes / (1024.0 * MIB);
}

static void result_text(const char *name, const struct janas_budget_result *r,
                        const struct janas_budget_request *q,
                        const struct janas_budget_model *m)
{
    const char *kind = r->grouped ? "exact sizes" : "standard";
    if (q->dynamic || q->hot_iq)
        kind = layout(r, q);
    printf("\n%s  %s\n", name, r->fits ? "ESTIMATED FIT" : "DEFER");
    printf("  Fixed %.2f GiB   Cache allocation %.2f GiB   Total %.2f GiB\n"
           "  Cache budget %.2f GiB   Slots %" PRIu64 "   Layout %s\n"
           "  Keep free %.2f GiB   Minimum available %.2f GiB\n",
           gib(r->fixed), gib(r->required - r->fixed), gib(r->required),
           gib(r->cache), r->slots, kind, gib(r->reserve),
           gib(r->required + r->reserve));
    if (q->dynamic || q->hot_iq)
        printf("  Weight limit %" PRIu64 " bytes   Hot IQ ceiling %" PRIu64
               " bytes within this limit\n",
               r->used, hot_limit(r, q, m));
    if (r->ram_short)
        printf("  RAM short by %.2f GiB (%" PRIu64 " bytes)\n",
               gib(r->ram_short), r->ram_short);
    if (r->commit_short)
        printf("  Commit short by %.2f GiB (%" PRIu64 " bytes)\n",
               gib(r->commit_short), r->commit_short);
}

int main(int argc, char **argv)
{
    struct janas_budget_request q = {0};
    struct janas_budget_memory mem = {0};
    struct janas_budget_model m = {0};
    struct janas_budget_result sparse = {0}, ordinary = {0};
    struct janas_jns j;
    const char *path = NULL, *e;
    char err[512] = {0};
    int json = 0, selected, i, seen = 0;
    uint64_t n;
    q.ctx = 16384;
    q.kv_mode = JANAS_KV_8;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i], *v;
        int bit = 0;
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            help(stdout);
            return 0;
        }
        if (!strcmp(a, "--json")) {
            if (seen & 1)
                goto invalid;
            seen |= 1;
            json = 1;
            continue;
        }
        if (a[0] != '-') {
            if (path)
                goto invalid;
            path = a;
            continue;
        }
        if (!strcmp(a, "--ctx"))
            bit = 2;
        else if (!strcmp(a, "--reserve-mib"))
            bit = 4;
        else if (!strcmp(a, "--cache-mib"))
            bit = 8;
        else if (!strcmp(a, "--kv"))
            bit = 16;
        else if (!strcmp(a, "--classes"))
            bit = 32;
        else
            goto invalid;
        if ((seen & bit) || ++i >= argc)
            goto invalid;
        seen |= bit;
        v = argv[i];
        if (bit == 2) {
            if (number(v, UINT32_MAX, &n) || !n)
                goto invalid;
            q.ctx = (uint32_t)n;
        } else if (bit == 4 || bit == 8) {
            if (bit == 8 && !strcmp(v, "auto"))
                n = 0;
            else if (number(v, UINT64_MAX / MIB, &n))
                goto invalid;
            if (bit == 4)
                q.reserve = n * MIB;
            else
                q.cache = n * MIB;
        } else if (bit == 16) {
            if ((q.kv_mode = janas_kv_mode_parse(v)) < 0)
                goto invalid;
        } else {
            if (!strcmp(v, "full"))
                q.full = 1;
            else if (!strcmp(v, "off"))
                q.full = 0;
            else
                goto invalid;
        }
    }
    if (!path || !*path)
        goto invalid;
    const char *guard = getenv("JANAS_COMMIT_GUARD");
    const char *mode_error =
        janas_budget_experts(guard && !strcmp(guard, "1"), &q);
    if (mode_error) {
        fprintf(stderr, "%s\n", mode_error);
        return 2;
    }
    if (guard && strcmp(guard, "0")) {
        if (strcmp(guard, "1")) {
            fputs("JANAS_COMMIT_GUARD must be 0 or 1\n", stderr);
            return 2;
        }
        const char *why =
            janas_budget_profile(0, (seen & 16) ? q.kv_mode : JANAS_KV_AUTO);
        if (why) {
            fprintf(stderr, "commit guard: %s\n", why);
            return 2;
        }
        e = getenv("JANAS_EXPERT_CLASSES");
        if ((seen & 32) && e && q.full != !strcmp(e, "full")) {
            fputs("JANAS_EXPERT_CLASSES conflicts with --classes\n", stderr);
            return 2;
        }
    }
    if ((e = getenv("JANAS_KV"))) {
        int mode = janas_kv_mode_parse(e);
        if (mode < 0)
            goto invalid;
        if ((seen & 16) && q.kv_mode != JANAS_KV_AUTO && mode != q.kv_mode) {
            fputs("JANAS_KV conflicts with --kv. Choose one KV mode.\n",
                  stderr);
            return 2;
        }
        q.kv_mode = mode;
    }
    if (!(seen & 32) && (e = getenv("JANAS_EXPERT_CLASSES")) && *e) {
        if (!strcmp(e, "full"))
            q.full = 1;
        else if (!strcmp(e, "off"))
            q.full = 0;
        else
            goto invalid;
    }
    e = getenv("JANAS_PLE_SPARSE");
    if (e && strcmp(e, "0") && strcmp(e, "1"))
        goto invalid;
    selected = !(e && !strcmp(e, "0"));
    if (janas_jns_open(path, &j, err, sizeof err)) {
        fprintf(stderr, "metadata: %s\n", err);
        return 2;
    }
    /* A matching vision sidecar can enlarge the text prefill block too. */
    q.min_block = janas_api_picture_block(path);
    if (janas_budget_model(&j, &q, &m, err, sizeof err)) {
        janas_jns_close(&j);
        fprintf(stderr, "model: %s\n", err);
        return 2;
    }
    janas_jns_close(&j);
    if (janas_budget_memory(&mem)) {
        fprintf(stderr, "memory counters unavailable\n");
        return 2;
    }
    if (janas_budget_plan(&mem, &m, &q, 1, &sparse, err, sizeof err) ||
        janas_budget_plan(&mem, &m, &q, 0, &ordinary, err, sizeof err)) {
        fprintf(stderr, "budget: %s\n", err);
        return 2;
    }
    if (!m.skip)
        selected = 0;
    if (json) {
        printf(
            "{\"estimate_only\":true,\"scope\":\"one CPU session, disk PLE, IQ_FAST off, no MTP or GPU\",\"context_tokens\":%" PRIu32
            ",\"requested_reserve_bytes\":%" PRIu64
            ",\"requested_cache_bytes\":%" PRIu64
            ",\"kv\":\"%s\",\"classes\":\"%s\",\"physical_total_bytes\":%" PRIu64
            ",\"physical_available_bytes\":%" PRIu64
            ",\"commit_available_bytes\":%" PRIu64
            ",\"components\":{\"resident_bytes\":%" PRIu64
            ",\"table_bytes\":%" PRIu64 ",\"skip_bytes\":%" PRIu64
            ",\"kv_bytes\":%" PRIu64 ",\"qsa_bytes\":%" PRIu64
            ",\"attention_bytes\":%" PRIu64 ",\"state_bytes\":%" PRIu64
            ",\"scratch_bytes\":%" PRIu64 ",\"margin_bytes\":%" PRIu64
            ",\"room_bytes\":%" PRIu64 ",\"grouped_bytes\":%" PRIu64
            ",\"slot_bytes\":%" PRIu64 ",\"total_slots\":%" PRIu64
            ",\"slots_per_request\":%" PRIu64
            "},\"sparse_available\":%s,\"selected\":\"%s\",\"sparse\":",
            q.ctx, q.reserve, q.cache, janas_kv_mode_name(m.kv_mode),
            q.full ? "full" : "off", mem.total, mem.ram, mem.commit, m.resident,
            m.table, m.skip, m.kv, m.qsa, m.attention, m.state, m.scratch,
            m.margin, m.room, m.grouped, m.slot, m.keys, m.least,
            m.skip ? "true" : "false", selected ? "sparse" : "ordinary");
        if (m.skip)
            result_json(&sparse, &q, &m);
        else
            printf("null");
        if (q.dynamic || q.hot_iq)
            printf(",\"cache_index_allowance_bytes\":%" PRIu64, m.page_indices);
        if (q.dynamic)
            printf(",\"expert_dynamic_requested\":true");
        if (q.hot_iq)
            printf(",\"hot_iq_requested\":true");
        printf(",\"ordinary\":");
        result_json(&ordinary, &q, &m);
        puts("}");
    } else {
        puts("Windows CPU memory estimate for one Qwen4-HC session\n"
             "Disk PLE, no MTP, IQ_FAST, GPU or NPU. No model was run.");
        if (q.dynamic || q.hot_iq)
            printf(
                "Page options requested: dynamic=%d hot IQ=%d. Slots assume "
                "the largest expert unless all fit. A ceiling does not guarantee IQ2 use.\n",
                q.dynamic, q.hot_iq);
        printf("Context %" PRIu32 " tokens   KV %s   Cache %s   Classes %s\n",
               q.ctx, janas_kv_mode_name(m.kv_mode),
               q.cache ? "manual" : "auto",
               q.full ? "full if feasible" : "off");
        printf(
            "RAM %.2f GiB available of %.2f GiB   Commit %.2f GiB available\n",
            gib(mem.ram), gib(mem.total), gib(mem.commit));
        printf(
            "\nResident region %.2f GiB   PLE table %.2f GiB   Eligible pages %.2f GiB\n",
            gib(m.resident), gib(m.table), gib(m.skip));
        printf("Context and attention %.2f GiB   Recurrent state %.2f GiB\n"
               "Workspace %.2f GiB   Runtime allowance %.2f GiB\n",
               gib(m.kv + m.qsa + m.attention), gib(m.state), gib(m.scratch),
               gib(m.margin));
        printf("All %" PRIu64 " slots occupy %.2f GiB with standard spacing",
               m.keys, gib(m.room));
        if (m.grouped)
            printf(" or %.2f GiB with exact sizes", gib(m.grouped));
        puts(".");
        if (m.skip)
            result_text("Sparse", &sparse, &q, &m);
        else
            puts("Sparse allocation unavailable (no eligible PLE span).");
        result_text("Ordinary", &ordinary, &q, &m);
        printf("\nSelected path: %s%s\n", selected ? "sparse" : "ordinary",
               e && !strcmp(e, "0") ? " (JANAS_PLE_SPARSE=0)" : "");
        puts("Availability can change. Run the guard at load time.");
    }
    return (selected ? sparse.fits : ordinary.fits) ? 0 : 3;
invalid:
    fprintf(stderr, "Invalid or unsupported argument or environment value.\n");
    help(stderr);
    return 2;
}
#else
int main(void)
{
    fputs("janas-memory supports Windows x86-64 only.\n", stderr);
    return 2;
}
#endif
