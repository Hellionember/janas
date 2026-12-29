/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/* Check the tiny qwen4exp models made by generate.py. */
#include "llm/model_impl.h"
#include "llm/lamq.h"
#include "llm/ple_q1.h"
#include "llm/tokenizer.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

enum { width = 128, dm = 256, vocab = 257 };

static int check(const struct janas_llm_model *m, const float *logits,
                 size_t row, float first, float second, float first_tail,
                 float second_tail)
{
    for (size_t i = 0; i < dm; i++) {
        float want = 0.0f;
        if (i == 0)
            want = first;
        else if (i < 32)
            want = first_tail;
        else if (i == width)
            want = second;
        else if (i > width && i < width + 32)
            want = second_tail;
        if (m->ng_tab->type == JANAS_PLE_Q1_TYPE)
            want = (i < width ? first : second) * (i % 2 ? -1.0f : 1.0f);
        float got = m->ng_emb[row * dm + i];
        if (!isfinite(got) || fabsf(got - want) > 0.00002f) {
            fprintf(stderr, "PLE row %zu column %zu: got %.9g, expected %.9g\n",
                    row, i, got, want);
            return 1;
        }
    }

    /* PLE key and conv are zero. The first value coordinate is gated by
       1/2 and added to both empty streams. The final HC mean applies RMS
       normalization (epsilon 1) and another gate of 1/2. The only nonzero
       head row reads that coordinate. Allow for the Q8 products. */
    float gated = first / 2.0f;
    float expected = gated / (2.0f * sqrtf(1.0f + gated * gated / dm));
    if (!isfinite(logits[0]) || fabsf(logits[0] - expected) > 0.003f) {
        fprintf(stderr, "logit 0: got %.9g, expected %.9g\n", logits[0],
                expected);
        return 1;
    }
    for (size_t i = 1; i < vocab; i++) {
        if (logits[i] != 0.0f) {
            fprintf(stderr, "logit %zu: got %.9g, expected zero\n", i,
                    logits[i]);
            return 1;
        }
    }
    printf("PLE [%+.6f, %+.6f], logit[0]=%+.6f (ref %+.6f)\n", first, second,
           logits[0], expected);
    return 0;
}

#ifdef _WIN64
static PROCESS_MEMORY_COUNTERS_EX usage(void)
{
    PROCESS_MEMORY_COUNTERS_EX c = {.cb = sizeof c};
    if (!GetProcessMemoryInfo(GetCurrentProcess(),
                              (PROCESS_MEMORY_COUNTERS *)&c, sizeof c))
        exit(3);
    return c;
}

static int page(const void *p, DWORD state)
{
    MEMORY_BASIC_INFORMATION q;
    return VirtualQuery(p, &q, sizeof q) && q.State == state;
}

static int check_mapping(struct janas_llm_model *m, int ram,
                         PROCESS_MEMORY_COUNTERS_EX before)
{
    PROCESS_MEMORY_COUNTERS_EX after = usage();
    uint64_t first = m->res_hole[0], last = m->res_hole[1];
    int sparse = 0;
#ifdef __x86_64__
    const char *opt = getenv("JANAS_PLE_SPARSE"), *ne = getenv("JANAS_NPU");
    sparse = !ram && (!opt || atoi(opt) > 0) && ne && !strcmp(ne, "0") &&
             m->ng_tab->offset % JANAS_JNS_ALIGN == 0;
#else
    (void)ram;
#endif
    uint8_t *p = m->resident;
    if (!first || last <= first || last > m->j.h.resident_bytes ||
        (uintptr_t)p % JANAS_HUGE_PAGE ||
        (m->resident_reservation != NULL) != sparse || !page(p, MEM_COMMIT) ||
        !page(p + first - 1, MEM_COMMIT) ||
        (last < m->j.h.resident_bytes && !page(p + last, MEM_COMMIT)))
        return 1;
    for (uint64_t i = first; i < last; i += JANAS_JNS_ALIGN)
        if (!page(p + i, sparse ? MEM_RESERVE : MEM_COMMIT))
            return 1;
    printf("reserved=%llu private_delta=%lld working_set_delta=%lld\n",
           (unsigned long long)(sparse ? last - first : 0),
           (long long)after.PrivateUsage - (long long)before.PrivateUsage,
           (long long)after.WorkingSetSize - (long long)before.WorkingSetSize);
    return 0;
}
#endif

/* Ensure the continuation actually needs the saved n-gram history.
   With this fixture a different previous token selects a different row. */
static int check_replay(struct janas_llm_model *m, const int32_t tokens[3],
                        const float expected[3 * vocab])
{
    float one[vocab];
    for (unsigned i = 0; i < 3; i++)
        if (janas_llm_model_forward(m, tokens + i, 1, i, one, 1) ||
            memcmp(one, expected + i * vocab, sizeof one))
            return 1;
    const int32_t prefix[2] = {2, 1}, other[2] = {2, 2}, next = 1;
    if (janas_llm_model_forward(m, prefix, 2, 0, one, 0))
        return 1;
    struct janas_llm_state *saved = janas_llm_model_state_save(m, 2);
    if (!saved)
        return 1;
    float direct[vocab];
    int bad = janas_llm_model_forward(m, &next, 1, 2, direct, 1) ||
              janas_llm_model_forward(m, other, 2, 0, one, 0) ||
              janas_llm_model_forward(m, &next, 1, 2, one, 1) ||
              !memcmp(direct, one, sizeof one) ||
              janas_llm_model_state_load(m, saved) ||
              janas_llm_model_forward(m, &next, 1, 2, one, 1) ||
              memcmp(direct, one, sizeof one);
    janas_llm_state_free(saved);
    return bad;
}

static int verify(const char *path, int ram, int type, const char *output,
                  const char *reject)
{
    static const int cpus[] = {0};
    struct janas_llm_options opt = {
        .cache_bytes = 4u << 20,
        .n_ctx = 64,
        .compute_cpus = cpus,
        .n_compute = 1,
        .io_cpus = cpus,
        .n_io = 1,
        .ple_ram = ram,
        .no_mtp = 1,
    };
    char error[512] = {0};
#ifdef _WIN64
    PROCESS_MEMORY_COUNTERS_EX before = usage();
    void *base = NULL;
#endif
    struct janas_llm_model *model =
        janas_llm_model_load(path, &opt, error, sizeof(error));
    if (reject) {
        if (model) {
            fprintf(stderr, "accepted invalid fixture: %s\n", path);
            janas_llm_model_free(model);
            return 1;
        }
        printf("rejected: %s\n", error);
        return strstr(error, reject) == NULL;
    }
    if (!model) {
        fprintf(stderr, "load %s: %s\n", path, error);
        return 1;
    }
    int failed = 1;
    int q1 = type == JANAS_PLE_Q1_TYPE;
    int iq4nl = type == JANAS_IQ4_NL;
    if (!model->ng_tab || model->ng_tab->type != (uint32_t)type ||
        (model->ngl != NULL) != (type == JANAS_LAMQ_PLE) ||
        model->ng_dim != width || model->d_model != dm ||
        model->n_vocab != vocab || model->ple_ram != ram || model->gpu ||
        model->npu) {
        fprintf(stderr, "unexpected model geometry or PLE mode\n");
        goto done;
    }
    if (model->ng_tab->offset % JANAS_JNS_ALIGN != 0) {
        const struct janas_jns_tensor *n =
            janas_jns_tensor(&model->j, "blk.0.ple_norm_conv.weight");
        float prefix[2 * dm];
        uint64_t start = model->j.h.resident_offset;
        if (!n || n->bytes != sizeof(prefix) || n->offset < start ||
            n->offset % JANAS_JNS_ALIGN ||
            n->offset + n->bytes != model->ng_tab->offset ||
            janas_jns_pread(&model->j, prefix, sizeof(prefix), n->offset) ||
            memcmp(model->resident + (n->offset - start), prefix,
                   sizeof(prefix)) ||
            model->res_hole[0] != n->offset - start + JANAS_JNS_ALIGN) {
            fprintf(stderr, "lost tensor on shared PLE page\n");
            goto done;
        }
    }
#ifdef _WIN64
    base = model->resident_reservation;
    if (check_mapping(model, ram, before)) {
        fprintf(stderr, "unexpected page layout\n");
        goto done;
    }
#endif
    printf("Loaded type %d, %s, %llu rows\n", type, ram ? "RAM" : "file",
           (unsigned long long)model->ng_tab->dims[1]);
    struct janas_tokenizer *tokenizer =
        janas_tokenizer_create(&model->j, error, sizeof(error));
    if (!tokenizer) {
        fprintf(stderr, "tokenizer: %s\n", error);
        goto done;
    }
    const char prompt[] = "a<eos>a";
    int32_t tokens[3];
    long count = janas_tokenizer_encode(tokenizer, prompt, sizeof(prompt) - 1,
                                        1, tokens, 3);
    janas_tokenizer_destroy(tokenizer);
    if (count != 3 || tokens[0] != 1 || tokens[1] != 0 || tokens[2] != 1) {
        fprintf(stderr, "expected token IDs [1, 0, 1] from %s\n", prompt);
        goto done;
    }
    float logits[3 * vocab];
    if (janas_llm_model_forward(model, tokens, 2, 0, logits, 1) != 0) {
        fprintf(stderr, "forward of two tokens failed\n");
        goto done;
    }
    /* Constant LM4 centroid times scale and sqrt(width) is the DC term.
       Bucket 1's sign bit 0 is negative. The hashes for the pair of heads
       select (4095,4096), then (4096,4097), followed by (4095,4096). */
    const float a = q1      ? -0.5f
                    : iq4nl ? -22.0f / 32.0f
                            : -0.128395036f * 0.5f * sqrtf(width);
    const float b = q1      ? 2.0f
                    : iq4nl ? 69.0f / 32.0f
                            : 0.388048291f * 0.5f * sqrtf(width);
    const float c = q1      ? -4.0f
                    : iq4nl ? -127.0f / 16.0f
                            : -2.73258948f * 0.25f * sqrtf(width);
    const float tail = iq4nl ? 1.0f / 32.0f : 0.0f;
    if (check(model, logits, 0, a, b, tail, tail) ||
        check(model, logits + vocab, 1, b, c, tail, 2 * tail))
        goto done;
    if (janas_llm_model_forward(model, tokens + 2, 1, 2, logits + 2 * vocab,
                                1) != 0) {
        fprintf(stderr, "single-token continuation failed\n");
        goto done;
    }
    if (check(model, logits + 2 * vocab, 0, a, b, tail, tail))
        goto done;
    if (check_replay(model, tokens, logits)) {
        fprintf(stderr,
                "token-by-token replay or n-gram state restore failed\n");
        goto done;
    }
    FILE *f = fopen(output, "wbx");
    if (!f) {
        perror(output);
        goto done;
    }
    failed = fwrite(logits, 1, sizeof logits, f) != sizeof logits;
    failed |= fclose(f) != 0;
done:
    janas_llm_model_free(model);
#ifdef _WIN64
    if (base && !page(base, MEM_FREE)) {
        fprintf(stderr, "reservation still live after free\n");
        return 1;
    }
#endif
    return failed;
}

int main(int argc, char **argv)
{
    const char *ram_env = getenv("JANAS_PLE_RAM");
    if (argc != 4 || !ram_env ||
        (strcmp(ram_env, "0") && strcmp(ram_env, "1"))) {
        fprintf(
            stderr,
            "set JANAS_PLE_RAM=0 or 1. usage: %s fixture lamq|iq4nl|q1 output.bin or fixture reject substring\n",
            argv[0]);
        return 2;
    }
    if (!strcmp(argv[2], "reject"))
        return verify(argv[1], 0, 0, NULL, argv[3]);
    int type = !strcmp(argv[2], "q1")      ? JANAS_PLE_Q1_TYPE
               : !strcmp(argv[2], "iq4nl") ? JANAS_IQ4_NL
               : !strcmp(argv[2], "lamq")  ? JANAS_LAMQ_PLE
                                           : -1;
    if (type < 0)
        return 2;
    return verify(argv[1], atoi(ram_env), type, argv[3], NULL);
}
