/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Synthetic checks for the opt-in Q5_K output-head prefetch. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/pool.h"
#include "llm/matvec.h"
#include "llm/quant.h"

#define ENV "JANAS_Q5K_HEAD_PREFETCH"
enum { COLS = 2048, NB = COLS / JANAS_QK, ROWS = 9 };
static int failures;
#define CHECK(c, msg)                                                        \
    do {                                                                     \
        if (!(c)) {                                                          \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);   \
            failures++;                                                      \
        }                                                                    \
    } while (0)

/* The selection test needs only dimensions. No worker is ever handed a
   248320-row task backed by a smaller allocation. */
static void dispatch(void)
{
    struct janas_matvec_task t = {
        .type = JANAS_Q5_K, .rows = 248320, .cols = COLS, .n_vec = 1};
    const char *off[] = {"0", "", "01", "true", "1x"};
    unsetenv(ENV);
    CHECK(!janas_matvec_q5k_head_enabled(&t), "unset must decline");
    for (size_t i = 0; i < sizeof(off) / sizeof(off[0]); ++i) {
        CHECK(setenv(ENV, off[i], 1) == 0, "setenv failed");
        CHECK(!janas_matvec_q5k_head_enabled(&t), "only exact 1 enables");
    }
    CHECK(setenv(ENV, "1", 1) == 0, "setenv failed");
    CHECK(janas_matvec_q5k_head_enabled(&t) == (janas_use_vnni() == 1),
          "unexpected decision for full head on active kernel");
    struct janas_matvec_task bad = t;
    bad.type = JANAS_Q4_K;
    CHECK(!janas_matvec_q5k_head_enabled(&bad), "wrong type accepted");
    bad = t;
    bad.rows--;
    CHECK(!janas_matvec_q5k_head_enabled(&bad), "wrong row count accepted");
    bad = t;
    bad.cols -= JANAS_QK;
    CHECK(!janas_matvec_q5k_head_enabled(&bad), "wrong column count accepted");
    bad = t;
    bad.n_vec = 2;
    CHECK(!janas_matvec_q5k_head_enabled(&bad), "multiple vectors accepted");
    bad.n_vec = 0;
    CHECK(!janas_matvec_q5k_head_enabled(&bad), "implicit vector accepted");
}

static void short_rows(struct janas_pool *pool)
{
    CHECK(janas_q5k_head_prefetch_available() == (janas_use_vnni() == 1),
          "availability does not match active AVX-VNNI");
    if (!janas_q5k_head_prefetch_available()) {
        puts("short Q5_K rows: SKIP (active kernel is not AVX-VNNI)");
        return;
    }
    /* The reference kernel may issue its stock prefetch past the last row. */
    struct janas_block_q5k w[(ROWS + 3) * NB];
    struct janas_block_q8k x[NB];
    float input[COLS], reference[ROWS], actual[ROWS];
    unsigned char *p = (unsigned char *)w;
    for (size_t i = 0; i < sizeof(w); ++i)
        p[i] = (unsigned char)(i * 73u + i / 7u);
    for (size_t i = 0; i < (ROWS + 3) * NB; ++i) {
        w[i].d = janas_fp32_to_fp16(0.001f);
        w[i].dmin = janas_fp32_to_fp16(0.0005f);
    }
    for (size_t i = 0; i < COLS; ++i)
        input[i] = (float)((int)(i % 31) - 15) / 16.0f;
    janas_q8k_quantize(input, x, COLS);
    janas_dot_rows(JANAS_Q5_K, w, NB * sizeof(*w), x, NB, ROWS, reference);
    struct janas_matvec_task tiny = {.type = JANAS_Q5_K,
                                      .w = w, .x = x, .y = actual,
                                      .rows = ROWS, .cols = COLS, .n_vec = 1};
    for (size_t i = 0; i < ROWS; i++)
        actual[i] = NAN;
    CHECK(!janas_matvec_q5k_head_prefetch(pool, &tiny), "accepted tiny head");
    for (size_t i = 0; i < ROWS; i++)
        CHECK(isnan(actual[i]), "declined task changed output");
    /* Split leaves a tail shorter than the prefetch distance and also tests
       a chunk whose available rows extend beyond the chunk. */
    janas_q5k_head_prefetch_rows(w, x, 4, ROWS, actual);
    janas_q5k_head_prefetch_rows(w + 4 * NB, x, ROWS - 4, ROWS - 4,
                                 actual + 4);
    CHECK(reference[0] != 0.0f, "synthetic input produced a trivial result");
    for (size_t i = 0; i < ROWS; ++i) {
        CHECK(isfinite(reference[i]) && isfinite(actual[i]), "nonfinite result");
        CHECK(memcmp(&reference[i], &actual[i], sizeof(float)) == 0,
              "prefetch result differs bitwise from active CPU kernel");
    }
    for (size_t r = ROWS - 3; r < ROWS; r++) {
        actual[r] = NAN;
        janas_q5k_head_prefetch_rows(w + r * NB, x, 1, ROWS - r, actual + r);
        CHECK(memcmp(reference + r, actual + r, sizeof(float)) == 0,
              "last three rows changed on a short chunk");
    }
}

int main(void)
{
    struct janas_pool *pool = janas_pool_create(1, NULL);
    if (!pool) {
        fputs("cannot create pool\n", stderr);
        return 1;
    }
    dispatch();
    short_rows(pool);
    janas_pool_destroy(pool);
    printf("test_q5k_head: %s (%s)\n", failures ? "FAILED" : "ok",
           janas_q4k_kernel_name());
    return failures ? 1 : 0;
}
