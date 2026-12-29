/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
#include "llm/win_budget.h"
#include <stdio.h>
#if defined(_WIN64) && defined(__x86_64__)
#include <string.h>
#define M (1ull << 20)
#define CHECK(x)                                                               \
    do {                                                                       \
        if (!(x)) {                                                            \
            fprintf(stderr, "budget line %d: %s\n", __LINE__, #x);             \
            return 1;                                                          \
        }                                                                      \
    } while (0)
int main(void)
{
    struct janas_budget_memory mem = {32 * 1024 * M, 20 * 1024 * M,
                                      19 * 1024 * M};
    struct janas_budget_request q = {
        .ctx = 16384, .cache = 9 * 1024 * M, .full = 1};
    struct janas_budget_model m = {.resident = 12 * 1024 * M,
                                   .table = 10 * 1024 * M,
                                   .skip = 10 * 1024 * M,
                                   .kv = 216 * M,
                                   .qsa = 20 * M,
                                   .attention = 64 * M,
                                   .state = 128 * M,
                                   .scratch = 175 * M,
                                   .margin = 256 * M,
                                   .room = 11114905600ull,
                                   .grouped = 9437184000ull,
                                   .slot = 1085440,
                                   .keys = 10240,
                                   .least = 8};
    struct janas_budget_result r = {0};
    char err[256];
#define PLAN(s) janas_budget_plan(&mem, &m, &q, (s), &r, err, sizeof(err))
    CHECK(PLAN(1) == 0 && r.fits && r.sparse && r.grouped);
    CHECK(r.used == m.grouped && r.slots == 10240 && r.cache == q.cache);
    CHECK(r.reserve == mem.total / 5 && r.fixed == 2907 * M);
    CHECK(r.required == r.fixed + m.grouped + 4 * M + 16);
    uint64_t need = r.required + r.reserve;
    mem.ram = mem.commit = need;
    CHECK(PLAN(1) == 0 && r.fits);
    mem.ram--;
    CHECK(PLAN(1) == 0 && !r.fits && r.ram_short == 1 && !r.commit_short);
    CHECK(r.cache == q.cache);
    mem.ram++;
    mem.commit--;
    CHECK(PLAN(1) == 0 && !r.fits && r.commit_short == 1 && !r.ram_short);
    mem.commit++;
    CHECK(PLAN(0) == 0 && !r.sparse && !r.fits &&
          r.commit_short == m.skip + 2 * M + 16);
    q.cache = 0;
    CHECK(PLAN(1) == 0 && r.fits && r.cache == m.grouped && r.grouped);
    mem.ram--;
    CHECK(PLAN(1) == 0 && r.fits && !r.grouped && r.cache < m.grouped &&
          r.slots >= m.least);
    CHECK(r.required + r.reserve <= mem.ram);
    mem.ram = mem.commit = mem.total;
    q.cache = 9 * 1024 * M;
    q.full = 0;
    CHECK(PLAN(1) == 0 && r.fits && !r.grouped && r.slots == 8903 &&
          r.used == 8903 * m.slot);
    /* A pool can fit every raw slot at the exact byte total without
       rounding down to a whole number of the largest slots. */
    q.dynamic = 1;
    q.cache = m.grouped;
    CHECK(PLAN(1) == 0 && r.fits && !r.grouped && r.used == m.grouped &&
          r.slots == m.keys);
    q.cache--;
    CHECK(PLAN(1) == 0 && r.used == m.grouped - 4096 && r.slots < m.keys);
    q.cache = 0;
    CHECK(PLAN(1) == 0 && r.cache == m.grouped && r.used == m.grouped);
    q.hot_iq = 1;
    q.cache = m.grouped + 32 * 4096 + 17;
    CHECK(PLAN(1) == 0 && r.fits && r.used == m.grouped + 32 * 4096 &&
          r.slots == m.keys);
    q.dynamic = 0;
    q.cache = m.slot * m.least + 8 * 4096 + 256;
    CHECK(PLAN(1) == 0 && r.fits && r.slots == m.least &&
          r.used == m.slot * m.least + 8 * 4096);
    q.cache = m.room + 32 * 4096;
    CHECK(PLAN(1) == 0 && r.fits && r.used == q.cache && r.slots == m.keys);
    q.cache = m.room * 2;
    CHECK(PLAN(1) == 0 && r.fits &&
          r.used == (m.room + m.room / 7) / 4096 * 4096);
    q.full = q.dynamic = 1;
    CHECK(PLAN(1) == 0 && r.fits && r.grouped && r.used == m.grouped);
    q.full = q.dynamic = 0;
    /* No automatic increase over the ordinary room on a uniform model. */
    q.cache = 0;
    CHECK(PLAN(1) == 0 && r.fits && r.used == m.room);
    q.hot_iq = 0;
    q.full = 1;
    q.cache = m.grouped - 1;
    CHECK(PLAN(1) == 0 && r.fits && !r.grouped);
    q.cache = m.slot * m.least - 1;
    CHECK(PLAN(1) != 0);
    q.cache = m.slot * m.least;
    CHECK(PLAN(1) == 0 && r.fits && r.slots == m.least);
    q.cache = 0;
    q.reserve = 2 * 1024 * M;
    mem.commit = 0;
    CHECK(PLAN(1) == 0 && !r.fits && r.commit_short > 0);
    mem.commit = mem.total;
    mem.ram = 1;
    CHECK(PLAN(1) == 0 && !r.fits && r.ram_short > 0);
    mem.ram = mem.total;
    m.skip = 0;
    CHECK(PLAN(1) == 0 && !r.sparse && r.fits);
    q.reserve = UINT64_MAX;
    CHECK(PLAN(1) != 0);
    q.reserve = 0;
    m.scratch = UINT64_MAX;
    CHECK(PLAN(1) != 0);
    m.scratch = 0;
    m.slot = 0;
    CHECK(PLAN(1) != 0);
    m.slot = 1085440;
    mem.total = 0;
    CHECK(PLAN(1) != 0);
    puts("test_win_budget: ok");
    return 0;
}
#else
int main(void)
{
    puts("test_win_budget: Windows x64 only, skipped");
    return 0;
}
#endif
