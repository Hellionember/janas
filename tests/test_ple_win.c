/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/* test_ple_win.c - check the actual states, not process-wide estimates. */
#include <stdio.h>
#ifdef _WIN64
#include "llm/expert_cache.h"
#include "llm/lamq.h"
#include "llm/ple_win.h"
#include "llm/quant.h"
#include "llm/ple_q1.h"

#include <windows.h>
#include <string.h>

enum { PAGE = JANAS_JNS_ALIGN, FIRST = 3 * PAGE, LAST = FIRST + 16 * PAGE };

static int page(void *p, DWORD state, void *owner)
{
    MEMORY_BASIC_INFORMATION q;
    return VirtualQuery(p, &q, sizeof q) == sizeof q && q.State == state &&
           (state == MEM_FREE || q.AllocationBase == owner);
}

static int check(struct janas_jns *j, uint64_t a, uint64_t b, int expect)
{
    void *base = NULL;
    uint8_t *p = janas_ple_reserve(j, &j->tensors[1], a, b, &base);
    if (!p)
        return expect || base != NULL;
    int bad = !expect || !base || (uintptr_t)p % JANAS_HUGE_PAGE ||
              !page(p, MEM_COMMIT, base) ||
              !page(p + FIRST - 1, MEM_COMMIT, base);
    for (size_t i = FIRST; i < LAST; i += PAGE)
        bad |= !page(p + i, MEM_RESERVE, base);
    if (expect && j->h.resident_bytes > LAST)
        bad |= !page(p + LAST, MEM_COMMIT, base);
    if (!bad) {
        memset(p, 0x5a, FIRST);
        if (j->h.resident_bytes > LAST)
            memset(p + LAST, 0xa5, PAGE);
    }
    janas_ple_release(base);
    return bad || !page(base, MEM_FREE, NULL);
}

int main(void)
{
    struct janas_jns_tensor t[2] = {
        {.name = "token_embd.weight", .offset = PAGE, .bytes = FIRST},
        {.name = "per_layer_token_embd.weight",
         .type = JANAS_LAMQ_PLE,
         .offset = PAGE + FIRST,
         .bytes = LAST - FIRST}};
    struct janas_jns j = {.h = {.arch = "qwen4exp",
                                .n_tensor = 2,
                                .resident_offset = PAGE,
                                .resident_bytes = LAST},
                          .tensors = t};
    int bad = 0;
    unsetenv("JANAS_PLE_SPARSE");
    t[1].type = JANAS_PLE_Q1_TYPE;
    bad += check(&j, FIRST, LAST, 1);
    t[1].type = JANAS_IQ4_NL;
    bad += check(&j, FIRST, LAST, 1);
    j.h.arch[0] = 'x';
    bad += check(&j, FIRST, LAST, 0);
    j.h.arch[0] = 'q';
    t[1].type = JANAS_LAMQ_PLE;
    bad += check(&j, FIRST, LAST, 1);
    setenv("JANAS_PLE_SPARSE", "0", 1);
    bad += check(&j, FIRST, LAST, 0);
    setenv("JANAS_PLE_SPARSE", "1", 1);
    t[1].bytes += 173;
    j.h.resident_bytes += PAGE;
    bad += check(&j, FIRST, LAST, 1);
    bad += check(&j, FIRST - PAGE, LAST, 0);
    bad += check(&j, FIRST, LAST - PAGE, 0);
    bad += check(&j, LAST, LAST, 0);
    t[0].bytes++;
    bad += check(&j, FIRST, LAST, 0); /* another tensor uses the first page */
    t[0].bytes--;
    t[1].offset++;
    bad += check(&j, FIRST, LAST, 0);
    t[1].offset--;
    j.h.resident_bytes += PAGE;
    bad += check(&j, FIRST, LAST, 0); /* not a terminal table */
    j.h.resident_bytes -= PAGE;
    t[1].type = 0;
    bad += check(&j, FIRST, LAST, 0);
    t[1].type = JANAS_LAMQ_PLE;
    t[1].bytes = UINT64_MAX;
    bad += check(&j, FIRST, LAST, 0);
    printf("test_ple_win: %s (%d failures)\n", bad ? "FAILED" : "ok", bad);
    return bad != 0;
}
#else
int main(void)
{
    puts("test_ple_win: skipped (Win64 only)");
    return 0;
}
#endif
