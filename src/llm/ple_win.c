/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/* ple_win.c - keep disk-only pages out of the system commit charge. */
#ifdef _WIN64
#include "ple_win.h"
#include "expert_cache.h"
#include "lamq.h"
#include "quant.h"
#include "ple_q1.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

/* The JNS parser bounds individual tensors, but does not rule out aliases.
   Only skip whole pages belonging exclusively to the terminal table.
   Check the loader's skip too: a read must never span a reserved page. */
int janas_ple_eligible(const struct janas_jns *j,
                       const struct janas_jns_tensor *table, uint64_t first,
                       uint64_t last)
{
    const uint64_t page = JANAS_JNS_ALIGN, off = j->h.resident_offset,
                   size = j->h.resident_bytes;
    if (!table ||
        (table->type != JANAS_LAMQ_PLE && table->type != JANAS_IQ4_NL &&
         table->type != JANAS_PLE_Q1_TYPE) ||
        strcmp(j->h.arch, "qwen4exp") ||
        strcmp(table->name, "per_layer_token_embd.weight") ||
        size > SIZE_MAX - JANAS_HUGE_PAGE || off > UINT64_MAX - size ||
        off % page || size % page || first % page || !first || first >= last ||
        last > size || table->offset != off + first ||
        table->bytes > size - first || size - first - table->bytes >= page ||
        last != first + table->bytes / page * page)
        return 0;
    int found = 0;
    for (uint64_t i = 0; i < j->h.n_tensor; i++) {
        const struct janas_jns_tensor *t = &j->tensors[i];
        if (t == table)
            found = 1;
        else if (t->offset < off || t->offset > table->offset ||
                 t->bytes > table->offset - t->offset ||
                 !strcmp(t->name, table->name))
            return 0;
    }
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return found && info.dwPageSize == JANAS_JNS_ALIGN;
}

uint8_t *janas_ple_reserve(const struct janas_jns *j,
                           const struct janas_jns_tensor *table, uint64_t first,
                           uint64_t last, void **base)
{
    *base = NULL;
    const char *e = getenv("JANAS_PLE_SPARSE");
    if ((e && atoi(e) <= 0) || !janas_ple_eligible(j, table, first, last))
        return NULL;

    size_t bytes = j->h.resident_bytes;
    uint8_t *raw =
        VirtualAlloc(NULL, bytes + JANAS_HUGE_PAGE, MEM_RESERVE, PAGE_NOACCESS);
    if (!raw)
        return NULL;
    uint8_t *p = raw + (-(uintptr_t)raw & (JANAS_HUGE_PAGE - 1));
    /* last can start a final partial page, including its padding. */
    if (!VirtualAlloc(p, first, MEM_COMMIT, PAGE_READWRITE) ||
        (last < bytes &&
         !VirtualAlloc(p + last, bytes - last, MEM_COMMIT, PAGE_READWRITE))) {
        janas_ple_release(raw);
        return NULL;
    }
    if (e)
        fprintf(stderr, "janas: disk PLE: %llu bytes reserved without commit\n",
                (unsigned long long)(last - first));
    *base = raw;
    return p;
}

void janas_ple_release(void *base)
{
    VirtualFree(base, 0, MEM_RELEASE);
}
#endif
