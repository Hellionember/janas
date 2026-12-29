/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/*
 * ple_win.h - CPU resident storage with a disk-only n-gram table.
 * On Win64, untouched malloc pages still consume system commit.
 */
#ifndef JANAS_LLM_PLE_WIN_H
#define JANAS_LLM_PLE_WIN_H

#ifdef _WIN64
#include "jns.h"

/* Check the same terminal layout and Windows page size without
   reserving an address range. Independent of JANAS_PLE_SPARSE. */
int janas_ple_eligible(const struct janas_jns *j,
                       const struct janas_jns_tensor *table, uint64_t first,
                       uint64_t last);

/* [first, last) is the loader's actual skip, relative to the resident
   region. NULL leaves no reservation and asks for the usual allocator.
   On success release *base, never the aligned working pointer. */
uint8_t *janas_ple_reserve(const struct janas_jns *j,
                           const struct janas_jns_tensor *table, uint64_t first,
                           uint64_t last, void **base);
void janas_ple_release(void *base);
#endif

#endif
