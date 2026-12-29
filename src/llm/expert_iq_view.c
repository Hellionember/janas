/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
#include "expert_iq_view.h"

#include <limits.h>
#include <string.h>

#include "quant.h"

/* IQ2 input blocks all have uint16_t alignment and an even stride. */
_Static_assert(_Alignof(struct janas_block_iq2xxs) == _Alignof(uint16_t),
               "IQ2_XXS alignment");
_Static_assert(_Alignof(struct janas_block_iq2xs) == _Alignof(uint16_t),
               "IQ2_XS alignment");
_Static_assert(_Alignof(struct janas_block_iq2s) == _Alignof(uint16_t),
               "IQ2_S alignment");

static int convertible(uint32_t type)
{
    return type == JANAS_IQ2_XXS || type == JANAS_IQ2_XS || type == JANAS_IQ2_S;
}

int janas_iq_view_plan(const struct janas_jns_layer *ly,
                       struct janas_iq_view *view)
{
    static const struct janas_jns_matrix no_planes[2];
    if (!ly || !view || !ly->slot_bytes || ly->slot_bytes > SIZE_MAX ||
        ly->slot_bytes % JANAS_JNS_ALIGN ||
        memcmp(ly->plane, no_planes, sizeof(no_planes)) ||
        ly->level_bytes[0] != ly->slot_bytes ||
        ly->level_bytes[1] != ly->slot_bytes ||
        ly->level_bytes[2] != ly->slot_bytes)
        return 0;

    if (!convertible(ly->m[0].type) && !convertible(ly->m[1].type) &&
        !convertible(ly->m[2].type))
        return 0;

    struct janas_iq_view plan = {0};
    const size_t block_bytes = sizeof(struct janas_block_iq2t);
    uint64_t end = 0;
    for (int p = 0; p < 3; p++) {
        const struct janas_jns_matrix *src = &ly->m[p];
        struct janas_jns_matrix *out = &plan.mx[p];
        if (!src->rows || !src->cols || src->type > INT_MAX ||
            src->type == JANAS_IQ2_T || src->type == JANAS_Q6_K_P ||
            src->type == JANAS_Q6_K_PN ||
            (src->type == JANAS_PTQ1_P && src->rows % 8) ||
            src->offset > ly->slot_bytes ||
            src->bytes > ly->slot_bytes - src->offset)
            return 0;
#if SIZE_MAX <= UINT32_MAX
        /* Bound the intermediate size_t product in janas_qtype_row_bytes. */
        if (src->cols > SIZE_MAX / 4)
            return 0;
#endif
        size_t row = janas_qtype_row_bytes((int)src->type, src->cols);
        if (!row || row > UINT64_MAX / src->rows ||
            (uint64_t)row * src->rows != src->bytes)
            return 0;
        for (int q = 0; q < p; q++) {
            const struct janas_jns_matrix *prev = &ly->m[q];
            if (src->offset < prev->offset + prev->bytes &&
                prev->offset < src->offset + src->bytes)
                return 0;
        }

        *out = *src;
        if (!convertible(src->type))
            continue;
        if (src->offset % _Alignof(uint16_t))
            return 0;
        /* Whole blocks per row were checked by janas_qtype_row_bytes. */
        uint64_t blocks = (uint64_t)src->rows * (src->cols / JANAS_QK);
        if (end > UINT64_MAX - 63)
            return 0;
        out->offset = (end + 63) / 64 * 64;
        if (blocks > (UINT64_MAX - out->offset) / block_bytes)
            return 0;
        out->type = JANAS_IQ2_T;
        out->bytes = blocks * block_bytes;
        end = out->offset + out->bytes;
    }

    if (end > SIZE_MAX - (JANAS_JNS_ALIGN - 1))
        return 0;
    plan.bytes =
        (end + JANAS_JNS_ALIGN - 1) / JANAS_JNS_ALIGN * JANAS_JNS_ALIGN;
    *view = plan;
    return 1;
}

int janas_iq_view_pack(const struct janas_jns_layer *ly,
                       const struct janas_iq_view *view, const uint8_t *raw,
                       uint8_t *dst, size_t capacity)
{
    struct janas_iq_view plan;
    if (!view || !raw || !dst || !janas_iq_view_plan(ly, &plan) ||
        plan.bytes != view->bytes ||
        memcmp(plan.mx, view->mx, sizeof(plan.mx)) || plan.bytes > capacity)
        return -1;

    uintptr_t from = (uintptr_t)raw, to = (uintptr_t)dst;
    if (from % _Alignof(uint16_t) || to % _Alignof(struct janas_block_iq2t) ||
        ly->slot_bytes > UINTPTR_MAX - from || plan.bytes > UINTPTR_MAX - to ||
        (to < from + ly->slot_bytes && from < to + plan.bytes))
        return -1;

    for (int p = 0; p < 3; p++) {
        const struct janas_jns_matrix *in = &ly->m[p];
        const struct janas_jns_matrix *out = &plan.mx[p];
        if (out->type != JANAS_IQ2_T)
            continue;
        size_t blocks = (size_t)(out->bytes / sizeof(struct janas_block_iq2t));
        janas_iq2_to_iq2t((int)in->type, raw + in->offset,
                          (struct janas_block_iq2t *)(dst + out->offset),
                          blocks);
    }
    return 0;
}
