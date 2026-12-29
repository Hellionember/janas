/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
#include "expert_iq_view.h"

#include <limits.h>
#include <string.h>

#include "quant.h"

#if defined(_WIN64) && defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>

#include "iq2s_grid.h"
#include "iq2xs_grid.h"
#include "iq2xxs_grid.h"
#endif

/* IQ2 input blocks all have uint16_t alignment and an even stride. */
_Static_assert(_Alignof(struct janas_block_iq2xxs) == _Alignof(uint16_t),
               "IQ2_XXS alignment");
_Static_assert(_Alignof(struct janas_block_iq2xs) == _Alignof(uint16_t),
               "IQ2_XS alignment");
_Static_assert(_Alignof(struct janas_block_iq2s) == _Alignof(uint16_t),
               "IQ2_S alignment");

/* These products only use distinct input and output buffers. Decode
   all four entries of a group together while building a disposable
   view. The ordinary and in-place IQ_FAST converters are unchanged. */
#if defined(_WIN64) && defined(__x86_64__) && defined(__GNUC__)
/* A group has four grid entries, four sign bytes and two scale nibbles.
   The callers inline this with a fixed type. */
__attribute__((target("avx2,bmi2"), always_inline)) static inline __m256i
pack_group(int type, const void *src, struct janas_block_iq2t *dst, int g)
{
    const uint64_t *grid;
    unsigned i0, i1, i2, i3;
    uint32_t signs;
    if (type == JANAS_IQ2_XXS) {
        const struct janas_block_iq2xxs *x = src;
        uint64_t q;
        memcpy(&q, x->qs + 4 * g, sizeof(q));
        const uint32_t indices = (uint32_t)q;
        signs = (uint32_t)(q >> 32);
        dst->sc[g] = (uint8_t)((signs >> 28) * 0x11u);
        grid = iq2xxs_grid;
        i0 = indices & 0xff;
        i1 = (indices >> 8) & 0xff;
        i2 = (indices >> 16) & 0xff;
        i3 = indices >> 24;
    } else if (type == JANAS_IQ2_XS) {
        const struct janas_block_iq2xs *x = src;
        uint64_t q;
        memcpy(&q, x->qs + 4 * g, sizeof(q));
        signs = (uint32_t)_pext_u64(q, UINT64_C(0xfe00fe00fe00fe00));
        dst->sc[g] = x->scales[g];
        grid = iq2xs_grid;
        i0 = (unsigned)q & 0x1ff;
        i1 = (unsigned)(q >> 16) & 0x1ff;
        i2 = (unsigned)(q >> 32) & 0x1ff;
        i3 = (unsigned)(q >> 48) & 0x1ff;
    } else {
        const struct janas_block_iq2s *x = src;
        const uint8_t *low = x->qs + 4 * g;
        const unsigned high = x->qh[g];
        memcpy(&signs, low + JANAS_QK / 8, sizeof(signs));
        dst->sc[g] = x->scales[g];
        grid = iq2s_grid;
        i0 = low[0] | ((high << 8) & 0x300);
        i1 = low[1] | ((high << 6) & 0x300);
        i2 = low[2] | ((high << 4) & 0x300);
        i3 = low[3] | ((high << 2) & 0x300);
    }

    if (type != JANAS_IQ2_S) {
        /* Put the low 28 bits into four seven-bit fields. The XOR fold
           leaves each byte's parity in bit zero of that byte. */
        signs = _pdep_u32(signs, UINT32_C(0x7f7f7f7f));
        uint32_t parity = signs ^ (signs >> 4);
        parity ^= parity >> 2;
        parity ^= parity >> 1;
        signs |= (parity & UINT32_C(0x01010101)) << 7;
    }
    memcpy(dst->sg + 4 * g, &signs, sizeof(signs));

    const __m256i magnitudes = _mm256_setr_epi64x(
        (long long)grid[i0], (long long)grid[i1], (long long)grid[i2],
        (long long)grid[i3]);
    /* The high nibbles of 8, 25 and 43 are the codes 0, 1 and 2. */
    return _mm256_and_si256(_mm256_srli_epi16(magnitudes, 4),
                            _mm256_set1_epi8(3));
}

__attribute__((target("avx2,bmi2"), always_inline)) static inline void
pack_blocks(int type, size_t stride, const uint8_t *restrict src,
            struct janas_block_iq2t *restrict dst, size_t n)
{
    for (; n; n--, src += stride, dst++) {
        for (int h = 0; h < 2; h++) {
            int g = 4 * h;
            const __m256i c0 = pack_group(type, src, dst, g);
            const __m256i c1 = pack_group(type, src, dst, g + 1);
            const __m256i c2 = pack_group(type, src, dst, g + 2);
            const __m256i c3 = pack_group(type, src, dst, g + 3);
            /* Byte i packs weight i of each of the half's four groups. */
            const __m256i q = _mm256_or_si256(
                _mm256_or_si256(c0, _mm256_slli_epi16(c1, 2)),
                _mm256_or_si256(_mm256_slli_epi16(c2, 4),
                                _mm256_slli_epi16(c3, 6)));
            memcpy(dst->qs + 32 * h, &q, sizeof(q));
        }
        memcpy(&dst->d, src, sizeof(dst->d));
        dst->pad = 0;
    }
}

__attribute__((target("avx2,bmi2"))) static void
pack_avx2_bmi2(int type, const void *src, struct janas_block_iq2t *dst, size_t n)
{
    if (type == JANAS_IQ2_XXS)
        pack_blocks(JANAS_IQ2_XXS, sizeof(struct janas_block_iq2xxs), src,
                    dst, n);
    else if (type == JANAS_IQ2_XS)
        pack_blocks(JANAS_IQ2_XS, sizeof(struct janas_block_iq2xs), src, dst, n);
    else
        pack_blocks(JANAS_IQ2_S, sizeof(struct janas_block_iq2s), src, dst, n);
}
#endif

static void pack_iq2(int type, const void *src, struct janas_block_iq2t *dst,
                     size_t n)
{
#if defined(_WIN64) && defined(__x86_64__) && defined(__GNUC__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2")) {
        pack_avx2_bmi2(type, src, dst, n);
        return;
    }
#endif
    janas_iq2_to_iq2t(type, src, dst, n);
}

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
        pack_iq2((int)in->type, raw + in->offset,
                 (struct janas_block_iq2t *)(dst + out->offset), blocks);
    }
    return 0;
}
