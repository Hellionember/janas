/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/expert_iq_view.h"
#include "llm/quant.h"

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

enum {
    SLOT_BYTES = 2 * JANAS_JNS_ALIGN,
    ROWS = 3,
    BLOCKS = 2,
    COLS = BLOCKS * JANAS_QK
};

static struct janas_jns_layer make_layer(int gate, int up, int down)
{
    struct janas_jns_layer ly = {
        .slot_bytes = SLOT_BYTES,
        .level_bytes = {SLOT_BYTES, SLOT_BYTES, SLOT_BYTES},
    };
    const int types[] = {gate, up, down};
    /* Direct GGUF reads start at the page; the gate tensor need not. */
    const uint64_t offsets[] = {1120, 4096, 6144};
    for (int p = 0; p < 3; p++)
        ly.m[p] = (struct janas_jns_matrix){
            .type = (uint32_t)types[p],
            .rows = ROWS,
            .cols = COLS,
            .offset = offsets[p],
            .bytes = ROWS * janas_qtype_row_bytes(types[p], COLS),
        };
    return ly;
}

static void test_products(int up_type)
{
    struct janas_jns_layer ly = make_layer(JANAS_IQ2_XXS, up_type, JANAS_IQ2_S);
    _Alignas(64) uint8_t raw[SLOT_BYTES], dst[JANAS_JNS_ALIGN + 1];
    uint8_t original[SLOT_BYTES];
    struct janas_iq_view view;
    memset(raw, 0x71, sizeof(raw));
    memset(dst, 0x55, sizeof(dst));

    for (int p = 0; p < 3; p++) {
        const struct janas_jns_matrix *src = &ly.m[p];
        size_t block_bytes = janas_qtype_block_size((int)src->type);
        for (int b = 0; b < ROWS * BLOCKS; b++) {
            uint8_t *block = raw + src->offset + (size_t)b * block_bytes;
            uint16_t scale = janas_fp32_to_fp16((float)(1 + p * 8 + b));
            memset(block, 0, block_bytes);
            memcpy(block, &scale, sizeof(scale));
            block[2] = (uint8_t)(1 + p * 8 + b);
        }
    }
    memcpy(original, raw, sizeof(raw));

    CHECK(janas_iq_view_plan(&ly, &view) == 1);
    CHECK(view.bytes == JANAS_JNS_ALIGN);
    CHECK(view.mx[0].offset == 0);
    CHECK(view.mx[2].offset == (up_type == JANAS_IQ3_S ? 704 : 1408));
    CHECK(janas_iq_view_pack(&ly, &view, raw, dst, view.bytes) == 0);
    CHECK(dst[JANAS_JNS_ALIGN] == 0x55);
    CHECK(memcmp(original, raw, sizeof(raw)) == 0);

    float activations[COLS];
    struct janas_block_q8k x[BLOCKS];
    for (size_t i = 0; i < COLS; i++)
        activations[i] = (float)(1 + i % 11);
    janas_q8k_quantize(activations, x, COLS);
    for (int p = 0; p < 3; p++) {
        const struct janas_jns_matrix *src = &ly.m[p], *out = &view.mx[p];
        const uint8_t *base = dst;
        if (p == JANAS_JNS_UP && up_type == JANAS_IQ3_S) {
            CHECK(memcmp(out, src, sizeof(*out)) == 0);
            base = raw;
        } else {
            CHECK(out->type == JANAS_IQ2_T);
            CHECK(out->rows == ROWS && out->cols == COLS);
            size_t block_bytes = sizeof(struct janas_block_iq2t);
            CHECK(out->bytes == ROWS * BLOCKS * block_bytes);
        }
        float expected[ROWS], actual[ROWS];
        janas_dot_rows((int)src->type, raw + src->offset, src->bytes / ROWS, x,
                       BLOCKS, ROWS, expected);
        janas_dot_rows((int)out->type, base + out->offset, out->bytes / ROWS, x,
                       BLOCKS, ROWS, actual);
        for (int r = 0; r < ROWS; r++)
            CHECK(expected[r] != 0.0f);
        CHECK(memcmp(expected, actual, sizeof(expected)) == 0);
    }
}

/* Compare every alignment supported by both converters within a 32-byte
   vector. Verify all bytes, including scales, padding and untouched gaps. */
static void test_packed_bytes(void)
{
    struct janas_jns_layer ly =
        make_layer(JANAS_IQ2_XXS, JANAS_IQ2_XS, JANAS_IQ2_S);
    struct janas_iq_view view;
    _Alignas(64) uint8_t raw[SLOT_BYTES + 32], dst[JANAS_JNS_ALIGN + 32];
    _Alignas(64) uint8_t ref[sizeof(dst)];
    uint8_t before[sizeof(raw)];
    uint32_t state = UINT32_C(1317167);

    CHECK(janas_iq_view_plan(&ly, &view) && view.bytes == JANAS_JNS_ALIGN);
    for (unsigned trial = 0; trial < 256; trial++) {
        unsigned src_shift = 2 * (trial % 16), dst_shift = 2 * (trial / 16);
        for (size_t i = 0; i < sizeof(raw); i++) {
            state = state * UINT32_C(1664525) + UINT32_C(1013904223);
            raw[i] = (uint8_t)(state >> 24);
        }
        memcpy(before, raw, sizeof(raw));
        memset(ref, 0x9b, sizeof(ref));
        memset(dst, 0x9b, sizeof(dst));
        for (int p = 0; p < 3; p++) {
            const struct janas_jns_matrix *src = &ly.m[p];
            uint8_t *base = ref + dst_shift + view.mx[p].offset;
            janas_iq2_to_iq2t((int)src->type, raw + src_shift + src->offset,
                              (struct janas_block_iq2t *)base, ROWS * BLOCKS);
        }
        CHECK(janas_iq_view_pack(&ly, &view, raw + src_shift, dst + dst_shift,
                                 (size_t)view.bytes) == 0);
        CHECK(!memcmp(before, raw, sizeof(raw)));
        CHECK(!memcmp(ref, dst, sizeof(dst)));
    }
}

static void test_page_rounding(void)
{
    struct janas_jns_layer ly =
        make_layer(JANAS_IQ2_XXS, JANAS_IQ3_S, JANAS_IQ3_XXS);
    struct janas_iq_view view;
    ly.m[0].cols = JANAS_QK;
    ly.m[0].rows = 37;
    ly.m[0].bytes = 37 * sizeof(struct janas_block_iq2xxs);
    CHECK(janas_iq_view_plan(&ly, &view) == 1);
    CHECK(view.bytes == JANAS_JNS_ALIGN);
    ly.m[0].rows++;
    ly.m[0].bytes += sizeof(struct janas_block_iq2xxs);
    CHECK(janas_iq_view_plan(&ly, &view) == 1);
    CHECK(view.bytes == 2 * JANAS_JNS_ALIGN);
}

static void test_invalid_plan(void)
{
    const struct janas_jns_layer good =
        make_layer(JANAS_IQ2_XXS, JANAS_IQ3_S, JANAS_IQ2_S);
    struct janas_jns_layer ly;
    struct janas_iq_view view;
    CHECK(janas_iq_view_plan(NULL, &view) == 0);
    CHECK(janas_iq_view_plan(&good, NULL) == 0);

    ly = make_layer(JANAS_IQ3_XXS, JANAS_IQ3_S, JANAS_IQ3_S);
    CHECK(janas_iq_view_plan(&ly, &view) == 0);
    ly = make_layer(JANAS_IQ2_XXS, JANAS_IQ2_T, JANAS_IQ2_S);
    CHECK(janas_iq_view_plan(&ly, &view) == 0);

    ly = good;
    ly.plane[1].type = JANAS_Q6_K_P;
    CHECK(janas_iq_view_plan(&ly, &view) == 0);
    ly = good;
    ly.level_bytes[0] -= JANAS_JNS_ALIGN;
    CHECK(janas_iq_view_plan(&ly, &view) == 0);
    ly = good;
    ly.m[0].offset++;
    CHECK(janas_iq_view_plan(&ly, &view) == 0);
    ly = good;
    ly.m[0].cols--;
    CHECK(janas_iq_view_plan(&ly, &view) == 0);
    ly = good;
    ly.m[0].bytes--;
    CHECK(janas_iq_view_plan(&ly, &view) == 0);
    ly = good;
    ly.m[1].offset = ly.m[0].offset + 2;
    CHECK(janas_iq_view_plan(&ly, &view) == 0);
    ly = good;
    ly.m[2].offset = UINT64_MAX - 1;
    CHECK(janas_iq_view_plan(&ly, &view) == 0);
    ly = good;
    ly.m[2].offset = ly.slot_bytes - ly.m[2].bytes;
    CHECK(janas_iq_view_plan(&ly, &view) == 1);
    ly.m[2].offset += 2;
    CHECK(janas_iq_view_plan(&ly, &view) == 0);

    ly = good;
    ly.slot_bytes = UINT64_MAX & ~(uint64_t)(JANAS_JNS_ALIGN - 1);
    for (int p = 0; p < 3; p++)
        ly.level_bytes[p] = ly.slot_bytes;
    ly.m[1].type = JANAS_Q8_0;
    ly.m[1].rows = UINT32_MAX;
    ly.m[1].cols = UINT32_MAX & ~UINT32_C(31);
    CHECK(janas_iq_view_plan(&ly, &view) == 0);
}

static void test_invalid_pack(void)
{
    struct janas_jns_layer ly =
        make_layer(JANAS_IQ2_XXS, JANAS_IQ3_S, JANAS_IQ2_S);
    struct janas_iq_view good, bad;
    _Alignas(64) uint8_t raw[SLOT_BYTES + 1], dst[JANAS_JNS_ALIGN + 1];
    memset(raw, 0, sizeof(raw));
    memset(dst, 0x69, sizeof(dst));
    CHECK(janas_iq_view_plan(&ly, &good) == 1);
    const size_t cap = (size_t)good.bytes;
    CHECK(janas_iq_view_pack(NULL, &good, raw, dst, cap) == -1);
    CHECK(janas_iq_view_pack(&ly, NULL, raw, dst, cap) == -1);
    CHECK(janas_iq_view_pack(&ly, &good, NULL, dst, cap) == -1);
    CHECK(janas_iq_view_pack(&ly, &good, raw, NULL, cap) == -1);
    CHECK(janas_iq_view_pack(&ly, &good, raw, dst, cap - 1) == -1);
    CHECK(janas_iq_view_pack(&ly, &good, raw + 1, dst, cap) == -1);
    CHECK(janas_iq_view_pack(&ly, &good, raw, dst + 1, cap) == -1);
    CHECK(janas_iq_view_pack(&ly, &good, raw, raw + JANAS_JNS_ALIGN, cap) ==
          -1);
    bad = good;
    bad.bytes--;
    CHECK(janas_iq_view_pack(&ly, &bad, raw, dst, cap) == -1);
    bad = good;
    bad.mx[2].offset = 0;
    CHECK(janas_iq_view_pack(&ly, &bad, raw, dst, cap) == -1);
    bad = good;
    bad.mx[1].type = JANAS_IQ2_T;
    CHECK(janas_iq_view_pack(&ly, &bad, raw, dst, cap) == -1);
    ly.m[1].offset += 2;
    CHECK(janas_iq_view_pack(&ly, &good, raw, dst, cap) == -1);
    for (size_t i = 0; i < sizeof(dst); i++)
        CHECK(dst[i] == 0x69);
    for (size_t i = 0; i < sizeof(raw); i++)
        CHECK(raw[i] == 0);
}

int main(void)
{
    test_products(JANAS_IQ2_XS);
    test_products(JANAS_IQ3_S);
    test_packed_bytes();
    test_page_rounding();
    test_invalid_plan();
    test_invalid_pack();
    puts("test_expert_iq_view: ok");
    return 0;
}
