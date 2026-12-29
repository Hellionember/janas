/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/* Profile checks for the Qwen4-HC Q1_0 PLE table. No model payloads. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/gguf.h"
#include "llm/jns.h"
#include "llm/ple_q1.h"

static int failures;

#define CHECK(c, label)                                                        \
    do {                                                                       \
        if (!(c)) {                                                            \
            fprintf(stderr, "FAIL %d: %s\n", __LINE__, label);                 \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static void put(uint8_t **at, const void *value, size_t len)
{
    memcpy(*at, value, len);
    *at += len;
}

static void put32(uint8_t **at, uint32_t v)
{
    put(at, &v, sizeof(v));
}

static void put64(uint8_t **at, uint64_t v)
{
    put(at, &v, sizeof(v));
}

static void putstr(uint8_t **at, const char *s)
{
    put64(at, strlen(s));
    put(at, s, strlen(s));
}

static void check_gguf(const char *label, const char *arch, const char *name,
                       uint32_t nd, uint64_t width, uint64_t rows,
                       uint64_t offset, uint64_t payload, int valid)
{
    uint8_t *head = calloc(1, 256);
    if (!head)
        exit(2);
    uint8_t *at = head;
    put(&at, "GGUF", 4);
    put32(&at, 3);
    put64(&at, 1);
    put64(&at, arch != NULL);
    if (arch) {
        putstr(&at, "general.architecture");
        put32(&at, 8);
        putstr(&at, arch);
    }
    putstr(&at, name);
    put32(&at, nd);
    put64(&at, width);
    if (nd >= 2)
        put64(&at, rows);
    if (nd == 3)
        put64(&at, 1);
    put32(&at, 41);
    put64(&at, offset);

    size_t hdr = (size_t)(at - head);
    uint64_t data_start = (hdr + 31) / 32 * 32;
    struct janas_gguf parsed;
    char err[128];
    int rc = janas_gguf_parse(head, hdr, data_start + payload, &parsed, err,
                              sizeof(err));
    CHECK(rc == (valid ? 0 : -1), label);
    if (rc == 0) {
        CHECK(parsed.t[0].bytes == 36, "GGUF two rows occupy 36 bytes");
        janas_gguf_free(&parsed);
    } else if (rc == 1) {
        free(head);
    }
}

static void check_jns(const char *label, const char *arch,
                      const struct janas_jns_tensor *tensor, uint32_t up_type,
                      int valid)
{
    uint8_t prefix[8192] = {0};
    struct janas_jns_layer ly = {
        .slot_bytes = 4096,
        .level_bytes = {4096, 4096, 4096},
        .m =
            {
                [JANAS_JNS_UP] = {.type = up_type,
                                  .rows = 1,
                                  .cols = 128,
                                  .bytes = up_type == 41 ? 18 : 72},
                [JANAS_JNS_DOWN] = {.type = 20,
                                    .rows = 1,
                                    .cols = 128,
                                    .offset = 256,
                                    .bytes = 72},
            },
    };
    struct janas_jns_header h = {
        .version = JANAS_JNS_VERSION,
        .header_bytes = JANAS_JNS_ALIGN,
        .file_bytes = 16384,
        .n_layer = 1,
        .n_expert = 1,
        .n_expert_used = 1,
        .layer_table_offset = 4096,
        .expert_table_offset = 4096 + sizeof(ly),
        .expert_sums_offset = 4096 + sizeof(ly) + 8,
        .tensor_dir_offset = 4096 + sizeof(ly) + 16,
        .n_tensor = 1,
        .metadata_offset = 4096 + sizeof(ly) + 16 + sizeof(*tensor),
        .metadata_bytes = 8,
        .resident_offset = 8192,
        .resident_bytes = 36,
        .experts_offset = 12288,
        .experts_bytes = 4096,
    };
    memcpy(h.magic, JANAS_JNS_MAGIC, 8);
    snprintf(h.arch, sizeof(h.arch), "%s", arch);
    memcpy(prefix + h.layer_table_offset, &ly, sizeof(ly));
    memcpy(prefix + h.expert_table_offset, &h.experts_offset, 8);
    memcpy(prefix + h.tensor_dir_offset, tensor, sizeof(*tensor));
    h.tables_checksum =
        janas_fnv1a(prefix + h.layer_table_offset,
                    h.metadata_offset - h.layer_table_offset, JANAS_FNV_INIT);
    h.metadata_checksum = janas_crc32(0, prefix + h.metadata_offset, 8);
    h.header_checksum = janas_fnv1a(&h, sizeof(h), JANAS_FNV_INIT);
    memcpy(prefix, &h, sizeof(h));

    struct janas_jns parsed;
    char err[128];
    int rc = janas_jns_parse(prefix, sizeof(prefix), h.file_bytes, &parsed, err,
                             sizeof(err));
    CHECK(rc == (valid ? 0 : -1), label);
    if (rc == 0) {
        const struct janas_jns_tensor *t =
            janas_jns_tensor(&parsed, "per_layer_token_embd.weight");
        CHECK(t && t->bytes == 36 && t->type == 41, "JNS Q1_0 entry");
        janas_jns_close(&parsed);
    }
}

static void test_decode(void)
{
    /* FP16 0x3e00 = 1.5. Set bits 0, 7, 9 and 127. */
    const uint8_t row[18] = {0x00, 0x3e, 0x81, 0x02, [17] = 0x80};
    float out[130] = {[0] = 9.0f, [129] = 9.0f};
    janas_ple_q1_decode(row, out + 1);
    for (unsigned i = 0; i < 128; i++) {
        float want = (i == 0 || i == 7 || i == 9 || i == 127) ? 1.5f : -1.5f;
        CHECK(out[i + 1] == want, "Q1_0 scale and LSB-first signs");
    }
    CHECK(out[0] == 9.0f && out[129] == 9.0f, "Q1_0 writes only 128 floats");
    CHECK(janas_qtype_row_bytes(41, 128) == 0, "Q1_0 is not a matrix type");
}

int main(void)
{
    const char *table = "per_layer_token_embd.weight";
    check_gguf("standalone qwen4exp", "qwen4exp", table, 2, 128, 2, 0, 36, 1);
    check_gguf("split part with no architecture", NULL, table, 2, 128, 2, 0, 36,
               1);
    check_gguf("wrong architecture", "qwen3next", table, 2, 128, 2, 0, 36, 0);
    check_gguf("other tensor", "qwen4exp", "blk.0.ffn_gate_exps.weight", 2, 128,
               2, 0, 36, 0);
    check_gguf("wrong width even with whole blocks", NULL, table, 2, 256, 2, 0,
               72, 0);
    check_gguf("zero rows", NULL, table, 2, 128, 0, 0, 36, 0);
    check_gguf("missing row dimension", NULL, table, 1, 128, 2, 0, 36, 0);
    check_gguf("surplus singleton dimension", NULL, table, 3, 128, 2, 0, 36, 0);
    check_gguf("short file", NULL, table, 2, 128, 2, 0, 35, 0);
    check_gguf("offset overflow", NULL, table, 2, 128, 2, UINT64_MAX, 36, 0);
    check_gguf("size overflow", NULL, table, 2, 128, UINT64_MAX, 0, 36, 0);

    const struct janas_jns_tensor correct = {
        .name = "per_layer_token_embd.weight",
        .type = 41,
        .n_dims = 2,
        .dims = {128, 2, 1, 1},
        .offset = 8192,
        .bytes = 36,
    };
    check_jns("valid combined entry", "qwen4exp", &correct, 20, 1);
    check_jns("Q1_0 expert matrix", "qwen4exp", &correct, 41, 0);
    check_jns("wrong combined architecture", "qwen3next", &correct, 20, 0);
    check_jns("absent combined architecture", "", &correct, 20, 0);
    struct janas_jns_tensor t = correct;
    strcpy(t.name, "token_embd.weight");
    check_jns("other resident tensor", "qwen4exp", &t, 20, 0);
    t = correct;
    t.n_dims = 3;
    check_jns("wrong rank", "qwen4exp", &t, 20, 0);
    t = correct;
    t.dims[0] = 256;
    t.dims[1] = 1;
    check_jns("wrong width with same bytes", "qwen4exp", &t, 20, 0);
    t = correct;
    t.bytes = 35;
    check_jns("wrong byte count", "qwen4exp", &t, 20, 0);
    t = correct;
    t.offset++;
    check_jns("one byte past resident", "qwen4exp", &t, 20, 0);
    t.offset = UINT64_MAX;
    check_jns("offset overflow", "qwen4exp", &t, 20, 0);
    t = correct;
    t.dims[1] = UINT64_MAX;
    check_jns("size overflow", "qwen4exp", &t, 20, 0);

    test_decode();
    printf("Q1_0 PLE profile: %s\n", failures ? "FAIL" : "PASS");
    return failures != 0;
}
