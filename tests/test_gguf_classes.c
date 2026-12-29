/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
#include "llm/expert_cache_layout.h"

#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>

enum { NE = 4, NL = 4, WIDTH = 256, PAGE = 4096, Q4_K = 12 };
enum {
    SMALL = 27 * PAGE,
    MID = 54 * PAGE,
    LARGE = 81 * PAGE,
    ROOM = NE * (SMALL + 2 * MID + LARGE),
    ALL = NE * NL
};
static const uint32_t ff[NL] = {512, 768, 256, 512};

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static void u32(FILE *f, uint32_t n)
{
    CHECK(fwrite(&n, sizeof(n), 1, f) == 1);
}

static void u64(FILE *f, uint64_t n)
{
    CHECK(fwrite(&n, sizeof(n), 1, f) == 1);
}

static void str(FILE *f, const char *s)
{
    size_t n = strlen(s);
    u64(f, n);
    CHECK(fwrite(s, 1, n, f) == n);
}

static void meta(FILE *f, const char *name, uint32_t n)
{
    str(f, name);
    u32(f, 4);
    u32(f, n);
}

static unsigned byte_at(int l, int m, int e, uint32_t i)
{
    return (73 * l + 53 * m + 97 * e + 7 * i + (i >> 8)) & 255;
}

static void write_fixture(const char *path)
{
    static const char *const names[3] = {"gate", "up", "down"};
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
    CHECK(fd >= 0);
    FILE *f = fdopen(fd, "wb");
    CHECK(f);
    CHECK(fwrite("GGUF", 1, 4, f) == 4);
    u32(f, 3);
    u64(f, NL * 3);
    u64(f, 6);
    str(f, "general.architecture");
    u32(f, 8);
    str(f, "qwen4exp");
    meta(f, "general.alignment", PAGE);
    meta(f, "qwen4exp.block_count", NL);
    meta(f, "qwen4exp.embedding_length", WIDTH);
    meta(f, "qwen4exp.expert_count", NE);
    meta(f, "qwen4exp.expert_used_count", 2);
    uint64_t off = 0;
    for (int l = 0; l < NL; l++)
        for (int m = 0; m < 3; m++) {
            char name[64];
            snprintf(name, sizeof(name), "blk.%d.ffn_%s_exps.weight", l,
                     names[m]);
            str(f, name);
            u32(f, 3);
            u64(f, m < 2 ? WIDTH : ff[l]);
            u64(f, m < 2 ? ff[l] : WIDTH);
            u64(f, NE);
            u32(f, Q4_K);
            u64(f, off);
            off += ff[l] * 144 * NE;
        }
    long at = ftell(f);
    CHECK(at > 0);
    for (long i = at; i % PAGE; i++)
        CHECK(fputc(0, f) != EOF);
    unsigned char buf[LARGE / 3];
    for (int l = 0; l < NL; l++)
        for (int m = 0; m < 3; m++)
            for (int e = 0; e < NE; e++) {
                uint32_t bytes = ff[l] * 144;
                for (uint32_t i = 0; i < bytes; i++)
                    buf[i] = (unsigned char)byte_at(l, m, e, i);
                CHECK(fwrite(buf, 1, bytes, f) == bytes);
            }
    CHECK(fclose(f) == 0);
}

static void check_full(const struct janas_jns *j, struct janas_pool *io)
{
    char err[256] = {0};
    int used = 0;
    struct janas_expert_cache *c = janas_expert_cache_create_full(
        j, NL, NL, ROOM, 3, io, err, sizeof(err), &used);
    if (!c)
        fprintf(stderr, "%s\n", err);
    CHECK(c && used);
    CHECK(janas_expert_cache_classes(c) == 3);
    const uint64_t sizes[3] = {SMALL, MID, LARGE};
    const size_t counts[3] = {NE, 2 * NE, NE};
    for (int k = 0; k < 3; k++) {
        uint64_t size;
        size_t n, keys;
        CHECK(janas_expert_cache_class(c, k, &size, &n, &keys) == 0);
        CHECK(size == sizes[k] && n == counts[k] && n == keys);
    }
    uint64_t held, total, arena_bytes;
    CHECK(janas_expert_cache_holds_all(c, &held, &total));
    CHECK(held == ROOM && total == ROOM);
    CHECK(janas_expert_cache_slots(c) == ALL);
    CHECK(janas_expert_cache_request_max(c) == ALL);
    const uint8_t *arena = janas_expert_cache_arena(c, &arena_bytes);
    CHECK(arena && arena_bytes == ROOM + JANAS_ARENA_GUARD);
    const uint8_t *addr[NL][NE];
    const uint32_t ids[NE] = {3, 0, 2, 1};
    for (int pass = 0; pass < 2; pass++)
        for (int l = 0; l < NL; l++) {
            const uint8_t *slots[NE];
            CHECK(janas_expert_cache_fetch(c, (uint32_t)l, ids, NE, slots) ==
                  0);
            for (int e = 0; e < NE; e++) {
                CHECK(slots[e] >= arena &&
                      slots[e] + j->layers[l].slot_bytes <= arena + ROOM);
                for (int m = 0; m < 3; m++) {
                    const struct janas_jns_matrix *mat = &j->layers[l].m[m];
                    const uint8_t *p = slots[e] + mat->offset;
                    CHECK(mat->bytes == (uint64_t)ff[l] * 144);
                    for (uint32_t i = 0; i < mat->bytes; i++)
                        CHECK(p[i] == byte_at(l, m, (int)ids[e], i));
                }
                if (pass)
                    CHECK(addr[l][e] == slots[e]);
                else
                    addr[l][e] = slots[e];
            }
        }
    struct janas_expert_cache_stats st;
    janas_expert_cache_stats(c, &st);
    CHECK(st.misses == ALL && st.hits == ALL && st.bytes_read == ROOM);
    uint64_t loads;
    CHECK(janas_expert_cache_resident(c, &arena_bytes, &loads) == arena);
    CHECK(arena_bytes == ROOM + JANAS_ARENA_GUARD && loads == ALL);
    janas_expert_cache_destroy(c);
}

static void check_fallback(const struct janas_jns *j, struct janas_pool *io)
{
    char err[256] = {0};
    for (int direct = 0; direct < 2; direct++) {
        int used = -1;
        struct janas_expert_cache *c =
            direct ? janas_expert_cache_create_split(j, NL, NL, ROOM - 1, 3, io,
                                                     err, sizeof(err))
                   : janas_expert_cache_create_full(j, NL, NL, ROOM - 1, 3, io,
                                                    err, sizeof(err), &used);
        CHECK(c && used == (direct ? -1 : 0));
        CHECK(janas_expert_cache_classes(c) == 1);
        CHECK(janas_expert_cache_slot_bytes(c) == LARGE);
        CHECK(janas_expert_cache_slots(c) == 10);
        CHECK(janas_expert_cache_request_max(c) == 10);
        CHECK(!janas_expert_cache_holds_all(c, NULL, NULL));
        janas_expert_cache_destroy(c);
    }
}

int main(int argc, char **argv)
{
    CHECK(argc == 1 || argc == 2);
    char tmp[1024];
    const char *dir = getenv("TMPDIR");
    int n = snprintf(tmp, sizeof tmp, "%s/test_gguf_classes_%d.gguf",
                     dir && *dir ? dir : ".", (int)getpid());
    CHECK(n > 0 && (size_t)n < sizeof tmp);
    const char *path = argc == 2 ? argv[1] : tmp;
    write_fixture(path);
    struct janas_jns j;
    char err[256] = {0};
    int rc = janas_jns_open(path, &j, err, sizeof(err));
    if (rc != 0)
        fprintf(stderr, "%s\n", err);
    CHECK(rc == 0);
    CHECK(janas_ec_full_room(&j, NL, NL, 3) == ROOM);
    CHECK(janas_ec_full_room(&j, NL, NL, 2) == 0);
    CHECK(janas_ec_full_room(&j, NL, NL - 1, 3) == 0);
    struct janas_jns probe = j;
    probe.gg = NULL;
    CHECK(janas_ec_full_room(&probe, NL, NL, 3) == 0);
    probe = j;
    memcpy(probe.h.arch, "qwen3next", sizeof("qwen3next"));
    CHECK(janas_ec_full_room(&probe, NL, NL, 3) == 0);
    probe = j;
    probe.slot_grow = LARGE;
    CHECK(janas_ec_full_room(&probe, NL, NL, 3) == 0);
    struct janas_jns_layer layers[NL];
    memcpy(layers, j.layers, sizeof(layers));
    probe = j;
    probe.layers = layers;
    layers[0].plane[1].type = Q4_K;
    CHECK(janas_ec_full_room(&probe, NL, NL, 3) == 0);
    layers[0] = j.layers[0];
    layers[0].m[JANAS_JNS_GATE].type = JANAS_JNS_LAMQ;
    CHECK(janas_ec_full_room(&probe, NL, NL, 3) == 0);
    probe = j;
    probe.h.experts_bytes -= MID;
    CHECK(janas_ec_full_room(&probe, NL, NL, 3) == 0);

    /* Geometry checks use metadata only. */
    probe = j;
    probe.h.n_expert = UINT32_MAX;
    CHECK(janas_ec_full_room(&probe, NL, NL, 3) == 0);
    probe = j;
    probe.layers = layers;
    layers[0] = j.layers[0];
    layers[0].slot_bytes = UINT64_MAX - PAGE + 1;
    for (int level = 0; level < 3; level++)
        layers[0].level_bytes[level] = layers[0].slot_bytes;
    CHECK(janas_ec_full_room(&probe, NL, NL, 3) == 0);

    struct janas_pool *io = janas_pool_create(2, NULL);
    CHECK(io);
    check_full(&j, io);
    check_fallback(&j, io);
    janas_pool_destroy(io);
    janas_jns_close(&j);
    CHECK(remove(path) == 0);
    puts("test_gguf_classes: ok");
    return 0;
}
