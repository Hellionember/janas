/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/* Native raw-only page-cache checks over a synthetic mixed-size GGUF. */
#include <stdio.h>

#if defined(_WIN64) && defined(__x86_64__)
#include "common/pool.h"
#ifdef JANAS_TEST_PAGE_FAILURE
#include "common/uring.h"
#endif
#include "llm/expert_cache_impl.h"
#include "llm/expert_pages.h"

#include <fcntl.h>
#include <io.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

enum { NE = 4, NL = 4, WIDTH = 256, PAGE = 4096, Q4_K = 12 };
enum {
    SMALL = 27 * PAGE,
    MID = 54 * PAGE,
    LARGE = 81 * PAGE,
    BUDGET = 2 * LARGE,
    ROOM = NE * (SMALL + 2 * MID + LARGE)
};
static const uint32_t ff[NL] = {512, 768, 256, 512};
static const uint64_t raw_size[NL] = {MID, LARGE, SMALL, MID};

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#ifdef JANAS_TEST_PAGE_FAILURE
/* Link this test separately with -Wl,--wrap=janas_ec_pages_resize. */
static int fail_grow_after = -1;
static int rejected_grows;
int __real_janas_ec_pages_resize(struct janas_ec_pages *, uint8_t *, int32_t,
                                 uint64_t);
int __wrap_janas_ec_pages_resize(struct janas_ec_pages *p, uint8_t *addr,
                                 int32_t slot, uint64_t charge)
{
    if (charge > p->slot_bytes[slot] && fail_grow_after >= 0) {
        if (fail_grow_after == 0) {
            rejected_grows++;
            return -1;
        }
        fail_grow_after--;
    }
    return __real_janas_ec_pages_resize(p, addr, slot, charge);
}
#endif

static char fixture_path[MAX_PATH];
static char fault_path[MAX_PATH];

static void cleanup_files(void)
{
    if (fixture_path[0])
        DeleteFileA(fixture_path);
    if (fault_path[0])
        DeleteFileA(fault_path);
}

static void temp_file(char path[MAX_PATH])
{
    char dir[MAX_PATH];
    DWORD n = GetTempPathA(MAX_PATH, dir);
    CHECK(n > 0 && n < MAX_PATH);
    CHECK(GetTempFileNameA(dir, "jep", 0, path) != 0);
}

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
    FILE *f = fopen(path, "wb");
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

/* Count committed bytes in this allocation only. A reserved range may be
   much larger than the budget because each address has the maximum stride. */
static uint64_t committed(const uint8_t *arena)
{
    uintptr_t at = (uintptr_t)arena;
    uint64_t bytes = 0;
    for (;;) {
        MEMORY_BASIC_INFORMATION region;
        CHECK(VirtualQuery((const void *)at, &region, sizeof region) ==
              sizeof region);
        if (region.AllocationBase != arena)
            break;
        CHECK(region.State == MEM_COMMIT || region.State == MEM_RESERVE);
        CHECK((uintptr_t)region.BaseAddress == at && region.RegionSize > 0);
        if (region.State == MEM_COMMIT)
            bytes += region.RegionSize;
        CHECK(region.RegionSize <= UINTPTR_MAX - at);
        at += region.RegionSize;
    }
    return bytes;
}

static void check_pages(const struct janas_expert_cache *c, uint64_t budget)
{
    CHECK(c->arena && c->pages && c->pages->limit == budget);
    CHECK(c->pages->hot == 0);
    CHECK(c->pages->raw <= c->pages->peak && c->pages->peak <= budget);
    CHECK(committed(c->arena) == c->pages->raw);
}

static struct janas_expert_cache *create(const struct janas_jns *j,
                                         uint64_t budget, int dynamic,
                                         struct janas_pool *io)
{
    char err[256] = {0};
    struct janas_expert_cache *c = janas_expert_cache_create_pages(
        j, budget, dynamic, io, err, sizeof err);
    if (!c)
        fprintf(stderr, "page cache (%s): %s\n", dynamic ? "dynamic" : "fixed",
                err);
    CHECK(c && c->pages && c->pages->dynamic == dynamic);
    check_pages(c, budget);
    CHECK(!c->pages->raw && !c->pages->peak);
    return c;
}

static void check_slot(const struct janas_expert_cache *c, uint32_t layer,
                       uint32_t expert, const uint8_t *slot)
{
    CHECK(slot);
    for (int m = 0; m < 3; m++) {
        const struct janas_jns_matrix *mat = &c->j->layers[layer].m[m];
        CHECK(mat->bytes == (uint64_t)ff[layer] * 144);
        CHECK(mat->offset <= raw_size[layer] &&
              mat->bytes <= raw_size[layer] - mat->offset);
        const uint8_t *p = slot + mat->offset;
        for (uint32_t i = 0; i < mat->bytes; i++) {
            if (p[i] != byte_at(layer, m, expert, i)) {
                fprintf(stderr, "layer %u expert %u matrix %d byte %u\n", layer,
                        expert, m, i);
                CHECK(p[i] == byte_at(layer, m, expert, i));
            }
        }
    }
}

static void fetch(struct janas_expert_cache *c, uint32_t layer,
                  const uint32_t *ids, size_t n, const uint8_t **slots,
                  uint64_t budget)
{
    CHECK(janas_expert_cache_fetch(c, layer, ids, n, slots) == 0);
    check_pages(c, budget);
    for (size_t i = 0; i < n; i++) {
        check_slot(c, layer, ids[i], slots[i]);
        for (size_t k = 0; k < i; k++)
            CHECK((ids[k] == ids[i]) == (slots[k] == slots[i]));
    }
}

static void check_boundary(const struct janas_jns *j, struct janas_pool *io,
                           int dynamic)
{
    char err[256] = {0};
    CHECK(!janas_expert_cache_create_pages(j, BUDGET - 1, dynamic, io, err,
                                           sizeof err));
    struct janas_expert_cache *c = create(j, BUDGET, dynamic, io);
    const uint32_t repeated[2] = {0, 0}, initial[2] = {0, 1};
    const uint8_t *slots[3];
    fetch(c, 1, repeated, 2, slots, BUDGET);
    CHECK(c->pages->raw == LARGE);
    struct janas_expert_cache_stats stats;
    janas_expert_cache_stats(c, &stats);
    CHECK(stats.bytes_read == LARGE);
    fetch(c, 1, initial, 2, slots, BUDGET);
    CHECK(c->pages->raw == BUDGET && c->pages->peak == BUDGET);
    const uint8_t *pinned = slots[0];

    const uint32_t oversized[] = {2, 1, 0};
    CHECK(janas_expert_cache_fetch(c, 1, oversized, 3, slots) == -1);
    check_pages(c, BUDGET);

    /* The miss appears before the older hit in the caller's request. Both
       must survive and the hit may be used before the reads finish. */
    const uint32_t rotated[2] = {2, 0};
    uint8_t ready[2] = {0};
    CHECK(janas_expert_cache_begin(c, 1, rotated, 2, slots, ready) == 1);
    CHECK(!ready[0] && ready[1] && slots[1] == pinned);
    check_slot(c, 1, 0, slots[1]);
    CHECK(janas_expert_cache_finish(c) == 0);
    check_slot(c, 1, 2, slots[0]);
    check_slot(c, 1, 0, slots[1]);
    check_pages(c, BUDGET);
    CHECK(c->pages->raw == BUDGET);

    /* Reuse the same IDs in another layer, then visit the original layer
       again. Logical expert IDs are scoped to a layer. */
    fetch(c, 2, rotated, 2, slots, BUDGET);
    if (dynamic)
        CHECK(c->pages->raw <= LARGE + 2 * SMALL);
    fetch(c, 1, initial, 2, slots, BUDGET);
    CHECK(c->pages->raw == BUDGET);
    janas_expert_cache_destroy(c);
}

static void check_full(const struct janas_jns *j, struct janas_pool *io)
{
    struct janas_expert_cache *c = create(j, ROOM, 1, io);
    const uint8_t *slots[2];
    uint64_t raw = 0;
    for (uint32_t layer = 0; layer < NL; layer++) {
        for (uint32_t first = 0; first < NE; first += 2) {
            uint32_t ids[] = {first, first + 1};
            fetch(c, layer, ids, 2, slots, ROOM);
            raw += 2 * raw_size[layer];
            CHECK(c->pages->raw == raw);
        }
    }
    CHECK(raw == ROOM && c->pages->peak == ROOM);
    struct janas_expert_cache_stats before, after;
    janas_expert_cache_stats(c, &before);
    for (uint32_t layer = 0; layer < NL; layer++) {
        const uint32_t ids[] = {3, 0};
        fetch(c, layer, ids, 2, slots, ROOM);
    }
    janas_expert_cache_stats(c, &after);
    CHECK(before.bytes_read == ROOM && after.bytes_read == before.bytes_read);
    uintptr_t base = (uintptr_t)c->arena;
    janas_expert_cache_destroy(c);
    MEMORY_BASIC_INFORMATION region;
    CHECK(VirtualQuery((const void *)base, &region, sizeof region) ==
          sizeof region);
    CHECK(region.State == MEM_FREE);
}

static uint64_t trace(const struct janas_jns *j, struct janas_pool *io,
                      int dynamic)
{
    struct janas_expert_cache *c = create(j, BUDGET, dynamic, io);
    const uint8_t *slots[2];
    /* Each working set holds three experts of two sizes. Both sets
       together exceed the dynamic limit. The fixed cache fits only two
       experts even during one phase. */
    for (uint32_t phase = 0; phase < 3; phase++) {
        const uint32_t base = 2 * (phase % 2);
        const uint32_t ids[] = {base, base + 1};
        struct janas_expert_cache_stats first = {0}, last;
        for (int pass = 0; pass < 5; pass++) {
            fetch(c, 0, ids, 1, slots, BUDGET);
            fetch(c, 2, ids, 2, slots, BUDGET);
            if (!pass)
                janas_expert_cache_stats(c, &first);
        }
        janas_expert_cache_stats(c, &last);
        if (dynamic)
            CHECK(first.bytes_read == last.bytes_read);
    }
    struct janas_expert_cache_stats stats;
    janas_expert_cache_stats(c, &stats);
    janas_expert_cache_destroy(c);
    CHECK(stats.bytes_read > 0);
    return stats.bytes_read;
}

/* The model keeps its descriptors. Substitute a real short file at the
   request I/O boundary, allowing the same cache and IDs to be retried. */
static void check_retry(const struct janas_jns *j, struct janas_pool *io,
                        int dynamic)
{
    struct janas_expert_cache *c = create(j, BUDGET, dynamic, io);
    CHECK(c->n_gfd == 1 && c->gfd[0] >= 0);
    const uint8_t *slots[2];
    const uint32_t initial[] = {0, 1}, retry[] = {2, 0};
    fetch(c, 1, initial, 2, slots, BUDGET);
    const uint8_t *pinned = slots[0];

    HANDLE file = CreateFileA(fault_path, GENERIC_READ, FILE_SHARE_READ, NULL,
                              OPEN_EXISTING, FILE_FLAG_OVERLAPPED, NULL);
    CHECK(file != INVALID_HANDLE_VALUE);
    int fault_fd = _open_osfhandle((intptr_t)file, _O_RDONLY | _O_BINARY);
    CHECK(fault_fd >= 0);
    const int fd = c->gfd[0];
    c->gfd[0] = fault_fd;
    int rc = janas_expert_cache_fetch(c, 1, retry, 2, slots);
    c->gfd[0] = fd;
    CHECK(_close(fault_fd) == 0);
    CHECK(rc == -1);
    uint8_t present[2] = {0};
    janas_expert_cache_present(c, 1, retry, 2, present);
    CHECK(!present[0] && present[1]);
    CHECK(c->pages->raw == LARGE);
    check_pages(c, BUDGET);

    uint8_t ready[2] = {0};
    CHECK(janas_expert_cache_begin(c, 1, retry, 2, slots, ready) == 1);
    CHECK(!ready[0] && ready[1] && slots[1] == pinned);
    check_slot(c, 1, 0, slots[1]);
    CHECK(janas_expert_cache_finish(c) == 0);
    check_slot(c, 1, 2, slots[0]);
    check_slot(c, 1, 0, slots[1]);
    CHECK(c->pages->raw == BUDGET);
    check_pages(c, BUDGET);
    janas_expert_cache_destroy(c);
}

#ifdef JANAS_TEST_PAGE_FAILURE
static void check_grow_failure(const struct janas_jns *j, struct janas_pool *io)
{
    const uint64_t budget = 3 * LARGE;
    struct janas_expert_cache *c = create(j, budget, 1, io);
    const uint32_t hit[] = {0}, packet[] = {1, 2, 0};
    const uint8_t *slots[3];
    uint8_t ready[3] = {0}, present[3] = {0};
    struct janas_ec_page_usage usage;
    fetch(c, 1, hit, 1, slots, budget);
    const uint8_t *pinned = slots[0];

    /* The packet fits; allow its first new slot, reject both attempts to
       grow the second one. The hit is deliberately last in caller order. */
    fail_grow_after = 1;
    rejected_grows = 0;
    CHECK(janas_expert_cache_begin(c, 1, packet, 3, slots, ready) == 2);
    CHECK(rejected_grows == 2 && fail_grow_after == 0);
    printf("test_expert_pages: injected two grow failures, via_ring=%d\n",
           c->via_ring);
    fail_grow_after = -1;
    CHECK(!ready[0] && !ready[1] && ready[2]);
    CHECK(slots[0] && !slots[1] && slots[2] == pinned);
    CHECK(c->outstanding && c->n_req_new == 1);
    CHECK(c->pages->raw == 2 * LARGE && c->pages->peak == 2 * LARGE);
    CHECK(committed(c->arena) == 2 * LARGE);
    check_slot(c, 1, 0, pinned);
    CHECK(janas_expert_cache_finish(c) == -1);
    CHECK(!c->outstanding && c->n_req_new == 0);
    CHECK(!c->pending && !c->n_jobs &&
          (!c->ring || janas_uring_inflight(c->ring) == 0));
    janas_expert_cache_present(c, 1, packet, 3, present);
    CHECK(!present[0] && !present[1] && present[2]);
    check_slot(c, 1, 0, pinned);
    check_pages(c, budget);
    CHECK(c->pages->raw == LARGE && c->pages->peak == 2 * LARGE);
    CHECK(janas_ec_pages_usage(c, &usage));
    CHECK(usage.raw == LARGE && usage.hot == 0 && usage.peak == 2 * LARGE &&
          usage.limit == budget && usage.occupied == 1);

    fetch(c, 1, packet, 3, slots, budget);
    CHECK(slots[2] == pinned);
    CHECK(c->pages->raw == budget && c->pages->peak == budget);
    CHECK(janas_ec_pages_usage(c, &usage));
    CHECK(usage.raw == budget && usage.hot == 0 && usage.peak == budget &&
          usage.limit == budget && usage.occupied == 3);
    janas_expert_cache_destroy(c);
}
#endif

int main(void)
{
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    CHECK(info.dwPageSize == PAGE);
    CHECK(atexit(cleanup_files) == 0);
    temp_file(fixture_path);
    temp_file(fault_path);
    write_fixture(fixture_path);
    CHECK(CopyFileA(fixture_path, fault_path, FALSE) != 0);
    HANDLE truncated = CreateFileA(fault_path, GENERIC_WRITE, 0, NULL,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    CHECK(truncated != INVALID_HANDLE_VALUE);
    /* End halfway through layer 1 expert 2's gate matrix. The other
       matrices for this expert are beyond EOF. */
    const uint32_t first_layer = 3 * NE * ff[0] * 144;
    const uint32_t gate_bytes = ff[1] * 144;
    LARGE_INTEGER end = {.QuadPart = PAGE + first_layer + 2 * gate_bytes +
                                     gate_bytes / 2};
    CHECK(SetFilePointerEx(truncated, end, NULL, FILE_BEGIN) != 0);
    CHECK(SetEndOfFile(truncated) != 0);
    CHECK(CloseHandle(truncated) != 0);

    struct janas_jns j;
    char err[256] = {0};
    int rc = janas_jns_open(fixture_path, &j, err, sizeof err);
    if (rc != 0)
        fprintf(stderr, "open fixture: %s\n", err);
    CHECK(rc == 0 && j.gg && j.h.n_layer == NL && j.h.n_expert == NE);
    for (uint32_t l = 0; l < NL; l++)
        CHECK(j.layers[l].slot_bytes == raw_size[l]);

    struct janas_pool *io = janas_pool_create(2, NULL);
    CHECK(io);
    for (int dynamic = 0; dynamic <= 1; dynamic++) {
        check_boundary(&j, io, dynamic);
        check_retry(&j, io, dynamic);
    }
    struct janas_jns too_many_keys = j;
    too_many_keys.h.n_expert = UINT32_MAX;
    CHECK(!janas_expert_cache_create_pages(&too_many_keys, BUDGET, 1, io, err,
                                           sizeof err));
#ifdef JANAS_TEST_PAGE_FAILURE
    check_grow_failure(&j, io);
#endif
    check_full(&j, io);
    uint64_t fixed = trace(&j, io, 0);
    uint64_t dynamic = trace(&j, io, 1);
    printf("test_expert_pages: trace read %llu fixed, %llu dynamic bytes\n",
           (unsigned long long)fixed, (unsigned long long)dynamic);
    CHECK(dynamic < fixed);
    janas_pool_destroy(io);
    janas_jns_close(&j);
    CHECK(DeleteFileA(fixture_path) != 0);
    fixture_path[0] = 0;
    CHECK(DeleteFileA(fault_path) != 0);
    fault_path[0] = 0;
    puts("test_expert_pages: ok");
    return 0;
}
#else
int main(void)
{
    puts("test_expert_pages: skipped (Windows x64 only)");
    return 0;
}
#endif
