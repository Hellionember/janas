/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Hellionember */
/* test_uring_win.c - grow, reuse, fail a short read, retry and close. */
#include <stdio.h>
#ifdef _WIN32
#include "common/uring.h"

#include <fcntl.h>
#include <io.h>
#include <stdint.h>
#include <string.h>
#include <windows.h>

/* Inject one allocation failure without changing the library API. */
static int fail_next_event;
static HANDLE WINAPI make_event(LPSECURITY_ATTRIBUTES attrs, BOOL manual,
                                BOOL initial, LPCSTR name)
{
    if (fail_next_event) {
        fail_next_event = 0;
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
        return NULL;
    }
    return CreateEventA(attrs, manual, initial, name);
}
#define CreateEventA make_event
#include "common/uring_win.c"
#undef CreateEventA

enum { BLOCK = 4096, SLOTS = 256 };
static uint8_t want[BLOCK * SLOTS], got[BLOCK * SLOTS];

static int fixture(void)
{
    WCHAR dir[MAX_PATH], path[MAX_PATH];
    DWORD n = GetTempPathW(MAX_PATH, dir);
    if (!n || n >= MAX_PATH || !GetTempFileNameW(dir, L"jio", 0, path))
        return -1;
    HANDLE h =
        CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED | FILE_FLAG_DELETE_ON_CLOSE, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        DeleteFileW(path);
        return -1;
    }
    for (size_t i = 0; i < sizeof want; i++)
        want[i] = (uint8_t)(i * 13 + i / BLOCK + 7);
    OVERLAPPED o = {0};
    DWORD nw;
    if ((!WriteFile(h, want, sizeof want, NULL, &o) &&
         GetLastError() != ERROR_IO_PENDING) ||
        !GetOverlappedResult(h, &o, &nw, TRUE) || nw != sizeof want) {
        CloseHandle(h);
        return -1;
    }
    int fd = _open_osfhandle((intptr_t)h, _O_BINARY | _O_RDWR);
    if (fd < 0)
        CloseHandle(h);
    return fd;
}

static int batch(struct janas_uring *u, int fd, unsigned count)
{
    memset(got, 0, count * BLOCK);
    for (unsigned i = 0; i < count; i++)
        if (janas_uring_read(u, fd, got + i * BLOCK, BLOCK,
                             (uint64_t)i * BLOCK))
            return -1;
    return janas_uring_inflight(u) != count || janas_uring_submit(u) ||
           janas_uring_wait(u) || janas_uring_inflight(u) ||
           memcmp(got, want, count * BLOCK);
}

static int check_failed_growth(struct janas_uring *u, int fd)
{
    memset(got, 0xa5, 2 * BLOCK);
    if (janas_uring_read(u, fd, got, BLOCK, 0))
        return 1;
    fail_next_event = 1;
    if (janas_uring_read(u, fd, got + BLOCK, BLOCK, BLOCK) != -1 ||
        fail_next_event || janas_uring_inflight(u) != 1 ||
        janas_uring_submit(u) || janas_uring_wait(u) ||
        janas_uring_inflight(u) || memcmp(got, want, BLOCK))
        return 1;
    for (size_t i = BLOCK; i < 2 * BLOCK; i++)
        if (got[i] != 0xa5)
            return 1;
    /* Retry on the existing event, then grow again. */
    return janas_uring_read(u, fd, got + BLOCK, BLOCK, BLOCK) ||
           janas_uring_read(u, fd, got + 2 * BLOCK, BLOCK, 2 * BLOCK) ||
           janas_uring_wait(u) || memcmp(got, want, 3 * BLOCK);
}

int main(void)
{
    int fd = fixture();
    DWORD before, opened, few, full, again, after;
    if (fd < 0 || !GetProcessHandleCount(GetCurrentProcess(), &before))
        return 1;
    struct janas_uring *u = janas_uring_create(SLOTS);
    int fail =
        !u || !GetProcessHandleCount(GetCurrentProcess(), &opened) ||
        opened != before + 1 || batch(u, fd, 1) || check_failed_growth(u, fd) ||
        batch(u, fd, 8) || !GetProcessHandleCount(GetCurrentProcess(), &few) ||
        few != before + 8 || batch(u, fd, SLOTS) ||
        !GetProcessHandleCount(GetCurrentProcess(), &full) ||
        full != before + SLOTS || batch(u, fd, SLOTS) ||
        !GetProcessHandleCount(GetCurrentProcess(), &again) || again != full;
    if (!fail) {
        int rc = janas_uring_read(u, fd, got, BLOCK, sizeof want - BLOCK / 2);
        if (!rc)
            rc = janas_uring_wait(u);
        fail = !rc || batch(u, fd, 8);
    }
    janas_uring_destroy(u);
    fail |=
        !GetProcessHandleCount(GetCurrentProcess(), &after) || after != before;
    _close(fd);
    printf("test_uring_win: %s\n", fail ? "FAILED" : "ok");
    return fail;
}
#else
int main(void)
{
    puts("test_uring_win: skipped (Windows only)");
    return 0;
}
#endif
