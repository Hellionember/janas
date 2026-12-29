/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Added 2026-12-29: exercise the buffered Windows reopen used by GGUF. */
#include <stdio.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <string.h>
#include <windows.h>

/* Inject failures at each ownership boundary, as in test_uring_win.c. */
enum { REOPEN_OK, REOPEN_DENIED, FD_DENIED };
static int fault, intercepted;

static HANDLE WINAPI try_reopen(HANDLE h, DWORD access, DWORD share,
                               DWORD flags)
{
    if (fault == REOPEN_DENIED) {
        intercepted++;
        SetLastError(ERROR_ACCESS_DENIED);
        return INVALID_HANDLE_VALUE;
    }
    return ReOpenFile(h, access, share, flags);
}

static int try_fd(intptr_t h, int flags)
{
    if (fault == FD_DENIED) {
        intercepted++;
        return -1;
    }
    return _open_osfhandle(h, flags);
}

#define ReOpenFile try_reopen
#define _open_osfhandle try_fd
#include "common/reopen.c"
#undef _open_osfhandle
#undef ReOpenFile

/* The five-byte file ends inside a sector, so the tail read exercises
   buffering as well as a nonzero offset. */
static const char data[] = "janas";

static int fixture(WCHAR path[MAX_PATH])
{
    WCHAR dir[MAX_PATH];
    DWORD n = GetTempPathW(MAX_PATH, dir);
    if (!n || n >= MAX_PATH || !GetTempFileNameW(dir, L"jgg", 0, path))
        return -1;
    HANDLE h =
        CreateFileW(path, GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE)
        return -1;
    DWORD wrote;
    if (!WriteFile(h, data, sizeof data - 1, &wrote, NULL) ||
        wrote != sizeof data - 1) {
        CloseHandle(h);
        return -1;
    }
    int fd = _open_osfhandle((intptr_t)h, _O_RDWR | _O_BINARY);
    if (fd < 0)
        CloseHandle(h);
    return fd;
}

static int tail(int fd)
{
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    LARGE_INTEGER after, mark = {.QuadPart = 1}, zero = {0};
    char buf[2];
    OVERLAPPED o = {
        .Offset = 3, .hEvent = CreateEventW(NULL, TRUE, FALSE, NULL)};
    if (!o.hEvent)
        return -1;
    DWORD got;
    int ok = SetFilePointerEx(h, mark, NULL, FILE_BEGIN) &&
             (ReadFile(h, buf, sizeof buf, NULL, &o) ||
              GetLastError() == ERROR_IO_PENDING) &&
             GetOverlappedResult(h, &o, &got, TRUE) &&
             got == sizeof buf && memcmp(buf, "as", sizeof buf) == 0 &&
             SetFilePointerEx(h, zero, &after, FILE_CURRENT) &&
             after.QuadPart == mark.QuadPart;
    CloseHandle(o.hEvent);
    return ok ? 0 : -1;
}

static int check_reopen(int fd)
{
    DWORD before, after;
    if (!GetProcessHandleCount(GetCurrentProcess(), &before))
        return -1;
    for (fault = REOPEN_OK; fault <= FD_DENIED; fault++) {
        for (int i = 0; i < 8; i++) {
            intercepted = 0;
            int nfd = janas_reopen_read_overlapped(fd);
            int ok = fault == REOPEN_OK
                         ? nfd >= 0 && nfd != fd && tail(nfd) == 0
                         : nfd == -1 && intercepted == 1;
            if (nfd >= 0 && nfd != fd)
                _close(nfd);
            char buf[sizeof data - 1];
            if (!ok || _lseek(fd, 0, SEEK_SET) != 0 ||
                _read(fd, buf, sizeof buf) != sizeof buf ||
                memcmp(buf, data, sizeof buf) != 0 ||
                !GetProcessHandleCount(GetCurrentProcess(), &after) ||
                after != before) {
                fprintf(stderr, "reopen failed: fault=%d attempt=%d\n",
                        fault, i);
                return -1;
            }
        }
    }
    return 0;
}

int main(void)
{
    WCHAR path[MAX_PATH] = {0};
    int fd = fixture(path);
    int fail = fd < 0 || check_reopen(fd) != 0;
    if (fd >= 0)
        fail |= _close(fd) != 0;
    if (path[0])
        fail |= !DeleteFileW(path);
    printf("test_gguf_overlapped: %s\n", fail ? "FAILED" : "ok");
    return fail;
}
#else
int main(void)
{
    puts("test_gguf_overlapped: skipped (Windows only)");
    return 0;
}
#endif
