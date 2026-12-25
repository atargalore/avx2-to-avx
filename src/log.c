#include "log.h"
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static HANDLE g_log_file = INVALID_HANDLE_VALUE;
static CRITICAL_SECTION g_log_cs;
static LONG g_log_inited = 0;

static void try_open_log(const wchar_t *path) {
    HANDLE h = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h != INVALID_HANDLE_VALUE) g_log_file = h;
}

void avx2_log_init(void) {
    if (InterlockedCompareExchange(&g_log_inited, 1, 0) != 0) return;
    InitializeCriticalSection(&g_log_cs);

    wchar_t path[MAX_PATH * 2];
    DWORD n = GetEnvironmentVariableW(L"AVX2EMU_LOG", path, MAX_PATH * 2);
    if (n > 0 && n < MAX_PATH * 2) {
        try_open_log(path);
        return;
    }

    /* Default: avx2emu.log next to main exe, else %TEMP%\avx2emu.log */
    n = GetModuleFileNameW(NULL, path, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        wchar_t *slash = wcsrchr(path, L'\\');
        if (slash) {
            wcscpy(slash + 1, L"avx2emu.log");
            try_open_log(path);
            if (g_log_file != INVALID_HANDLE_VALUE) return;
        }
    }

    n = GetTempPathW(MAX_PATH, path);
    if (n > 0 && n + 16 < MAX_PATH * 2) {
        wcscat(path, L"avx2emu.log");
        try_open_log(path);
    }
}

void avx2_log_write(const char *fmt, ...) {
    if (g_log_file == INVALID_HANDLE_VALUE) return;
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    int len = vsnprintf(buf, sizeof(buf) - 2, fmt, ap);
    va_end(ap);
    if (len <= 0) return;
    if (len > (int)sizeof(buf) - 2) len = (int)sizeof(buf) - 2;
    buf[len++] = '\r';
    buf[len++] = '\n';

    EnterCriticalSection(&g_log_cs);
    DWORD written = 0;
    WriteFile(g_log_file, buf, (DWORD)len, &written, NULL);
    if (buf[0] == '[' && buf[1] == 'U') {
        FlushFileBuffers(g_log_file);
    }
    LeaveCriticalSection(&g_log_cs);
}

void avx2_log_close(void) {
    if (g_log_file != INVALID_HANDLE_VALUE) {
        CloseHandle(g_log_file);
        g_log_file = INVALID_HANDLE_VALUE;
    }
}
