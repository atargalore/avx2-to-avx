#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

extern void avx2emu_ensure_loaded(void);

static INIT_ONCE g_init_once = INIT_ONCE_STATIC_INIT;
static HMODULE g_real_version = NULL;
FARPROC __attribute__((used)) g_version_procs[17] = {0};

static const char *const g_names[17] = {
    "GetFileVersionInfoA",
    "GetFileVersionInfoByHandle",
    "GetFileVersionInfoExA",
    "GetFileVersionInfoExW",
    "GetFileVersionInfoSizeA",
    "GetFileVersionInfoSizeExA",
    "GetFileVersionInfoSizeExW",
    "GetFileVersionInfoSizeW",
    "GetFileVersionInfoW",
    "VerFindFileA",
    "VerFindFileW",
    "VerInstallFileA",
    "VerInstallFileW",
    "VerLanguageNameA",
    "VerLanguageNameW",
    "VerQueryValueA",
    "VerQueryValueW"
};

static BOOL CALLBACK load_real_version(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    wchar_t sysdir[MAX_PATH];
    UINT n = GetSystemDirectoryW(sysdir, MAX_PATH);
    if (n > 0 && n + 16 < MAX_PATH) {
        wcscat(sysdir, L"\\version.dll");
        g_real_version = LoadLibraryW(sysdir);
        if (g_real_version) {
            for (int i = 0; i < 17; i++) {
                g_version_procs[i] = GetProcAddress(g_real_version, g_names[i]);
            }
        }
    }
    return TRUE;
}

FARPROC __attribute__((used)) version_resolve(int idx) {
    InitOnceExecuteOnce(&g_init_once, load_real_version, NULL, NULL);
    return (idx >= 0 && idx < 17) ? g_version_procs[idx] : NULL;
}

/* 3-instruction zero-stack fast path once resolved! */
#define DEFINE_STUB(idx, byte_off, name) \
    __asm__( \
        ".globl " #name "\n" \
        #name ":\n" \
        "mov g_version_procs+" #byte_off "(%rip), %rax\n" \
        "test %rax, %rax\n" \
        "jz 1f\n" \
        "jmp *%rax\n" \
        "1:\n" \
        "sub $72, %rsp\n" \
        "mov %rcx, 32(%rsp)\n" \
        "mov %rdx, 40(%rsp)\n" \
        "mov %r8,  48(%rsp)\n" \
        "mov %r9,  56(%rsp)\n" \
        "mov $" #idx ", %ecx\n" \
        "call version_resolve\n" \
        "mov 32(%rsp), %rcx\n" \
        "mov 40(%rsp), %rdx\n" \
        "mov 48(%rsp), %r8\n" \
        "mov 56(%rsp), %r9\n" \
        "add $72, %rsp\n" \
        "test %rax, %rax\n" \
        "jz 2f\n" \
        "jmp *%rax\n" \
        "2: ret\n" \
    )

DEFINE_STUB(0,  0,   proxy_GetFileVersionInfoA);
DEFINE_STUB(1,  8,   proxy_GetFileVersionInfoByHandle);
DEFINE_STUB(2,  16,  proxy_GetFileVersionInfoExA);
DEFINE_STUB(3,  24,  proxy_GetFileVersionInfoExW);
DEFINE_STUB(4,  32,  proxy_GetFileVersionInfoSizeA);
DEFINE_STUB(5,  40,  proxy_GetFileVersionInfoSizeExA);
DEFINE_STUB(6,  48,  proxy_GetFileVersionInfoSizeExW);
DEFINE_STUB(7,  56,  proxy_GetFileVersionInfoSizeW);
DEFINE_STUB(8,  64,  proxy_GetFileVersionInfoW);
DEFINE_STUB(9,  72,  proxy_VerFindFileA);
DEFINE_STUB(10, 80,  proxy_VerFindFileW);
DEFINE_STUB(11, 88,  proxy_VerInstallFileA);
DEFINE_STUB(12, 96,  proxy_VerInstallFileW);
DEFINE_STUB(13, 104, proxy_VerLanguageNameA);
DEFINE_STUB(14, 112, proxy_VerLanguageNameW);
DEFINE_STUB(15, 120, proxy_VerQueryValueA);
DEFINE_STUB(16, 128, proxy_VerQueryValueW);

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved) {
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinst);
        avx2emu_ensure_loaded();
    }
    return TRUE;
}
