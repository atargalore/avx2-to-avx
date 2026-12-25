#include "x86_decode.h"
#include "avx2_emu.h"
#include "cpuid_patch.h"
#include "jit_patch.h"
#include "hooks.h"
#include "log.h"
#include <stdio.h>
#include <string.h>

/* LdrRegisterDllNotification definitions */
typedef struct _AVX_UNICODE_STRING {
    USHORT Length;
    USHORT MaximumLength;
    PWSTR  Buffer;
} AVX_UNICODE_STRING, *PAVX_UNICODE_STRING;

typedef struct _LDR_DLL_LOADED_NOTIFICATION_DATA {
    ULONG Flags;
    const AVX_UNICODE_STRING *FullDllName;
    const AVX_UNICODE_STRING *BaseDllName;
    PVOID DllBase;
    ULONG SizeOfImage;
} LDR_DLL_LOADED_NOTIFICATION_DATA;

typedef union _LDR_DLL_NOTIFICATION_DATA {
    LDR_DLL_LOADED_NOTIFICATION_DATA Loaded;
} LDR_DLL_NOTIFICATION_DATA;

#define LDR_DLL_NOTIFICATION_REASON_LOADED 1

typedef VOID (CALLBACK *PLDR_DLL_NOTIFICATION_FUNCTION)(
    ULONG NotificationReason,
    const LDR_DLL_NOTIFICATION_DATA *NotificationData,
    PVOID Context);

typedef LONG (NTAPI *PFN_LdrRegisterDllNotification)(
    ULONG Flags,
    PLDR_DLL_NOTIFICATION_FUNCTION NotificationFunction,
    PVOID Context,
    PVOID *Cookie);

typedef LONG (NTAPI *PFN_LdrUnregisterDllNotification)(PVOID Cookie);
typedef BOOL (WINAPI *PFN_K32EnumProcessModules)(HANDLE hProcess, HMODULE *lphModule, DWORD cb, LPDWORD lpcbNeeded);

static PVOID g_veh_handle = NULL;
static PVOID g_dll_cookie = NULL;
static PFN_LdrUnregisterDllNotification pLdrUnregisterDllNotification = NULL;
static LONG g_initialized = 0;
static HMODULE g_self_mod = NULL;

static void log_unsupported_fault(uintptr_t rip, const uint8_t *code) {
    x86_insn_t insn;
    int len = x86_decode(code, 15, &insn);
    x86_isa_cat_t cat = (len > 0) ? x86_classify(&insn) : ISA_BASE;
    int dump_n = (len > 0) ? len : 12;

    char hex[64], mn[128];
    size_t pos = 0;
    for (int i = 0; i < dump_n && pos + 4 < sizeof(hex); i++) {
        pos += (size_t)snprintf(hex + pos, sizeof(hex) - pos, "%02X ", code[i]);
    }
    if (pos > 0) hex[pos - 1] = '\0';
    else hex[0] = '\0';

    if (len > 0) x86_format_mnemonic(&insn, mn, sizeof(mn));
    else snprintf(mn, sizeof(mn), "<decode-failed>");

    HMODULE mod = NULL;
    wchar_t mod_name[MAX_PATH] = L"<unknown>";
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCWSTR)rip, &mod) && mod) {
        GetModuleFileNameW(mod, mod_name, MAX_PATH);
    }
    uintptr_t rva = mod ? (rip - (uintptr_t)mod) : rip;
    avx2_log_write("[UNHANDLED_UD] TID=%lu RIP=0x%llX (RVA=0x%llX in %ls) [%s] %s (%s)",
                   GetCurrentThreadId(),
                   (unsigned long long)rip, (unsigned long long)rva, mod_name,
                   x86_isa_name(cat), mn, hex);
}

static LONG CALLBACK avx2_veh(PEXCEPTION_POINTERS ep) {
    if (__builtin_expect(!ep || !ep->ExceptionRecord || !ep->ContextRecord, 0))
        return EXCEPTION_CONTINUE_SEARCH;

    DWORD exc_code = ep->ExceptionRecord->ExceptionCode;
    PCONTEXT ctx = ep->ContextRecord;
    uintptr_t rip = (uintptr_t)ctx->Rip;

    if (__builtin_expect(exc_code == STATUS_BREAKPOINT, 0)) {
        if (jit_check_already_patched(rip))
            return EXCEPTION_CONTINUE_EXECUTION;
        return EXCEPTION_CONTINUE_SEARCH;
    }

    if (__builtin_expect(exc_code != STATUS_ILLEGAL_INSTRUCTION, 0))
        return EXCEPTION_CONTINUE_SEARCH;

    const volatile uint8_t *code = (const volatile uint8_t *)rip;
    uint8_t b0 = code[0];

    /* Multi-thread JIT race check: if another thread ALREADY patched `rip` (to 0xE9 JMP, 0xCC fence,
     * or Tier-A native AVX1) after this thread raised #UD, wait out any 0xCC fence and re-execute natively! */
    if (__builtin_expect(b0 == 0xCC || b0 == 0xE9, 0)) {
        if (jit_check_already_patched(rip))
            return EXCEPTION_CONTINUE_EXECUTION;
    }

    /* Hot fast path: VEX-encoded AVX2 / FMA3 / BMI1 / BMI2 */
    if (__builtin_expect(b0 == 0xC5 || b0 == 0xC4, 1)) {
        if (__builtin_expect(avx2_emu_handle_fault(ctx), 1))
            return EXCEPTION_CONTINUE_EXECUTION;
        /* Re-check if another thread Tier-A/Tier-B patched `rip` concurrently while we decoded */
        if (jit_check_already_patched(rip))
            return EXCEPTION_CONTINUE_EXECUTION;
        log_unsupported_fault(rip, (const uint8_t *)rip);
        return EXCEPTION_CONTINUE_SEARCH;
    }

    /* Patched CPUID or LZCNT (UD2 = 0F 0B) */
    if (b0 == 0x0F && code[1] == 0x0B) {
        if (cpuid_table_contains(rip)) {
            cpuid_handle_spoof(ctx);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if (lzcnt_try_handle(ctx, rip)) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    }

    /* Prefixed VEX (67/65) or MOVBE (0F 38 F0/F1) */
    if (avx2_emu_handle_fault(ctx))
        return EXCEPTION_CONTINUE_EXECUTION;

    if (jit_check_already_patched(rip))
        return EXCEPTION_CONTINUE_EXECUTION;

    log_unsupported_fault(rip, (const uint8_t *)rip);
    return EXCEPTION_CONTINUE_SEARCH;
}

static VOID CALLBACK on_dll_notify(
    ULONG reason,
    const LDR_DLL_NOTIFICATION_DATA *data,
    PVOID context)
{
    (void)context;
    if (reason == LDR_DLL_NOTIFICATION_REASON_LOADED && data && data->Loaded.DllBase) {
        HMODULE mod = (HMODULE)data->Loaded.DllBase;
        cpuid_patch_module(mod);
        hooks_patch_module_iat(mod);
    }
}

static void patch_existing_modules(void) {
    /* Always patch main executable first */
    HMODULE main_exe = GetModuleHandleW(NULL);
    if (main_exe) {
        cpuid_patch_module(main_exe);
        hooks_patch_module_iat(main_exe);
    }

    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    PFN_K32EnumProcessModules pEnum = k32
        ? (PFN_K32EnumProcessModules)GetProcAddress(k32, "K32EnumProcessModules")
        : NULL;
    if (!pEnum) return;

    HMODULE stack_mods[256];
    DWORD needed = 0;
    if (!pEnum(GetCurrentProcess(), stack_mods, sizeof(stack_mods), &needed)) return;

    HMODULE *mods = stack_mods;
    HMODULE *heap_mods = NULL;
    if (needed > sizeof(stack_mods)) {
        heap_mods = (HMODULE *)HeapAlloc(GetProcessHeap(), 0, needed);
        if (heap_mods && pEnum(GetCurrentProcess(), heap_mods, needed, &needed)) {
            mods = heap_mods;
        } else {
            needed = sizeof(stack_mods);
        }
    }

    size_t count = needed / sizeof(HMODULE);
    for (size_t i = 0; i < count; i++) {
        if (mods[i] && mods[i] != main_exe) {
            cpuid_patch_module(mods[i]);
            hooks_patch_module_iat(mods[i]);
        }
    }
    if (heap_mods) HeapFree(GetProcessHeap(), 0, heap_mods);
}

static void init_runtime(void) {
    if (InterlockedCompareExchange(&g_initialized, 1, 0) != 0) return;

    avx2_log_init();
    avx2_log_write("=== avx2emu.dll initialized (Ivy Bridge AVX2/FMA3/BMI/MOVBE translator) ===");

    avx2_emu_init();
    jit_patch_init();
    cpuid_patch_init(g_self_mod);

    g_veh_handle = AddVectoredExceptionHandler(1, avx2_veh);
    if (!g_veh_handle) {
        avx2_log_write("[error] AddVectoredExceptionHandler failed (%lu)", GetLastError());
    }

    hooks_init();
    patch_existing_modules();

    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    if (ntdll) {
        PFN_LdrRegisterDllNotification pReg = (PFN_LdrRegisterDllNotification)
            GetProcAddress(ntdll, "LdrRegisterDllNotification");
        pLdrUnregisterDllNotification = (PFN_LdrUnregisterDllNotification)
            GetProcAddress(ntdll, "LdrUnregisterDllNotification");
        if (pReg) {
            pReg(0, on_dll_notify, NULL, &g_dll_cookie);
        }
    }
}

__declspec(dllexport) void avx2emu_ensure_loaded(void) {
    init_runtime();
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_self_mod = hinst;
        DisableThreadLibraryCalls(hinst);
        init_runtime();
    } else if (reason == DLL_PROCESS_DETACH) {
        if (g_dll_cookie && pLdrUnregisterDllNotification && reserved == NULL) {
            pLdrUnregisterDllNotification(g_dll_cookie);
            g_dll_cookie = NULL;
        }
        avx2_emu_flush_stats();
        avx2_log_write("=== avx2emu.dll stats: CPUID_spoofed=%lld AVX2=%lld FMA3=%lld BMI1=%lld BMI2=%lld MOVBE=%lld JIT_inplace=%lld JIT_trampolines=%lld JIT_race_retries=%lld unsupported=%lld ===",
                       (long long)g_emu_stats.cpuid_spoofed,
                       (long long)g_emu_stats.avx2_count,
                       (long long)g_emu_stats.fma3_count,
                       (long long)g_emu_stats.bmi1_count,
                       (long long)g_emu_stats.bmi2_count,
                       (long long)g_emu_stats.movbe_count,
                       (long long)g_jit_stats.inplace_patched,
                       (long long)g_jit_stats.trampolines_built,
                       (long long)g_jit_stats.race_retries,
                       (long long)g_emu_stats.unsupported_count);
        if (reserved == NULL) {
            /* Clean dynamic unload (skip freeing heap/VEH when process is terminating to avoid races with worker threads) */
            if (g_veh_handle) {
                RemoveVectoredExceptionHandler(g_veh_handle);
                g_veh_handle = NULL;
            }
            avx2_emu_shutdown();
            jit_patch_shutdown();
            cpuid_patch_shutdown();
        }
        avx2_log_close();
    }
    return TRUE;
}
