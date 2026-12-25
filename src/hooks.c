#include "hooks.h"
#include "cpuid_patch.h"
#include "x86_decode.h"
#include "log.h"
#include <stdint.h>
#include <string.h>

#ifndef PF_AVX_INSTRUCTIONS_AVAILABLE
#define PF_AVX_INSTRUCTIONS_AVAILABLE 39
#endif
#ifndef PF_AVX2_INSTRUCTIONS_AVAILABLE
#define PF_AVX2_INSTRUCTIONS_AVAILABLE 40
#endif

typedef BOOLEAN (NTAPI *PFN_RtlIsProcessorFeaturePresent)(ULONG ProcessorFeature);
static PFN_RtlIsProcessorFeaturePresent pRtlIsProcessorFeaturePresent = NULL;
static void *g_orig_is_proc_feat = NULL;

static BOOL WINAPI hooked_IsProcessorFeaturePresent(DWORD feature) {
    if (feature == PF_AVX2_INSTRUCTIONS_AVAILABLE || feature == PF_AVX_INSTRUCTIONS_AVAILABLE) {
        return TRUE;
    }
    if (pRtlIsProcessorFeaturePresent) {
        return pRtlIsProcessorFeaturePresent(feature) ? TRUE : FALSE;
    }
    return FALSE;
}

/* Verify function body has >= min_bytes before hitting an early RET+padding boundary,
 * preventing our 12-byte inline detour from spilling into an adjacent function. */
static int function_has_room(const uint8_t *p, size_t min_bytes) {
    size_t off = 0;
    while (off < min_bytes) {
        if (p[off] == 0xCC) return 0;
        x86_insn_t insn;
        int len = x86_decode(p + off, 15, &insn);
        if (len <= 0) return 0;
        off += (size_t)len;
        if (!insn.is_vex && insn.opcode_map == 0) {
            if (insn.opcode == 0xC3 || insn.opcode == 0xC2 ||
                insn.opcode == 0xE9 || insn.opcode == 0xEB ||
                (insn.opcode == 0xFF && insn.has_modrm && insn.reg == 4)) {
                /* Function ended; allow using trailing INT3 (0xCC) alignment padding if present */
                while (off < min_bytes && p[off] == 0xCC) off++;
                return off >= min_bytes;
            }
        }
    }
    return 1;
}

static int install_inline_hook(void *target, void *detour) {
    if (!target || !detour) return 0;
    uint8_t *p = (uint8_t *)target;
    if (!function_has_room(p, 12)) return 0;

    DWORD old_prot = 0;
    if (!VirtualProtect(p, 16, PAGE_EXECUTE_READWRITE, &old_prot)) return 0;

    uint8_t stub[12];
    stub[0] = 0x48; stub[1] = 0xB8; /* mov rax, imm64 */
    uint64_t addr = (uint64_t)(uintptr_t)detour;
    memcpy(stub + 2, &addr, 8);
    stub[10] = 0xFF; stub[11] = 0xE0; /* jmp rax */
    memcpy(p, stub, 12);

    FlushInstructionCache(GetCurrentProcess(), p, 12);
    DWORD dummy = 0;
    VirtualProtect(p, 16, old_prot, &dummy);
    return 1;
}

void hooks_init(void) {
    if (cpuid_is_spoof_disabled()) {
        avx2_log_write("[hook] AVX2EMU_NO_CPUID=1: keeping native IsProcessorFeaturePresent for multi-ISA SSE4.2/AVX1 dispatch");
        return;
    }

    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    if (ntdll) {
        pRtlIsProcessorFeaturePresent = (PFN_RtlIsProcessorFeaturePresent)
            GetProcAddress(ntdll, "RtlIsProcessorFeaturePresent");
    }

    HMODULE kbase = GetModuleHandleW(L"kernelbase.dll");
    if (!kbase) kbase = GetModuleHandleW(L"kernel32.dll");
    if (kbase) {
        g_orig_is_proc_feat = (void *)GetProcAddress(kbase, "IsProcessorFeaturePresent");
    }

    if (g_orig_is_proc_feat && pRtlIsProcessorFeaturePresent) {
        if (install_inline_hook(g_orig_is_proc_feat, (void *)hooked_IsProcessorFeaturePresent)) {
            avx2_log_write("[hook] Inline-hooked IsProcessorFeaturePresent (AVX/AVX2 -> TRUE)");
        } else {
            avx2_log_write("[hook] Inline hook skipped (function <12B); using IAT hooking");
        }
    }
}

void hooks_patch_module_iat(HMODULE mod) {
    if (cpuid_is_spoof_disabled()) return;
    if (!cpuid_should_patch_module(mod)) return;

    uint8_t *base = (uint8_t *)mod;
    IMAGE_DOS_HEADER *dos = (IMAGE_DOS_HEADER *)base;
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return;
    IMAGE_NT_HEADERS64 *nt = (IMAGE_NT_HEADERS64 *)(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64)
        return;

    DWORD img_size = nt->OptionalHeader.SizeOfImage;
    IMAGE_DATA_DIRECTORY imp_dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!imp_dir.VirtualAddress || imp_dir.Size < sizeof(IMAGE_IMPORT_DESCRIPTOR) ||
        imp_dir.VirtualAddress + imp_dir.Size > img_size)
        return;

    IMAGE_IMPORT_DESCRIPTOR *desc = (IMAGE_IMPORT_DESCRIPTOR *)(base + imp_dir.VirtualAddress);
    for (; desc->Name; desc++) {
        if (desc->OriginalFirstThunk == 0 || desc->FirstThunk == 0) continue;
        if (desc->Name >= img_size) continue;
        const char *dll = (const char *)(base + desc->Name);
        if (_stricmp(dll, "kernel32.dll") != 0 &&
            _stricmp(dll, "kernelbase.dll") != 0 &&
            _strnicmp(dll, "api-ms-win-core-processthreads", 30) != 0 &&
            _strnicmp(dll, "api-ms-win-core-sysinfo", 23) != 0)
            continue;

        IMAGE_THUNK_DATA64 *orig = (IMAGE_THUNK_DATA64 *)(base + desc->OriginalFirstThunk);
        IMAGE_THUNK_DATA64 *iat  = (IMAGE_THUNK_DATA64 *)(base + desc->FirstThunk);
        for (; orig->u1.AddressOfData; orig++, iat++) {
            if (IMAGE_SNAP_BY_ORDINAL64(orig->u1.Ordinal)) continue;
            if (orig->u1.AddressOfData + 2 >= img_size) continue;
            IMAGE_IMPORT_BY_NAME *ibn = (IMAGE_IMPORT_BY_NAME *)(base + orig->u1.AddressOfData);
            if (strcmp((const char *)ibn->Name, "IsProcessorFeaturePresent") == 0) {
                DWORD old_prot = 0;
                if (VirtualProtect(&iat->u1.Function, sizeof(ULONGLONG), PAGE_READWRITE, &old_prot)) {
                    iat->u1.Function = (ULONGLONG)(uintptr_t)hooked_IsProcessorFeaturePresent;
                    DWORD dummy = 0;
                    VirtualProtect(&iat->u1.Function, sizeof(ULONGLONG), old_prot, &dummy);
                    avx2_log_write("[hook] IAT-hooked IsProcessorFeaturePresent in %s importer", dll);
                }
            }
        }
    }
}
