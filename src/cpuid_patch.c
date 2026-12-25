#include "cpuid_patch.h"
#include "x86_decode.h"
#include "avx2_emu.h"
#include "log.h"
#include <intrin.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

/* Open-addressing hash table of patched CPUID addresses */
static uintptr_t *g_table = NULL;
static size_t g_cap = 0;
static size_t g_count = 0;
static SRWLOCK g_table_lock = SRWLOCK_INIT;

/* Open-addressing hash table of patched LZCNT sites (F3 [REX] 0F BD -> 0F 0B UD2) */
typedef struct lzcnt_site {
    uintptr_t addr;
    x86_insn_t insn;
} lzcnt_site_t;

static lzcnt_site_t *g_lz_table = NULL;
static size_t g_lz_cap = 0;
static size_t g_lz_count = 0;
static SRWLOCK g_lz_lock = SRWLOCK_INIT;

static HMODULE g_self_mod = NULL;
static wchar_t g_exe_dir[MAX_PATH] = {0};
static size_t  g_exe_dir_len = 0;
static wchar_t g_game_root[MAX_PATH] = {0};
static size_t  g_game_root_len = 0;
static int     g_patch_all = 0;
static int     g_no_cpuid = 0;

int cpuid_is_spoof_disabled(void) {
    return g_no_cpuid;
}

static inline size_t hash_addr(uintptr_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return (size_t)k;
}

static void table_grow_locked(void) {
    size_t new_cap = g_cap ? g_cap * 2 : 1024;
    uintptr_t *nt = (uintptr_t *)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, new_cap * sizeof(uintptr_t));
    if (!nt) return;
    if (g_table) {
        for (size_t i = 0; i < g_cap; i++) {
            if (g_table[i]) {
                size_t idx = hash_addr(g_table[i]) & (new_cap - 1);
                while (nt[idx]) idx = (idx + 1) & (new_cap - 1);
                nt[idx] = g_table[i];
            }
        }
        HeapFree(GetProcessHeap(), 0, g_table);
    }
    g_table = nt;
    g_cap = new_cap;
}

static void table_insert(uintptr_t addr) {
    if (!addr) return;
    AcquireSRWLockExclusive(&g_table_lock);
    if (!g_table || g_count * 2 >= g_cap) table_grow_locked();
    if (g_table) {
        size_t idx = hash_addr(addr) & (g_cap - 1);
        while (g_table[idx] && g_table[idx] != addr) idx = (idx + 1) & (g_cap - 1);
        if (!g_table[idx]) {
            g_table[idx] = addr;
            g_count++;
        }
    }
    ReleaseSRWLockExclusive(&g_table_lock);
}

int cpuid_table_contains(uintptr_t addr) {
    int found = 0;
    AcquireSRWLockShared(&g_table_lock);
    if (g_table && g_cap > 0) {
        size_t idx = hash_addr(addr) & (g_cap - 1);
        while (g_table[idx]) {
            if (g_table[idx] == addr) { found = 1; break; }
            idx = (idx + 1) & (g_cap - 1);
        }
    }
    ReleaseSRWLockShared(&g_table_lock);
    return found;
}

static void lz_grow_locked(void) {
    size_t new_cap = g_lz_cap ? g_lz_cap * 2 : 256;
    lzcnt_site_t *nt = (lzcnt_site_t *)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, new_cap * sizeof(lzcnt_site_t));
    if (!nt) return;
    if (g_lz_table) {
        for (size_t i = 0; i < g_lz_cap; i++) {
            if (g_lz_table[i].addr) {
                size_t idx = hash_addr(g_lz_table[i].addr) & (new_cap - 1);
                while (nt[idx].addr) idx = (idx + 1) & (new_cap - 1);
                nt[idx] = g_lz_table[i];
            }
        }
        HeapFree(GetProcessHeap(), 0, g_lz_table);
    }
    g_lz_table = nt;
    g_lz_cap = new_cap;
}

static void lz_insert(uintptr_t addr, const x86_insn_t *insn) {
    if (!addr || !insn) return;
    AcquireSRWLockExclusive(&g_lz_lock);
    if (!g_lz_table || g_lz_count * 2 >= g_lz_cap) lz_grow_locked();
    if (g_lz_table) {
        size_t idx = hash_addr(addr) & (g_lz_cap - 1);
        while (g_lz_table[idx].addr && g_lz_table[idx].addr != addr)
            idx = (idx + 1) & (g_lz_cap - 1);
        if (!g_lz_table[idx].addr) {
            g_lz_table[idx].addr = addr;
            g_lz_table[idx].insn = *insn;
            g_lz_count++;
        }
    }
    ReleaseSRWLockExclusive(&g_lz_lock);
}

static int lz_lookup(uintptr_t addr, x86_insn_t *out) {
    int found = 0;
    AcquireSRWLockShared(&g_lz_lock);
    if (g_lz_table && g_lz_cap > 0) {
        size_t idx = hash_addr(addr) & (g_lz_cap - 1);
        while (g_lz_table[idx].addr) {
            if (g_lz_table[idx].addr == addr) {
                *out = g_lz_table[idx].insn;
                found = 1;
                break;
            }
            idx = (idx + 1) & (g_lz_cap - 1);
        }
    }
    ReleaseSRWLockShared(&g_lz_lock);
    return found;
}

static int path_contains_ci(const wchar_t *hay, const wchar_t *needle) {
    size_t nl = wcslen(needle);
    for (const wchar_t *p = hay; *p; p++) {
        if (_wcsnicmp(p, needle, nl) == 0) return 1;
    }
    return 0;
}

void cpuid_patch_init(HMODULE self_mod) {
    g_self_mod = self_mod;

    wchar_t env[16];
    if (GetEnvironmentVariableW(L"AVX2EMU_NO_CPUID", env, 16) > 0 && env[0] == L'1')
        g_no_cpuid = 1;
    if (GetEnvironmentVariableW(L"AVX2EMU_PATCH_ALL", env, 16) > 0 && env[0] == L'1')
        g_patch_all = 1;

    DWORD n = GetModuleFileNameW(NULL, g_exe_dir, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        wchar_t *slash = wcsrchr(g_exe_dir, L'\\');
        if (slash) {
            slash[1] = L'\0';
            g_exe_dir_len = wcslen(g_exe_dir);

            /* Detect Unreal Engine layout (<GameRoot>\<Project>\Binaries\Win64\) so Engine\Binaries\ is covered too */
            wcscpy(g_game_root, g_exe_dir);
            for (const wchar_t *p = g_game_root; *p; p++) {
                if (_wcsnicmp(p, L"\\Binaries\\Win64\\", 16) == 0 && p > g_game_root) {
                    /* Step up one more parent directory (<Project>) to <GameRoot>\ */
                    const wchar_t *prev = p - 1;
                    while (prev > g_game_root && *prev != L'\\') prev--;
                    if (*prev == L'\\') {
                        g_game_root[(size_t)(prev - g_game_root) + 1] = L'\0';
                        g_game_root_len = wcslen(g_game_root);
                    }
                    break;
                }
            }
        }
    }
}

void cpuid_patch_shutdown(void) {
    AcquireSRWLockExclusive(&g_table_lock);
    if (g_table) {
        HeapFree(GetProcessHeap(), 0, g_table);
        g_table = NULL;
        g_cap = 0;
        g_count = 0;
    }
    ReleaseSRWLockExclusive(&g_table_lock);

    AcquireSRWLockExclusive(&g_lz_lock);
    if (g_lz_table) {
        HeapFree(GetProcessHeap(), 0, g_lz_table);
        g_lz_table = NULL;
        g_lz_cap = 0;
        g_lz_count = 0;
    }
    ReleaseSRWLockExclusive(&g_lz_lock);
}

int cpuid_should_patch_module(HMODULE mod) {
    if (!mod || mod == g_self_mod) return 0;

    wchar_t path[MAX_PATH * 2];
    DWORD n = GetModuleFileNameW(mod, path, MAX_PATH * 2);
    if (n == 0 || n >= MAX_PATH * 2) return 0;

    if (path_contains_ci(path, L"\\Windows\\")) return 0;

    const wchar_t *base = wcsrchr(path, L'\\');
    base = base ? (base + 1) : path;
    if (_wcsicmp(base, L"avx2emu.dll") == 0) return 0;
    if (_wcsicmp(base, L"version.dll") == 0) {
        wchar_t self_path[MAX_PATH * 2];
        if (g_self_mod && GetModuleFileNameW(g_self_mod, self_path, MAX_PATH * 2) > 0) {
            wchar_t *s1 = wcsrchr(self_path, L'\\');
            if (s1) {
                *s1 = L'\0';
                if (_wcsnicmp(path, self_path, wcslen(self_path)) == 0) return 0;
            }
        }
    }

    if (mod == GetModuleHandleW(NULL)) return 1;
    if (g_patch_all) return 1;
    if (g_exe_dir_len > 0 && _wcsnicmp(path, g_exe_dir, g_exe_dir_len) == 0) return 1;
    if (g_game_root_len > 0 && _wcsnicmp(path, g_game_root, g_game_root_len) == 0) return 1;
    return 0;
}

static int is_valid_leaf_cpuid(const uint8_t *cpuid_ptr, const uint8_t *end) {
    const uint8_t *p = cpuid_ptr + 2;
    for (int step = 0; step < 16; step++) {
        if (p >= end) return (step >= 2);
        if (p + 1 < end && p[0] == 0x00 && p[1] == 0x00) return 0;

        x86_insn_t insn;
        int len = x86_decode(p, (size_t)(end - p), &insn);
        if (len <= 0) return 0;

        if (!insn.is_vex && insn.opcode_map == 0) {
            uint8_t op = insn.opcode;
            if ((op >= 0xE4 && op <= 0xEF && op != 0xE8 && op != 0xE9 && op != 0xEB) ||
                op == 0xF4 || op == 0xFA || op == 0xFB || op == 0xCF || op == 0xCC)
                return 0;
            if (op == 0xC3 || op == 0xC2 || op == 0xE9 || op == 0xEB || op == 0xE8 ||
                (op >= 0x70 && op <= 0x7F) ||
                (op == 0xFF && insn.has_modrm && (insn.reg == 2 || insn.reg == 4)))
                return 1;
        } else if (!insn.is_vex && insn.opcode_map == 1) {
            if (insn.opcode >= 0x80 && insn.opcode <= 0x8F) return 1;
        }
        p += len;
        if (step >= 6) return 1;
    }
    return 1;
}

static int patch_one_cpuid(uint8_t *addr) {
    if (addr[0] != 0x0F || addr[1] != 0xA2) return 0;
    DWORD old_prot = 0;
    if (!VirtualProtect(addr, 2, PAGE_EXECUTE_READWRITE, &old_prot)) return 0;
    addr[0] = 0x0F;
    addr[1] = 0x0B; /* UD2 */
    DWORD dummy = 0;
    VirtualProtect(addr, 2, old_prot, &dummy);
    table_insert((uintptr_t)addr);
    return 1;
}

static int patch_one_lzcnt(uint8_t *addr, const x86_insn_t *insn) {
    if (insn->len < 4 || (addr[0] == 0x0F && addr[1] == 0x0B)) return 0;
    lz_insert((uintptr_t)addr, insn);
    DWORD old_prot = 0;
    if (!VirtualProtect(addr, 2, PAGE_EXECUTE_READWRITE, &old_prot)) return 0;
    addr[0] = 0x0F;
    addr[1] = 0x0B; /* UD2 traps to VEH instead of silently executing BSR on Ivy Bridge! */
    DWORD dummy = 0;
    VirtualProtect(addr, 2, old_prot, &dummy);
    return 1;
}

static void scan_and_patch_range(uint8_t *start, uint8_t *end, int strict_leaf_check,
                                 int *out_cpuid, int *out_lzcnt) {
    uint8_t *p = start;
    while (p + 2 <= end) {
        if (*p == 0xCC || *p == 0x90) { p++; continue; }
        if (strict_leaf_check && p[0] == 0x00 && p[1] == 0x00) { p += 2; continue; }
        x86_insn_t insn;
        int len = x86_decode(p, (size_t)(end - p), &insn);
        if (len <= 0) { p++; continue; }
        x86_isa_cat_t cat = x86_classify(&insn);
        if (!g_no_cpuid && cat == ISA_CPUID && len == 2) {
            if (!strict_leaf_check || is_valid_leaf_cpuid(p, end)) {
                *out_cpuid += patch_one_cpuid(p);
            }
        } else if (cat == ISA_LZCNT && !strict_leaf_check) {
            /* Patch LZCNT inside verified .pdata functions so Ivy Bridge never silently executes BSR */
            *out_lzcnt += patch_one_lzcnt(p, &insn);
        }
        p += len;
    }
}

static int cmp_rf_begin(const void *a, const void *b) {
    const RUNTIME_FUNCTION *ra = (const RUNTIME_FUNCTION *)a;
    const RUNTIME_FUNCTION *rb = (const RUNTIME_FUNCTION *)b;
    return (ra->BeginAddress > rb->BeginAddress) - (ra->BeginAddress < rb->BeginAddress);
}

int cpuid_patch_module(HMODULE mod) {
    if (!cpuid_should_patch_module(mod)) return 0;

    uint8_t *base = (uint8_t *)mod;
    IMAGE_DOS_HEADER *dos = (IMAGE_DOS_HEADER *)base;
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return 0;
    IMAGE_NT_HEADERS64 *nt = (IMAGE_NT_HEADERS64 *)(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64)
        return 0;

    int total_cpuid = 0;
    int total_lzcnt = 0;
    DWORD img_size = nt->OptionalHeader.SizeOfImage;

    RUNTIME_FUNCTION *sorted_rf = NULL;
    const RUNTIME_FUNCTION *rf_list = NULL;
    size_t rf_count = 0;

    IMAGE_DATA_DIRECTORY exc = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
    if (exc.VirtualAddress && exc.Size >= sizeof(RUNTIME_FUNCTION) &&
        exc.VirtualAddress + exc.Size <= img_size) {
        const RUNTIME_FUNCTION *raw_rf = (const RUNTIME_FUNCTION *)(base + exc.VirtualAddress);
        rf_count = exc.Size / sizeof(RUNTIME_FUNCTION);
        int is_sorted = 1;
        for (size_t i = 1; i < rf_count; i++) {
            if (raw_rf[i].BeginAddress < raw_rf[i - 1].BeginAddress) { is_sorted = 0; break; }
        }
        if (is_sorted) {
            rf_list = raw_rf;
        } else {
            sorted_rf = (RUNTIME_FUNCTION *)HeapAlloc(GetProcessHeap(), 0, rf_count * sizeof(RUNTIME_FUNCTION));
            if (sorted_rf) {
                memcpy(sorted_rf, raw_rf, rf_count * sizeof(RUNTIME_FUNCTION));
                qsort(sorted_rf, rf_count, sizeof(RUNTIME_FUNCTION), cmp_rf_begin);
                rf_list = sorted_rf;
            } else {
                rf_list = raw_rf;
            }
        }

        for (size_t i = 0; i < rf_count; i++) {
            if (rf_list[i].BeginAddress < rf_list[i].EndAddress && rf_list[i].EndAddress <= img_size) {
                scan_and_patch_range(base + rf_list[i].BeginAddress,
                                     base + rf_list[i].EndAddress, 0,
                                     &total_cpuid, &total_lzcnt);
            }
        }
    }

    if (!g_no_cpuid) {
        IMAGE_SECTION_HEADER *sec = IMAGE_FIRST_SECTION(nt);
        size_t rf_idx = 0;
        for (WORD i = 0; i < nt->FileHeader.NumberOfSections; i++) {
            if (!(sec[i].Characteristics & IMAGE_SCN_MEM_EXECUTE)) continue;
            DWORD vsize = sec[i].Misc.VirtualSize ? sec[i].Misc.VirtualSize : sec[i].SizeOfRawData;
            DWORD sec_start = sec[i].VirtualAddress;
            DWORD sec_end = sec_start + vsize;
            if (sec_end > img_size) continue;

            if (!rf_list || rf_count == 0) {
                scan_and_patch_range(base + sec_start, base + sec_end, 1, &total_cpuid, &total_lzcnt);
                continue;
            }

            DWORD cur = sec_start;
            while (rf_idx < rf_count && rf_list[rf_idx].EndAddress <= sec_start) rf_idx++;
            for (size_t j = rf_idx; j < rf_count && rf_list[j].BeginAddress < sec_end; j++) {
                DWORD fn_b = rf_list[j].BeginAddress;
                DWORD fn_e = rf_list[j].EndAddress;
                if (fn_b > cur) {
                    DWORD gap_end = fn_b < sec_end ? fn_b : sec_end;
                    if (gap_end >= cur + 2) {
                        scan_and_patch_range(base + cur, base + gap_end, 1, &total_cpuid, &total_lzcnt);
                    }
                }
                if (fn_e > cur) cur = fn_e;
            }
            if (cur + 2 <= sec_end) {
                scan_and_patch_range(base + cur, base + sec_end, 1, &total_cpuid, &total_lzcnt);
            }
        }
    }

    if (sorted_rf) HeapFree(GetProcessHeap(), 0, sorted_rf);

    if (total_cpuid > 0 || total_lzcnt > 0) {
        FlushInstructionCache(GetCurrentProcess(), base, img_size);
        wchar_t path[MAX_PATH * 2];
        GetModuleFileNameW(mod, path, MAX_PATH * 2);
        avx2_log_write("[patch] Patched %d CPUID site(s) and %d LZCNT site(s) in %ls",
                       total_cpuid, total_lzcnt, path);
    }
    return total_cpuid + total_lzcnt;
}

void cpuid_handle_spoof(PCONTEXT ctx) {
    int regs[4] = {0, 0, 0, 0};
    int leaf = (int)(uint32_t)ctx->Rax;
    int subleaf = (int)(uint32_t)ctx->Rcx;
    __cpuidex(regs, leaf, subleaf);

    if (leaf == 1) {
        regs[2] |= (1 << 12) | (1 << 22); /* FMA3 | MOVBE */
    } else if (leaf == 7 && subleaf == 0) {
        regs[1] |= (1 << 3) | (1 << 5) | (1 << 8); /* BMI1 | AVX2 | BMI2 */
    }

    ctx->Rax = (uint32_t)regs[0];
    ctx->Rbx = (uint32_t)regs[1];
    ctx->Rcx = (uint32_t)regs[2];
    ctx->Rdx = (uint32_t)regs[3];
    ctx->Rip += 2;
    InterlockedIncrement64(&g_emu_stats.cpuid_spoofed);
}

int lzcnt_try_handle(PCONTEXT ctx, uintptr_t rip) {
    x86_insn_t insn;
    if (!lz_lookup(rip, &insn)) return 0;

    uint64_t *gprs = (uint64_t *)&ctx->Rax;
    uint64_t next_rip = rip + insn.len;
    uintptr_t ea = 0;
    if (insn.mod != 3) {
        if (insn.mod == 0 && insn.rm == 5) {
            ea = (uintptr_t)(next_rip + insn.disp);
        } else if (insn.rm == 4 && insn.has_sib) {
            uint64_t base = (insn.mod == 0 && insn.sib_base == 5) ? 0 : gprs[x86_base_ext(&insn)];
            int idx_reg = x86_index_ext(&insn);
            uint64_t idx = (idx_reg == 4) ? 0 : (gprs[idx_reg] << insn.sib_scale);
            ea = (uintptr_t)(base + idx + insn.disp);
        } else {
            ea = (uintptr_t)(gprs[x86_rm_ext(&insn)] + insn.disp);
        }
        if (insn.has_67) ea &= 0xFFFFFFFFULL;
        if (insn.seg_prefix == 0x65) ea += (uintptr_t)__readgsqword(0x30);
    }

    int dst = x86_reg_ext(&insn);
    int rm  = x86_rm_ext(&insn);
    uint64_t res = 0;
    int cf = 0;

    if (insn.rex_w) {
        uint64_t src = (insn.mod == 3) ? gprs[rm] : *(const uint64_t *)ea;
        if (src == 0) { res = 64; cf = 1; }
        else res = (uint64_t)__builtin_clzll(src);
        gprs[dst] = res;
    } else if (insn.has_66) {
        uint16_t src = (insn.mod == 3) ? (uint16_t)gprs[rm] : *(const uint16_t *)ea;
        if (src == 0) { res = 16; cf = 1; }
        else res = (uint64_t)(__builtin_clz((uint32_t)src) - 16);
        gprs[dst] = (gprs[dst] & ~0xFFFFULL) | (res & 0xFFFFULL);
    } else {
        uint32_t src = (insn.mod == 3) ? (uint32_t)gprs[rm] : *(const uint32_t *)ea;
        if (src == 0) { res = 32; cf = 1; }
        else res = (uint64_t)__builtin_clz(src);
        gprs[dst] = (uint32_t)res; /* zero-extend 32 -> 64 */
    }

    /* Intel SDM LZCNT flags: CF = (src == 0), ZF = (dst == 0) */
    DWORD ef = ctx->EFlags & ~((1UL << 0) | (1UL << 6));
    if (cf) ef |= (1UL << 0);
    if (res == 0) ef |= (1UL << 6);
    ctx->EFlags = ef;
    ctx->Rip = next_rip;
    InterlockedIncrement64(&g_emu_stats.bmi1_count);
    return 1;
}
