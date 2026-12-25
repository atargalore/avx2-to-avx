#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <tlhelp32.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include "x86_decode.h"

/* ==================== --translate ==================== */
static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int cmd_translate(const wchar_t *hex_w) {
    uint8_t bytes[32];
    size_t n = 0;
    const wchar_t *p = hex_w;
    while (*p && n < sizeof(bytes)) {
        while (*p == L' ' || *p == L'\t' || *p == L',' || *p == L'-') p++;
        if (*p == L'0' && (p[1] == L'x' || p[1] == L'X')) p += 2;
        if (!*p) break;
        int hi = hex_val((char)*p++);
        if (hi < 0) { fprintf(stderr, "Invalid hex digit.\n"); return 1; }
        int lo = 0;
        if (*p && hex_val((char)*p) >= 0) lo = hex_val((char)*p++);
        else { fprintf(stderr, "Odd number of hex digits.\n"); return 1; }
        bytes[n++] = (uint8_t)((hi << 4) | lo);
    }
    if (n == 0) { fprintf(stderr, "No bytes provided.\n"); return 1; }

    x86_insn_t insn;
    int len = x86_decode(bytes, n, &insn);
    if (len <= 0) {
        printf("Failed to decode instruction bytes.\n");
        return 1;
    }
    x86_isa_cat_t cat = x86_classify(&insn);
    char mn[160], tr[512];
    x86_format_mnemonic(&insn, mn, sizeof(mn));
    x86_format_avx1_translation(&insn, tr, sizeof(tr));

    printf("Bytes (%d):       ", len);
    for (int i = 0; i < len; i++) printf("%02X ", bytes[i]);
    printf("\nCategory:        %s\n", x86_isa_name(cat));
    printf("Instruction:     %s\n", mn);
    printf("Ivy Bridge eq.:  %s\n", tr);
    return 0;
}

/* ==================== --scan ==================== */
typedef struct scan_sample {
    uint32_t rva;
    x86_isa_cat_t cat;
    char mn[128];
} scan_sample_t;

typedef struct scan_stats {
    size_t cpuid;
    size_t avx2;
    size_t fma3;
    size_t bmi1;
    size_t bmi2;
    size_t movbe;
    size_t evex;
    size_t lzcnt;
    int has_is_proc_feat;
    scan_sample_t samples[32];
    size_t sample_count;
} scan_stats_t;

static uint8_t *rva_to_ptr(uint8_t *file_buf, size_t file_size, IMAGE_NT_HEADERS64 *nt, DWORD rva, DWORD *max_out) {
    IMAGE_SECTION_HEADER *sec = IMAGE_FIRST_SECTION(nt);
    for (WORD i = 0; i < nt->FileHeader.NumberOfSections; i++) {
        DWORD va = sec[i].VirtualAddress;
        DWORD raw_sz = sec[i].SizeOfRawData;
        DWORD vsize = sec[i].Misc.VirtualSize ? sec[i].Misc.VirtualSize : raw_sz;
        DWORD span = raw_sz < vsize ? raw_sz : vsize;
        if (rva >= va && rva < va + span) {
            DWORD off = sec[i].PointerToRawData + (rva - va);
            if (off < file_size) {
                if (max_out) {
                    DWORD avail = (DWORD)(file_size - off);
                    DWORD sec_avail = span - (rva - va);
                    *max_out = avail < sec_avail ? avail : sec_avail;
                }
                return file_buf + off;
            }
        }
    }
    return NULL;
}

static void record_stat(scan_stats_t *st, uint32_t rva, const x86_insn_t *insn, x86_isa_cat_t cat) {
    switch (cat) {
    case ISA_CPUID: st->cpuid++; break;
    case ISA_AVX2:  st->avx2++;  break;
    case ISA_FMA3:  st->fma3++;  break;
    case ISA_BMI1:  st->bmi1++;  break;
    case ISA_BMI2:  st->bmi2++;  break;
    case ISA_MOVBE: st->movbe++; break;
    case ISA_EVEX:  st->evex++;  break;
    case ISA_LZCNT: st->lzcnt++; break;
    default: return;
    }
    if (st->sample_count < 32 && cat != ISA_CPUID && cat != ISA_LZCNT) {
        scan_sample_t *s = &st->samples[st->sample_count++];
        s->rva = rva;
        s->cat = cat;
        x86_format_mnemonic(insn, s->mn, sizeof(s->mn));
    }
}

static void scan_range(scan_stats_t *st, const uint8_t *buf, size_t len, uint32_t base_rva) {
    size_t off = 0;
    while (off < len) {
        if (buf[off] == 0xCC) { off++; continue; }
        x86_insn_t insn;
        int ilen = x86_decode(buf + off, len - off, &insn);
        if (ilen <= 0) { off++; continue; }
        x86_isa_cat_t cat = x86_classify(&insn);
        if (cat != ISA_BASE) record_stat(st, base_rva + (uint32_t)off, &insn, cat);
        off += (size_t)ilen;
    }
}

static int cmd_scan(const wchar_t *path) {
    HANDLE hf = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) {
        fwprintf(stderr, L"Cannot open file: %ls (error %lu)\n", path, GetLastError());
        return 1;
    }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart < 64 || fsz.QuadPart > (1LL << 31)) {
        CloseHandle(hf);
        fwprintf(stderr, L"Invalid or unsupported file size.\n");
        return 1;
    }
    size_t file_size = (size_t)fsz.QuadPart;
    uint8_t *buf = (uint8_t *)malloc(file_size);
    if (!buf) { CloseHandle(hf); fprintf(stderr, "Out of memory.\n"); return 1; }

    size_t total_read = 0;
    while (total_read < file_size) {
        DWORD chunk = (file_size - total_read) > (64u << 20) ? (64u << 20) : (DWORD)(file_size - total_read);
        DWORD got = 0;
        if (!ReadFile(hf, buf + total_read, chunk, &got, NULL) || got == 0) break;
        total_read += got;
    }
    CloseHandle(hf);

    IMAGE_DOS_HEADER *dos = (IMAGE_DOS_HEADER *)buf;
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || (size_t)dos->e_lfanew + sizeof(IMAGE_NT_HEADERS64) > file_size) {
        free(buf);
        fprintf(stderr, "Not a valid PE file.\n");
        return 1;
    }
    IMAGE_NT_HEADERS64 *nt = (IMAGE_NT_HEADERS64 *)(buf + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) {
        free(buf);
        fprintf(stderr, "Invalid PE signature.\n");
        return 1;
    }
    if (nt->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64) {
        free(buf);
        fprintf(stderr, "Not a 64-bit (x64) PE binary (Machine=0x%04X).\n", nt->FileHeader.Machine);
        return 1;
    }

    scan_stats_t st;
    memset(&st, 0, sizeof(st));

    /* Check imports for IsProcessorFeaturePresent */
    IMAGE_DATA_DIRECTORY imp_dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (imp_dir.VirtualAddress && imp_dir.Size >= sizeof(IMAGE_IMPORT_DESCRIPTOR)) {
        DWORD max_imp = 0;
        IMAGE_IMPORT_DESCRIPTOR *desc = (IMAGE_IMPORT_DESCRIPTOR *)rva_to_ptr(buf, file_size, nt, imp_dir.VirtualAddress, &max_imp);
        if (desc) {
            size_t cnt = max_imp / sizeof(IMAGE_IMPORT_DESCRIPTOR);
            for (size_t d = 0; d < cnt && desc[d].Name; d++) {
                DWORD oft_rva = desc[d].OriginalFirstThunk ? desc[d].OriginalFirstThunk : desc[d].FirstThunk;
                DWORD max_oft = 0;
                IMAGE_THUNK_DATA64 *th = (IMAGE_THUNK_DATA64 *)rva_to_ptr(buf, file_size, nt, oft_rva, &max_oft);
                if (!th) continue;
                size_t tcnt = max_oft / sizeof(IMAGE_THUNK_DATA64);
                for (size_t t = 0; t < tcnt && th[t].u1.AddressOfData; t++) {
                    if (IMAGE_SNAP_BY_ORDINAL64(th[t].u1.Ordinal)) continue;
                    DWORD max_nm = 0;
                    IMAGE_IMPORT_BY_NAME *ibn = (IMAGE_IMPORT_BY_NAME *)rva_to_ptr(buf, file_size, nt, (DWORD)th[t].u1.AddressOfData, &max_nm);
                    if (ibn && max_nm > 26 && strcmp((const char *)ibn->Name, "IsProcessorFeaturePresent") == 0) {
                        st.has_is_proc_feat = 1;
                    }
                }
            }
        }
    }

    /* Scan executable sections using .pdata where available */
    IMAGE_DATA_DIRECTORY exc = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
    int used_pdata = 0;
    if (exc.VirtualAddress && exc.Size >= sizeof(RUNTIME_FUNCTION)) {
        DWORD max_exc = 0;
        RUNTIME_FUNCTION *rf = (RUNTIME_FUNCTION *)rva_to_ptr(buf, file_size, nt, exc.VirtualAddress, &max_exc);
        if (rf) {
            DWORD avail = exc.Size < max_exc ? exc.Size : max_exc;
            size_t nrf = avail / sizeof(RUNTIME_FUNCTION);
            for (size_t k = 0; k < nrf; k++) {
                if (rf[k].BeginAddress < rf[k].EndAddress) {
                    DWORD max_code = 0;
                    uint8_t *code = rva_to_ptr(buf, file_size, nt, rf[k].BeginAddress, &max_code);
                    if (code) {
                        DWORD flen = rf[k].EndAddress - rf[k].BeginAddress;
                        if (flen > max_code) flen = max_code;
                        scan_range(&st, code, flen, rf[k].BeginAddress);
                        used_pdata = 1;
                    }
                }
            }
        }
    }
    if (!used_pdata) {
        IMAGE_SECTION_HEADER *sec = IMAGE_FIRST_SECTION(nt);
        for (WORD i = 0; i < nt->FileHeader.NumberOfSections; i++) {
            if (!(sec[i].Characteristics & IMAGE_SCN_MEM_EXECUTE)) continue;
            if (sec[i].PointerToRawData >= file_size) continue;
            DWORD len = sec[i].SizeOfRawData;
            if (sec[i].PointerToRawData + len > file_size) len = (DWORD)(file_size - sec[i].PointerToRawData);
            scan_range(&st, buf + sec[i].PointerToRawData, len, sec[i].VirtualAddress);
        }
    }

    free(buf);

    size_t total_emu = st.avx2 + st.fma3 + st.bmi1 + st.bmi2 + st.movbe;
    wprintf(L"Scan Report: %ls\n", path);
    printf("Architecture:               x86-64 (PE32+)\n");
    printf("Method:                     %s\n", used_pdata ? ".pdata function boundaries" : "raw executable sections");
    printf("Imports IsProcessorFeature: %s\n", st.has_is_proc_feat ? "YES" : "no");
    printf("CPUID sites:                %zu\n", st.cpuid);
    printf("AVX2 instructions:          %zu\n", st.avx2);
    printf("FMA3 instructions:          %zu\n", st.fma3);
    printf("BMI1 instructions:          %zu\n", st.bmi1);
    printf("BMI2 instructions:          %zu\n", st.bmi2);
    printf("MOVBE instructions:         %zu\n", st.movbe);
    printf("LZCNT (F3 0F BD) sites:     %zu\n", st.lzcnt);
    printf("AVX-512 (EVEX) found:       %zu\n", st.evex);

    if (st.sample_count > 0) {
        printf("\nSample non-Ivy-Bridge instructions (up to 32):\n");
        for (size_t i = 0; i < st.sample_count; i++) {
            printf("  RVA 0x%08X  [%-7s]  %s\n",
                   st.samples[i].rva, x86_isa_name(st.samples[i].cat), st.samples[i].mn);
        }
    }

    printf("\nVerdict: ");
    if (total_emu == 0 && (st.cpuid > 0 || st.has_is_proc_feat)) {
        printf("Pure CPUID/feature-check gate! Zero AVX2/FMA3/BMI/MOVBE instructions in code.\n");
        printf("         avx2run.exe will bypass the check at full native Ivy Bridge speed.\n");
    } else if (total_emu == 0) {
        printf("No AVX2/FMA3/BMI/MOVBE instructions or CPUID gates detected.\n");
    } else {
        printf("%zu AVX2/FMA3/BMI/MOVBE instruction(s) found. avx2run.exe will emulate them at runtime.\n", total_emu);
        if (total_emu > 5000) {
            printf("         (Note: heavy AVX2 usage may run slowly under trap-and-emulate.)\n");
        }
    }
    if (st.evex > 0) {
        printf("Warning: %zu AVX-512 (EVEX) instruction(s) found (not emulated).\n", st.evex);
    }
    return 0;
}

/* ==================== Launcher ==================== */
static void print_usage(void) {
    printf("avx2run - AVX2/FMA3/BMI1/BMI2/MOVBE Translator & CPUID Spoofer for Intel Ivy Bridge\n\n");
    printf("Usage:\n");
    printf("  avx2run.exe [options] <game.exe> [args...]\n");
    printf("  avx2run.exe --scan <file.exe|file.dll>\n");
    printf("  avx2run.exe --translate \"<hex bytes>\"\n\n");
    printf("Options:\n");
    printf("  --log <file>   Write runtime log to <file>\n");
    printf("  --cwd <dir>    Set working directory for target (default: target's folder)\n");
    printf("  --keep-cwd     Keep caller's current working directory\n");
    printf("  --no-cpuid     Do not spoof CPUID/IsProcessorFeaturePresent (recommended when game has SSE4/AVX1 fallbacks)\n");
    printf("  --no-jit       Disable live AVX1 in-place/trampoline JIT hot-patching\n");
    printf("  --patch-all    Also patch CPUID/LZCNT in non-Windows DLLs outside game directory\n");
    printf("  --wait         Wait for target process to exit and return its exit code\n");
    printf("  --quiet        Suppress launcher status messages\n\n");
    printf("Steam Launch Options example (use -- before %%command%% to discard launcher wrapper):\n");
    printf("  \"f:\\ai\\avx2emu\\avx2run.exe\" --no-cpuid \"C:\\Path\\To\\Game-Shipping.exe\" -nobattleye -- %%command%%\n");
}

static void quote_arg(wchar_t *dst, size_t cap, const wchar_t *arg) {
    int need_q = (arg[0] == L'\0' || wcschr(arg, L' ') || wcschr(arg, L'\t') || wcschr(arg, L'"'));
    size_t pos = wcslen(dst);
    if (!need_q) {
        if (pos + wcslen(arg) + 1 < cap) wcscat(dst, arg);
        return;
    }
    if (pos + 1 < cap) dst[pos++] = L'"';
    unsigned bs = 0;
    for (const wchar_t *p = arg; *p && pos + 4 < cap; p++) {
        if (*p == L'\\') {
            bs++;
        } else if (*p == L'"') {
            for (unsigned k = 0; k < bs * 2 + 1 && pos + 2 < cap; k++) dst[pos++] = L'\\';
            bs = 0;
            dst[pos++] = L'"';
        } else {
            for (unsigned k = 0; k < bs && pos + 2 < cap; k++) dst[pos++] = L'\\';
            bs = 0;
            dst[pos++] = *p;
        }
    }
    for (unsigned k = 0; k < bs * 2 && pos + 2 < cap; k++) dst[pos++] = L'\\';
    if (pos + 1 < cap) dst[pos++] = L'"';
    dst[pos] = L'\0';
}

/* Confirm module presence in 64-bit child when GetExitCodeThread (32-bit DWORD) is 0
 * due to a 4 GB-aligned high-entropy ASLR DLL base address (0x00007FFx00000000). */
static int remote_has_module(DWORD pid, const wchar_t *dll_full_path) {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, pid);
    if (snap == INVALID_HANDLE_VALUE) return 0;
    MODULEENTRY32W me;
    me.dwSize = sizeof(me);
    int found = 0;
    if (Module32FirstW(snap, &me)) {
        do {
            if (_wcsicmp(me.szExePath, dll_full_path) == 0 ||
                _wcsicmp(me.szModule, L"avx2emu.dll") == 0) {
                found = 1;
                break;
            }
        } while (Module32NextW(snap, &me));
    }
    CloseHandle(snap);
    return found;
}

int wmain(int argc, wchar_t **argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }

    int opt_wait = 0, opt_quiet = 0, opt_no_cpuid = 0, opt_no_jit = 0, opt_patch_all = 0, opt_keep_cwd = 0;
    const wchar_t *opt_log = NULL;
    const wchar_t *opt_cwd = NULL;
    int target_idx = -1;

    for (int i = 1; i < argc; i++) {
        if (wcscmp(argv[i], L"--help") == 0 || wcscmp(argv[i], L"-h") == 0) {
            print_usage();
            return 0;
        } else if (wcscmp(argv[i], L"--scan") == 0 && i + 1 < argc) {
            return cmd_scan(argv[i + 1]);
        } else if (wcscmp(argv[i], L"--translate") == 0 && i + 1 < argc) {
            return cmd_translate(argv[i + 1]);
        } else if (wcscmp(argv[i], L"--wait") == 0) {
            opt_wait = 1;
        } else if (wcscmp(argv[i], L"--quiet") == 0) {
            opt_quiet = 1;
        } else if (wcscmp(argv[i], L"--no-cpuid") == 0) {
            opt_no_cpuid = 1;
        } else if (wcscmp(argv[i], L"--no-jit") == 0) {
            opt_no_jit = 1;
        } else if (wcscmp(argv[i], L"--patch-all") == 0) {
            opt_patch_all = 1;
        } else if (wcscmp(argv[i], L"--keep-cwd") == 0) {
            opt_keep_cwd = 1;
        } else if (wcscmp(argv[i], L"--cwd") == 0 && i + 1 < argc) {
            opt_cwd = argv[++i];
        } else if (wcscmp(argv[i], L"--log") == 0 && i + 1 < argc) {
            opt_log = argv[++i];
        } else {
            target_idx = i;
            break;
        }
    }

    if (target_idx < 0) {
        print_usage();
        return 1;
    }

    const wchar_t *target = argv[target_idx];

    /* Locate avx2emu.dll next to avx2run.exe */
    wchar_t dll_path[MAX_PATH * 2];
    DWORD n = GetModuleFileNameW(NULL, dll_path, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) {
        fprintf(stderr, "Failed to resolve avx2run.exe path.\n");
        return 1;
    }
    wchar_t *slash = wcsrchr(dll_path, L'\\');
    if (slash) wcscpy(slash + 1, L"avx2emu.dll");
    else wcscpy(dll_path, L"avx2emu.dll");

    if (GetFileAttributesW(dll_path) == INVALID_FILE_ATTRIBUTES) {
        fwprintf(stderr, L"Missing emulator DLL: %ls\n", dll_path);
        return 1;
    }

    /* Set configuration env vars for child */
    if (opt_log) SetEnvironmentVariableW(L"AVX2EMU_LOG", opt_log);
    if (opt_no_cpuid) SetEnvironmentVariableW(L"AVX2EMU_NO_CPUID", L"1");
    if (opt_no_jit) SetEnvironmentVariableW(L"AVX2EMU_NO_JIT", L"1");
    if (opt_patch_all) SetEnvironmentVariableW(L"AVX2EMU_PATCH_ALL", L"1");

    /* Resolve target working directory (default: target executable's directory) */
    wchar_t target_full[MAX_PATH * 2] = {0};
    wchar_t auto_cwd[MAX_PATH * 2] = {0};
    const wchar_t *launch_cwd = NULL;
    if (opt_cwd) {
        launch_cwd = opt_cwd;
    } else if (!opt_keep_cwd) {
        wchar_t *file_part = NULL;
        DWORD fn = GetFullPathNameW(target, MAX_PATH * 2, target_full, &file_part);
        if (fn > 0 && fn < MAX_PATH * 2 && GetFileAttributesW(target_full) != INVALID_FILE_ATTRIBUTES) {
            wcscpy(auto_cwd, target_full);
            wchar_t *last_sep = wcsrchr(auto_cwd, L'\\');
            if (!last_sep) last_sep = wcsrchr(auto_cwd, L'/');
            if (last_sep) {
                *last_sep = L'\0';
                launch_cwd = auto_cwd;
            }
        }
    }

    /* Build target command line (stop forwarding if `--` separator is encountered so `-- %command%` in Steam drops Steam's wrapper exe!) */
    wchar_t cmdline[32768];
    cmdline[0] = L'\0';
    for (int i = target_idx; i < argc; i++) {
        if (i > target_idx && wcscmp(argv[i], L"--") == 0) break;
        if (i > target_idx) wcscat(cmdline, L" ");
        quote_arg(cmdline, 32768, argv[i]);
    }

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    si.cb = sizeof(si);
    memset(&pi, 0, sizeof(pi));

    const wchar_t *exe_to_run = (target_full[0] && GetFileAttributesW(target_full) != INVALID_FILE_ATTRIBUTES)
                                ? target_full : target;

    if (!CreateProcessW(exe_to_run, cmdline, NULL, NULL, TRUE, CREATE_SUSPENDED, NULL, launch_cwd, &si, &pi)) {
        fwprintf(stderr, L"Failed to launch %ls (error %lu)\n", target, GetLastError());
        return 1;
    }

    size_t path_bytes = (wcslen(dll_path) + 1) * sizeof(wchar_t);
    void *remote_buf = VirtualAllocEx(pi.hProcess, NULL, path_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!remote_buf) {
        fprintf(stderr, "VirtualAllocEx failed (%lu)\n", GetLastError());
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return 1;
    }

    if (!WriteProcessMemory(pi.hProcess, remote_buf, dll_path, path_bytes, NULL)) {
        fprintf(stderr, "WriteProcessMemory failed (%lu)\n", GetLastError());
        VirtualFreeEx(pi.hProcess, remote_buf, 0, MEM_RELEASE);
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return 1;
    }

    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    LPTHREAD_START_ROUTINE load_lib = (LPTHREAD_START_ROUTINE)GetProcAddress(k32, "LoadLibraryW");
    HANDLE ht = CreateRemoteThread(pi.hProcess, NULL, 0, load_lib, remote_buf, 0, NULL);
    if (!ht) {
        fprintf(stderr, "CreateRemoteThread failed (%lu)\n", GetLastError());
        VirtualFreeEx(pi.hProcess, remote_buf, 0, MEM_RELEASE);
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return 1;
    }

    WaitForSingleObject(ht, INFINITE);
    DWORD remote_mod_lo32 = 0;
    GetExitCodeThread(ht, &remote_mod_lo32);
    CloseHandle(ht);
    VirtualFreeEx(pi.hProcess, remote_buf, 0, MEM_RELEASE);

    if (remote_mod_lo32 == 0 && !remote_has_module(pi.dwProcessId, dll_path)) {
        fprintf(stderr, "Remote LoadLibraryW(avx2emu.dll) failed!\n");
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return 1;
    }

    if (!opt_quiet) {
        wprintf(L"[avx2run] Injected avx2emu.dll into %ls (PID %lu)\n", target, pi.dwProcessId);
    }

    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);

    DWORD exit_code = 0;
    if (opt_wait) {
        WaitForSingleObject(pi.hProcess, INFINITE);
        GetExitCodeProcess(pi.hProcess, &exit_code);
    }
    CloseHandle(pi.hProcess);
    return (int)exit_code;
}
