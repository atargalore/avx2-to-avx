#include "jit_patch.h"
#include "cpuid_patch.h"
#include "log.h"
#include <limits.h>
#include <string.h>

jit_stats_t g_jit_stats = {0};

static int g_no_jit = 0;
static SRWLOCK g_jit_lock = SRWLOCK_INIT;

/* Near-module executable JIT arenas (each 8 MB, allocated within +-1.625 GB of target module) */
#define MAX_JIT_ARENAS 16
#define JIT_ARENA_SIZE (8u * 1024u * 1024u)

typedef struct jit_arena {
    uintptr_t mod_base;
    uint8_t  *buf;
    size_t    used;
    size_t    cap;
} jit_arena_t;

static jit_arena_t g_arenas[MAX_JIT_ARENAS];
static size_t g_arena_count = 0;

/* Permanent hash set of all JIT-patched RIPs (protected by g_jit_lock) so concurrent threads
 * whose #UD was raised just before another thread patched `rip` cleanly retry in hardware! */
static uintptr_t *g_patched_rips = NULL;
static size_t     g_patched_cap  = 0;
static size_t     g_patched_cnt  = 0;

/* Hit counter table (protected under g_jit_lock or atomic) */
#define JIT_HIT_SLOTS 16384
typedef struct jit_hit_entry {
    uintptr_t rip;
    uint32_t  hits;
    uint8_t   done;
} jit_hit_entry_t;

static jit_hit_entry_t *g_hits = NULL;
static volatile uintptr_t g_patching_rip = 0;

static inline size_t hash_rip(uintptr_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return (size_t)k;
}

static void patched_grow_locked(void) {
    size_t new_cap = g_patched_cap ? g_patched_cap * 2 : 4096;
    uintptr_t *nt = (uintptr_t *)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, new_cap * sizeof(uintptr_t));
    if (!nt) return;
    if (g_patched_rips) {
        for (size_t i = 0; i < g_patched_cap; i++) {
            if (g_patched_rips[i]) {
                size_t idx = hash_rip(g_patched_rips[i]) & (new_cap - 1);
                while (nt[idx]) idx = (idx + 1) & (new_cap - 1);
                nt[idx] = g_patched_rips[i];
            }
        }
        HeapFree(GetProcessHeap(), 0, g_patched_rips);
    }
    g_patched_rips = nt;
    g_patched_cap = new_cap;
}

static void patched_insert_locked(uintptr_t rip) {
    if (!rip) return;
    if (!g_patched_rips || g_patched_cnt * 2 >= g_patched_cap) patched_grow_locked();
    if (g_patched_rips) {
        size_t idx = hash_rip(rip) & (g_patched_cap - 1);
        while (g_patched_rips[idx] && g_patched_rips[idx] != rip)
            idx = (idx + 1) & (g_patched_cap - 1);
        if (!g_patched_rips[idx]) {
            g_patched_rips[idx] = rip;
            g_patched_cnt++;
        }
    }
}

static int patched_contains(uintptr_t rip) {
    int found = 0;
    AcquireSRWLockShared(&g_jit_lock);
    if (g_patched_rips && g_patched_cap > 0) {
        size_t idx = hash_rip(rip) & (g_patched_cap - 1);
        while (g_patched_rips[idx]) {
            if (g_patched_rips[idx] == rip) { found = 1; break; }
            idx = (idx + 1) & (g_patched_cap - 1);
        }
    }
    ReleaseSRWLockShared(&g_jit_lock);
    return found;
}

void jit_patch_init(void) {
    wchar_t env[16];
    if (GetEnvironmentVariableW(L"AVX2EMU_NO_JIT", env, 16) > 0 && env[0] == L'1') {
        g_no_jit = 1;
        avx2_log_write("[jit] AVX2EMU_NO_JIT=1: live JIT hot-patching disabled");
        return;
    }
    g_hits = (jit_hit_entry_t *)VirtualAlloc(NULL, JIT_HIT_SLOTS * sizeof(jit_hit_entry_t),
                                             MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
}

void jit_patch_shutdown(void) {
    AcquireSRWLockExclusive(&g_jit_lock);
    for (size_t i = 0; i < g_arena_count; i++) {
        if (g_arenas[i].buf) VirtualFree(g_arenas[i].buf, 0, MEM_RELEASE);
    }
    g_arena_count = 0;
    if (g_hits) {
        VirtualFree(g_hits, 0, MEM_RELEASE);
        g_hits = NULL;
    }
    if (g_patched_rips) {
        HeapFree(GetProcessHeap(), 0, g_patched_rips);
        g_patched_rips = NULL;
        g_patched_cap = 0;
        g_patched_cnt = 0;
    }
    ReleaseSRWLockExclusive(&g_jit_lock);
}

int jit_check_already_patched(uintptr_t rip) {
    if (g_no_jit) return 0;
    /* Wait out active 0xCC atomic patch fence if another core is writing rip right now */
    if (g_patching_rip == rip) {
        while (g_patching_rip == rip || *(const volatile uint8_t *)rip == 0xCC) {
            YieldProcessor();
        }
        InterlockedIncrement64(&g_jit_stats.race_retries);
        return 1;
    }
    if (patched_contains(rip)) {
        while (*(const volatile uint8_t *)rip == 0xCC) {
            YieldProcessor();
        }
        InterlockedIncrement64(&g_jit_stats.race_retries);
        return 1;
    }
    return 0;
}

static uint8_t *alloc_near_arena(uintptr_t anchor) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    uintptr_t gran = si.dwAllocationGranularity ? si.dwAllocationGranularity : 0x10000;
    const uintptr_t max_dist = 0x68000000ULL;

    uintptr_t lo = (anchor > max_dist) ? (anchor - max_dist) : gran;
    if (lo < (uintptr_t)si.lpMinimumApplicationAddress)
        lo = (uintptr_t)si.lpMinimumApplicationAddress;
    lo = (lo + gran - 1) & ~(gran - 1);

    uintptr_t hi = anchor + max_dist;
    if (hi > (uintptr_t)si.lpMaximumApplicationAddress)
        hi = (uintptr_t)si.lpMaximumApplicationAddress;

    uintptr_t cur = (anchor & ~(gran - 1));
    while (cur >= lo + JIT_ARENA_SIZE) {
        cur -= gran;
        MEMORY_BASIC_INFORMATION mbi;
        if (VirtualQuery((LPCVOID)cur, &mbi, sizeof(mbi)) == sizeof(mbi)) {
            if (mbi.State == MEM_FREE && mbi.RegionSize >= JIT_ARENA_SIZE) {
                uintptr_t cand = ((uintptr_t)mbi.BaseAddress + mbi.RegionSize - JIT_ARENA_SIZE) & ~(gran - 1);
                if (cand >= lo) {
                    uint8_t *p = (uint8_t *)VirtualAlloc((LPVOID)cand, JIT_ARENA_SIZE,
                                                         MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
                    if (p) return p;
                }
            }
            if ((uintptr_t)mbi.BaseAddress <= lo) break;
            cur = (uintptr_t)mbi.BaseAddress;
        } else break;
    }

    cur = (anchor + gran - 1) & ~(gran - 1);
    while (cur + JIT_ARENA_SIZE <= hi) {
        MEMORY_BASIC_INFORMATION mbi;
        if (VirtualQuery((LPCVOID)cur, &mbi, sizeof(mbi)) != sizeof(mbi)) break;
        if (mbi.State == MEM_FREE && mbi.RegionSize >= JIT_ARENA_SIZE) {
            uintptr_t cand = ((uintptr_t)mbi.BaseAddress + gran - 1) & ~(gran - 1);
            if (cand + JIT_ARENA_SIZE <= (uintptr_t)mbi.BaseAddress + mbi.RegionSize &&
                cand + JIT_ARENA_SIZE <= hi) {
                uint8_t *p = (uint8_t *)VirtualAlloc((LPVOID)cand, JIT_ARENA_SIZE,
                                                     MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
                if (p) return p;
            }
        }
        uintptr_t next = (uintptr_t)mbi.BaseAddress + mbi.RegionSize;
        if (next <= cur) break;
        cur = (next + gran - 1) & ~(gran - 1);
    }
    return NULL;
}

static uint8_t *jit_reserve_locked(uintptr_t rip, size_t max_bytes) {
    for (size_t i = 0; i < g_arena_count; i++) {
        uint8_t *cand = g_arenas[i].buf + g_arenas[i].used;
        int64_t d1 = (int64_t)(uintptr_t)cand - (int64_t)(rip + 5);
        int64_t d2 = (int64_t)(rip + 16) - (int64_t)((uintptr_t)cand + max_bytes);
        if (g_arenas[i].used + max_bytes <= g_arenas[i].cap &&
            d1 >= INT32_MIN && d1 <= INT32_MAX &&
            d2 >= INT32_MIN && d2 <= INT32_MAX) {
            return cand;
        }
    }
    if (g_arena_count >= MAX_JIT_ARENAS) return NULL;
    uint8_t *buf = alloc_near_arena(rip);
    if (!buf) return NULL;
    g_arenas[g_arena_count].mod_base = rip;
    g_arenas[g_arena_count].buf = buf;
    g_arenas[g_arena_count].used = 0;
    g_arenas[g_arena_count].cap = JIT_ARENA_SIZE;
    avx2_log_write("[jit] Allocated 8 MB executable JIT arena at %p near 0x%llX",
                   buf, (unsigned long long)rip);
    return g_arenas[g_arena_count++].buf;
}

static void jit_commit_locked(uint8_t *ptr, size_t actual_bytes) {
    for (size_t i = 0; i < g_arena_count; i++) {
        if (ptr == g_arenas[i].buf + g_arenas[i].used) {
            g_arenas[i].used += (actual_bytes + 15u) & ~15u;
            return;
        }
    }
}

/* ==================== Atomic Code Patching Helpers (called under g_jit_lock) ==================== */
static int patch_single_byte_locked(uintptr_t rip, uint8_t *target, uint8_t expected, uint8_t replacement) {
    if (*target != expected) return 0;
    DWORD old_prot = 0;
    if (!VirtualProtect(target, 1, PAGE_EXECUTE_READWRITE, &old_prot)) return 0;
    patched_insert_locked(rip);
    MemoryBarrier();
    *(volatile uint8_t *)target = replacement;
    FlushInstructionCache(GetCurrentProcess(), target, 1);
    DWORD dummy = 0;
    VirtualProtect(target, 1, old_prot, &dummy);
    return 1;
}

static int patch_multi_bytes_locked(uint8_t *rip, size_t orig_len, const uint8_t *new_bytes, size_t new_len) {
    if (orig_len < new_len || new_len < 2) return 0;
    DWORD old_prot = 0;
    if (!VirtualProtect(rip, orig_len, PAGE_EXECUTE_READWRITE, &old_prot)) return 0;

    g_patching_rip = (uintptr_t)rip;
    patched_insert_locked((uintptr_t)rip);
    MemoryBarrier();

    /* Step 1: 1-byte INT3 fence at rip[0] */
    *(volatile uint8_t *)&rip[0] = 0xCC;
    MemoryBarrier();

    /* Step 2: write payload bytes 1..orig_len-1 (padded with NOPs) */
    for (size_t i = 1; i < new_len; i++) rip[i] = new_bytes[i];
    for (size_t i = new_len; i < orig_len; i++) rip[i] = 0x90;
    MemoryBarrier();

    /* Step 3: atomically publish new first byte */
    *(volatile uint8_t *)&rip[0] = new_bytes[0];
    MemoryBarrier();
    g_patching_rip = 0;

    FlushInstructionCache(GetCurrentProcess(), rip, orig_len);
    DWORD dummy = 0;
    VirtualProtect(rip, orig_len, old_prot, &dummy);
    return 1;
}

/* ==================== Tier A: In-Place Native AVX1 Rewrite ==================== */
static int try_tier_a_inplace(uintptr_t rip, const x86_insn_t *i) {
    uint8_t *p = (uint8_t *)rip;
    if (!i->is_vex) return 0;

    /* Quick pre-check before acquiring exclusive lock */
    int eligible = 0;
    if (i->vex_map == 3 && i->vex_pp == 1 && i->vex_l == 1 && i->vex_w == 0 &&
        (i->opcode == 0x39 || i->opcode == 0x38 || i->opcode == 0x46)) {
        eligible = 1;
    } else if (i->vex_map == 2 && i->vex_pp == 1 && i->vex_w == 0) {
        if (i->mod != 3 && (i->opcode == 0x58 || (i->opcode == 0x5A && i->vex_l == 1) || (i->opcode == 0x59 && i->vex_l == 1)))
            eligible = 1;
        else if (i->opcode == 0x18 && i->vex_l == 0 && i->mod == 3 && i->len == 5 && x86_rm_ext(i) < 8)
            eligible = 1;
    }
    if (!eligible) return 0;

    AcquireSRWLockExclusive(&g_jit_lock);
    int ok = 0;
    if (p[0] == 0xC4) {
        if (i->vex_map == 3) {
            uint8_t avx1_op = (i->opcode == 0x39) ? 0x19 : (i->opcode == 0x38) ? 0x18 : 0x06;
            ok = patch_single_byte_locked(rip, p + 3, i->opcode, avx1_op);
        } else if (i->mod != 3) {
            uint8_t avx1_op = (i->opcode == 0x5A) ? 0x1A : (i->opcode == 0x58) ? 0x18 : 0x19;
            ok = patch_single_byte_locked(rip, p + 3, i->opcode, avx1_op);
        } else {
            int dst = x86_reg_ext(i);
            uint8_t vpshufd[5] = { 0xC5, (uint8_t)((dst >= 8) ? 0x79 : 0xF9), 0x70, p[4], 0x00 };
            ok = patch_multi_bytes_locked(p, 5, vpshufd, 5);
        }
    }
    ReleaseSRWLockExclusive(&g_jit_lock);

    if (ok) {
        InterlockedIncrement64(&g_jit_stats.inplace_patched);
        return 1;
    }
    return 0;
}

/* ==================== Tier B: Ivy Bridge x64 Machine-Code Emitter ==================== */
typedef struct emit_buf {
    uint8_t *base;
    size_t   len;
    size_t   cap;
    int      err;
} emit_buf_t;

static inline void em_u8(emit_buf_t *e, uint8_t v) {
    if (e->len < e->cap) e->base[e->len++] = v;
    else e->err = 1;
}
static inline void em_u32(emit_buf_t *e, uint32_t v) {
    if (e->len + 4 <= e->cap) { memcpy(e->base + e->len, &v, 4); e->len += 4; }
    else e->err = 1;
}
static inline void em_bytes(emit_buf_t *e, const void *p, size_t n) {
    if (e->len + n <= e->cap) { memcpy(e->base + e->len, p, n); e->len += n; }
    else e->err = 1;
}

static int pick_scratch_vec(int a, int b, int c, int d) {
    for (int r = 0; r < 8; r++) {
        if (r != a && r != b && r != c && r != d) return r;
    }
    return 0;
}

static void em_vex_rr(emit_buf_t *e, uint8_t map, uint8_t pp, uint8_t W, uint8_t L,
                      uint8_t op, int dst, int vvvv, int rm) {
    uint8_t R = (~(dst >> 3)) & 1;
    uint8_t X = 1;
    uint8_t B = (~(rm >> 3)) & 1;
    if (map == 1 && W == 0 && B == 1) {
        em_u8(e, 0xC5);
        em_u8(e, (uint8_t)((R << 7) | ((~vvvv & 15) << 3) | (L << 2) | (pp & 3)));
    } else {
        em_u8(e, 0xC4);
        em_u8(e, (uint8_t)((R << 7) | (X << 6) | (B << 5) | (map & 0x1F)));
        em_u8(e, (uint8_t)((W << 7) | ((~vvvv & 15) << 3) | (L << 2) | (pp & 3)));
    }
    em_u8(e, op);
    em_u8(e, (uint8_t)(0xC0 | ((dst & 7) << 3) | (rm & 7)));
}

static void em_vex_rr_imm(emit_buf_t *e, uint8_t map, uint8_t pp, uint8_t W, uint8_t L,
                          uint8_t op, int dst, int vvvv, int rm, uint8_t imm) {
    em_vex_rr(e, map, pp, W, L, op, dst, vvvv, rm);
    em_u8(e, imm);
}

static void em_save_ymm_rsp(emit_buf_t *e, int reg, int8_t disp8) {
    uint8_t R = (~(reg >> 3)) & 1;
    em_u8(e, 0xC5);
    em_u8(e, (uint8_t)((R << 7) | (0x0F << 3) | (1 << 2) | 2));
    em_u8(e, 0x7F);
    if (disp8 == 0) {
        em_u8(e, (uint8_t)(0x04 | ((reg & 7) << 3)));
        em_u8(e, 0x24);
    } else {
        em_u8(e, (uint8_t)(0x44 | ((reg & 7) << 3)));
        em_u8(e, 0x24);
        em_u8(e, (uint8_t)disp8);
    }
}

static void em_load_ymm_rsp(emit_buf_t *e, int reg, int8_t disp8) {
    uint8_t R = (~(reg >> 3)) & 1;
    em_u8(e, 0xC5);
    em_u8(e, (uint8_t)((R << 7) | (0x0F << 3) | (1 << 2) | 2));
    em_u8(e, 0x6F);
    if (disp8 == 0) {
        em_u8(e, (uint8_t)(0x04 | ((reg & 7) << 3)));
        em_u8(e, 0x24);
    } else {
        em_u8(e, (uint8_t)(0x44 | ((reg & 7) << 3)));
        em_u8(e, 0x24);
        em_u8(e, (uint8_t)disp8);
    }
}

static void em_lea_rsp(emit_buf_t *e, int8_t disp8) {
    const uint8_t seq[5] = { 0x48, 0x8D, 0x64, 0x24, (uint8_t)disp8 };
    em_bytes(e, seq, 5);
}

static int insn_uses_rsp_base(const x86_insn_t *i) {
    if (i->mod == 3 || (i->mod == 0 && i->rm == 5)) return 0;
    if (i->has_sib) {
        if (i->mod == 0 && i->sib_base == 5) return 0;
        return x86_base_ext(i) == 4;
    }
    return x86_rm_ext(i) == 4;
}

static int em_relocated_mem_tail(emit_buf_t *e, uintptr_t orig_rip, const x86_insn_t *i,
                                 int reg_low3, int32_t stack_adj) {
    if (i->has_67 || i->seg_prefix != 0) return 0;
    if (i->mod == 0 && i->rm == 5) {
        uint64_t target = orig_rip + i->len + (uint64_t)i->disp;
        uintptr_t next_jit = (uintptr_t)(e->base + e->len + 5);
        int64_t rel = (int64_t)target - (int64_t)next_jit;
        if (rel < INT32_MIN || rel > INT32_MAX) return 0;
        em_u8(e, (uint8_t)(0x05 | ((reg_low3 & 7) << 3)));
        em_u32(e, (uint32_t)(int32_t)rel);
        return 1;
    }
    if (insn_uses_rsp_base(i)) {
        int64_t new_disp = i->disp + stack_adj;
        if (new_disp < INT32_MIN || new_disp > INT32_MAX) return 0;
        em_u8(e, (uint8_t)(0x84 | ((reg_low3 & 7) << 3)));
        em_u8(e, i->has_sib ? i->sib : 0x24);
        em_u32(e, (uint32_t)(int32_t)new_disp);
        return 1;
    }

    em_u8(e, (uint8_t)((i->modrm & 0xC7) | ((reg_low3 & 7) << 3)));
    if (i->has_sib) em_u8(e, i->sib);
    if (i->disp_size == 1) em_u8(e, (uint8_t)i->disp);
    else if (i->disp_size == 4) em_u32(e, (uint32_t)(int32_t)i->disp);
    else if (i->disp_size != 0) return 0;
    return 1;
}

static int em_vex_load_mem(emit_buf_t *e, uintptr_t orig_rip, const x86_insn_t *i,
                           uint8_t pp, uint8_t L, uint8_t op, int dst_vec, int32_t stack_adj) {
    uint8_t R = (~(dst_vec >> 3)) & 1;
    uint8_t X = (~(i->is_vex ? i->vex_x : i->rex_x)) & 1;
    uint8_t B = (~(i->is_vex ? i->vex_b : i->rex_b)) & 1;
    em_u8(e, 0xC4);
    em_u8(e, (uint8_t)((R << 7) | (X << 6) | (B << 5) | 1));
    em_u8(e, (uint8_t)((0 << 7) | (0x0F << 3) | (L << 2) | (pp & 3)));
    em_u8(e, op);
    return em_relocated_mem_tail(e, orig_rip, i, dst_vec & 7, stack_adj);
}

static int em_load_rax_mem(emit_buf_t *e, uintptr_t orig_rip, const x86_insn_t *i, int is64, int32_t stack_adj) {
    uint8_t x = i->is_vex ? i->vex_x : i->rex_x;
    uint8_t b = i->is_vex ? i->vex_b : i->rex_b;
    uint8_t rex = (uint8_t)(0x40 | (is64 ? 8 : 0) | (x << 1) | b);
    if (rex != 0x40) em_u8(e, rex);
    em_u8(e, 0x8B);
    return em_relocated_mem_tail(e, orig_rip, i, 0, stack_adj);
}

static void em_mov_gpr(emit_buf_t *e, int dst, int src, int is64) {
    uint8_t r = (src >> 3) & 1;
    uint8_t b = (dst >> 3) & 1;
    uint8_t rex = (uint8_t)(0x40 | (is64 ? 8 : 0) | (r << 2) | b);
    if (rex != 0x40) em_u8(e, rex);
    em_u8(e, 0x89);
    em_u8(e, (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7)));
}

static int gen_fma3(emit_buf_t *e, uintptr_t orig_rip, const x86_insn_t *i) {
    uint8_t op = i->opcode;
    uint8_t hi = op & 0xF0;
    uint8_t lo = op & 0x0F;
    if (lo == 0x07) return 0;

    int is_scalar = (lo == 0x09 || lo == 0x0B || lo == 0x0D || lo == 0x0F);
    uint8_t L = is_scalar ? 0 : i->vex_l;
    uint8_t is_dbl = i->vex_w;
    int dst = x86_reg_ext(i);
    int v   = i->vex_vvvv;
    int rm  = (i->mod == 3) ? x86_rm_ext(i) : -1;

    int t1 = pick_scratch_vec(dst, v, rm, -1);
    int t2 = pick_scratch_vec(dst, v, rm, t1);

    em_lea_rsp(e, -64);
    em_save_ymm_rsp(e, t1, 0);
    em_save_ymm_rsp(e, t2, 32);

    int reg_c = rm;
    if (i->mod != 3) {
        uint8_t lpp = is_scalar ? (is_dbl ? 3 : 2) : (is_dbl ? 1 : 0);
        if (!em_vex_load_mem(e, orig_rip, i, lpp, L, 0x10, t1, 64)) return 0;
        reg_c = t1;
    }

    int m1, m2, add;
    if (hi == 0x90)      { m1 = dst; m2 = reg_c; add = v; }
    else if (hi == 0xA0) { m1 = v;   m2 = dst;   add = reg_c; }
    else                 { m1 = v;   m2 = reg_c; add = dst; }

    uint8_t pp = is_scalar ? (is_dbl ? 3 : 2) : (is_dbl ? 1 : 0);
    em_vex_rr(e, 1, pp, 0, L, 0x59, t2, m1, m2);

    if (!is_scalar) {
        if (lo == 0x06) {
            em_vex_rr(e, 1, is_dbl ? 1 : 3, 0, L, 0xD0, dst, t2, add);
        } else if (lo == 0x08) {
            em_vex_rr(e, 1, pp, 0, L, 0x58, dst, t2, add);
        } else if (lo == 0x0A) {
            em_vex_rr(e, 1, pp, 0, L, 0x5C, dst, t2, add);
        } else if (lo == 0x0C) {
            em_vex_rr(e, 1, pp, 0, L, 0x5C, dst, add, t2);
        } else {
            if (add == t1) return 0;
            em_vex_rr(e, 1, pp, 0, L, 0x57, t1, t1, t1);
            em_vex_rr(e, 1, pp, 0, L, 0x5C, t2, t1, t2);
            em_vex_rr(e, 1, pp, 0, L, 0x5C, dst, t2, add);
        }
    } else {
        if (lo == 0x09) {
            em_vex_rr(e, 1, pp, 0, 0, 0x58, t2, t2, add);
        } else if (lo == 0x0B) {
            em_vex_rr(e, 1, pp, 0, 0, 0x5C, t2, t2, add);
        } else if (lo == 0x0D) {
            em_vex_rr(e, 1, pp, 0, 0, 0x5C, t2, add, t2);
        } else {
            if (add == t1) return 0;
            em_vex_rr(e, 1, is_dbl ? 1 : 0, 0, 0, 0x57, t1, t1, t1);
            em_vex_rr(e, 1, pp, 0, 0, 0x5C, t2, t1, t2);
            em_vex_rr(e, 1, pp, 0, 0, 0x5C, t2, t2, add);
        }
        em_vex_rr(e, 1, pp, 0, 0, 0x10, dst, dst, t2);
    }

    em_load_ymm_rsp(e, t1, 0);
    em_load_ymm_rsp(e, t2, 32);
    em_lea_rsp(e, 64);
    return 1;
}

static int gen_vpermpd(emit_buf_t *e, uintptr_t orig_rip, const x86_insn_t *i) {
    int dst = x86_reg_ext(i);
    int rm  = (i->mod == 3) ? x86_rm_ext(i) : -1;
    uint8_t imm = (uint8_t)i->imm;

    int t1 = pick_scratch_vec(dst, rm, -1, -1);
    int t2 = pick_scratch_vec(dst, rm, t1, -1);

    em_lea_rsp(e, -64);
    em_save_ymm_rsp(e, t1, 0);
    em_save_ymm_rsp(e, t2, 32);

    int src_y = rm;
    if (i->mod != 3) {
        if (!em_vex_load_mem(e, orig_rip, i, 1, 1, 0x10, t1, 64)) return 0;
        src_y = t1;
    } else if (src_y == dst) {
        em_vex_rr(e, 1, 1, 0, 1, 0x28, t1, 0, dst);
        src_y = t1;
    }

    em_vex_rr_imm(e, 3, 1, 0, 1, 0x19, src_y, 0, t2, 1);

    int s0 = imm & 3, s1 = (imm >> 2) & 3, s2 = (imm >> 4) & 3, s3 = (imm >> 6) & 3;
    em_vex_rr_imm(e, 1, 1, 0, 0, 0xC6, dst, (s0 < 2 ? src_y : t2), (s1 < 2 ? src_y : t2),
                  (uint8_t)((s0 & 1) | ((s1 & 1) << 1)));
    em_vex_rr_imm(e, 1, 1, 0, 0, 0xC6, t1, (s2 < 2 ? src_y : t2), (s3 < 2 ? src_y : t2),
                  (uint8_t)((s2 & 1) | ((s3 & 1) << 1)));
    em_vex_rr_imm(e, 3, 1, 0, 1, 0x18, dst, dst, t1, 1);

    em_load_ymm_rsp(e, t1, 0);
    em_load_ymm_rsp(e, t2, 32);
    em_lea_rsp(e, 64);
    return 1;
}

static int gen_avx2_map1_bin(emit_buf_t *e, uintptr_t orig_rip, const x86_insn_t *i) {
    uint8_t op = i->opcode;
    if (i->vex_pp != 1 || i->vex_l != 1) return 0;
    if (op == 0x70 || op == 0x71 || op == 0x72 || op == 0x73 || op == 0xD7 ||
        op == 0xD1 || op == 0xD2 || op == 0xD3 || op == 0xE1 || op == 0xE2 ||
        op == 0xF1 || op == 0xF2 || op == 0xF3)
        return 0;

    int dst = x86_reg_ext(i);
    int v   = i->vex_vvvv;
    int rm  = (i->mod == 3) ? x86_rm_ext(i) : -1;

    int t1 = pick_scratch_vec(dst, v, rm, -1);
    int t2 = pick_scratch_vec(dst, v, rm, t1);

    em_lea_rsp(e, -64);
    em_save_ymm_rsp(e, t1, 0);
    em_save_ymm_rsp(e, t2, 32);

    int src2 = rm;
    if (i->mod != 3) {
        if (!em_vex_load_mem(e, orig_rip, i, 2, 1, 0x6F, t1, 64)) return 0;
        src2 = t1;
    }

    em_vex_rr(e, 1, 1, 0, 0, op, t2, v, src2);
    em_vex_rr_imm(e, 3, 1, 0, 1, 0x19, src2, 0, t1, 1);
    em_vex_rr_imm(e, 3, 1, 0, 1, 0x19, v,    0, dst, 1);
    em_vex_rr(e, 1, 1, 0, 0, op, t1, dst, t1);
    em_vex_rr_imm(e, 3, 1, 0, 1, 0x18, dst, t2, t1, 1);

    em_load_ymm_rsp(e, t1, 0);
    em_load_ymm_rsp(e, t2, 32);
    em_lea_rsp(e, 64);
    return 1;
}

static int gen_bmi2_shift_ror(emit_buf_t *e, uintptr_t orig_rip, const x86_insn_t *i) {
    int is_rorx = (i->vex_map == 3 && i->opcode == 0xF0);
    int is_shx  = (i->vex_map == 2 && i->opcode == 0xF7 && i->vex_pp >= 1 && i->vex_pp <= 3);
    if (!is_rorx && !is_shx) return 0;

    int is64 = i->vex_w;
    int dst  = x86_reg_ext(i);
    int v    = i->vex_vvvv;

    em_lea_rsp(e, -24);
    const uint8_t save_ac_fq[] = {
        0x48, 0x89, 0x04, 0x24,
        0x48, 0x89, 0x4C, 0x24, 0x08,
        0x9C
    };
    em_bytes(e, save_ac_fq, sizeof(save_ac_fq));

    if (i->mod == 3) {
        em_mov_gpr(e, 0, x86_rm_ext(i), is64);
    } else {
        if (!em_load_rax_mem(e, orig_rip, i, is64, 32)) return 0;
    }

    if (is_shx) {
        if (v == 0) {
            const uint8_t ld_rcx_from_saved_rax[] = { 0x48, 0x8B, 0x4C, 0x24, 0x08 };
            em_bytes(e, ld_rcx_from_saved_rax, 5);
        } else if (v != 1) {
            em_mov_gpr(e, 1, v, 1);
        }
        if (is64) em_u8(e, 0x48);
        em_u8(e, 0xD3);
        em_u8(e, (i->vex_pp == 1) ? 0xE0 : (i->vex_pp == 3) ? 0xE8 : 0xF8);
    } else {
        uint8_t cnt = (uint8_t)(i->imm & (is64 ? 63 : 31));
        if (is64) em_u8(e, 0x48);
        em_u8(e, 0xC1);
        em_u8(e, 0xC8);
        em_u8(e, cnt);
    }

    em_u8(e, 0x9D);

    if (dst == 0) {
        const uint8_t st_rax[] = { 0x48, 0x89, 0x04, 0x24 };
        em_bytes(e, st_rax, 4);
    } else if (dst == 1) {
        const uint8_t st_rcx[] = { 0x48, 0x89, 0x44, 0x24, 0x08 };
        em_bytes(e, st_rcx, 5);
    } else {
        em_mov_gpr(e, dst, 0, is64);
    }

    const uint8_t rest_ac[] = {
        0x48, 0x8B, 0x04, 0x24,
        0x48, 0x8B, 0x4C, 0x24, 0x08
    };
    em_bytes(e, rest_ac, sizeof(rest_ac));
    em_lea_rsp(e, 24);
    return 1;
}

static int gen_bmi1_ops(emit_buf_t *e, uintptr_t orig_rip, const x86_insn_t *i) {
    if (i->vex_map != 2 || i->vex_pp != 0) return 0;
    int is64 = i->vex_w;

    if (i->opcode == 0xF2) { /* ANDN dst, vvvv, src */
        int dst = x86_reg_ext(i);
        int v   = i->vex_vvvv;

        em_lea_rsp(e, -16);
        const uint8_t save_ac[] = {
            0x48, 0x89, 0x04, 0x24,
            0x48, 0x89, 0x4C, 0x24, 0x08
        };
        em_bytes(e, save_ac, sizeof(save_ac));

        if (i->mod == 3) em_mov_gpr(e, 0, x86_rm_ext(i), is64);
        else if (!em_load_rax_mem(e, orig_rip, i, is64, 16)) return 0;

        if (v == 0) {
            const uint8_t ld[] = { 0x48, 0x8B, 0x0C, 0x24 };
            em_bytes(e, ld, 4);
        } else if (v != 1) {
            em_mov_gpr(e, 1, v, is64);
        }

        if (is64) em_u8(e, 0x48);
        em_u8(e, 0xF7); em_u8(e, 0xD1); /* not ecx/rcx */
        if (is64) em_u8(e, 0x48);
        em_u8(e, 0x21); em_u8(e, 0xC8); /* and eax/rax, ecx/rcx */

        if (dst == 0) {
            const uint8_t st[] = { 0x48, 0x89, 0x04, 0x24 };
            em_bytes(e, st, 4);
        } else if (dst == 1) {
            const uint8_t st[] = { 0x48, 0x89, 0x44, 0x24, 0x08 };
            em_bytes(e, st, 5);
        } else {
            em_mov_gpr(e, dst, 0, is64);
        }

        const uint8_t rest_ac[] = {
            0x48, 0x8B, 0x04, 0x24,
            0x48, 0x8B, 0x4C, 0x24, 0x08
        };
        em_bytes(e, rest_ac, sizeof(rest_ac));
        em_lea_rsp(e, 16);
        return 1;
    }

    if (i->opcode == 0xF3 && i->reg >= 1 && i->reg <= 3) {
        /* BLSR (/1: (src-1)&src, CF=(src==0)), BLSMSK (/2: (src-1)^src, CF=(src==0), ZF=0),
         * BLSI (/3: (-src)&src, CF=(src!=0)). Destination is vvvv!
         * Eliminates 1B+ BMI1 traps in UE5 bitset/allocator loops! */
        int dst = i->vex_vvvv;
        em_lea_rsp(e, -24);
        const uint8_t save_acd[] = {
            0x48, 0x89, 0x04, 0x24,             /* mov [rsp], rax */
            0x48, 0x89, 0x4C, 0x24, 0x08,       /* mov [rsp+8], rcx */
            0x48, 0x89, 0x54, 0x24, 0x10        /* mov [rsp+16], rdx */
        };
        em_bytes(e, save_acd, sizeof(save_acd));

        if (i->mod == 3) em_mov_gpr(e, 0, x86_rm_ext(i), is64);
        else if (!em_load_rax_mem(e, orig_rip, i, is64, 24)) return 0;

        /* Compute desired CF into dl: test eax/rax, eax/rax; sete dl (BLSR/BLSMSK) or setne dl (BLSI) */
        if (is64) em_u8(e, 0x48);
        em_u8(e, 0x85); em_u8(e, 0xC0);
        em_u8(e, 0x0F); em_u8(e, (i->reg == 3) ? 0x95 : 0x94); em_u8(e, 0xC2);

        /* rcx = rax */
        em_mov_gpr(e, 1, 0, is64);
        if (i->reg == 3) {
            /* neg ecx/rcx; and eax/rax, ecx/rcx */
            if (is64) em_u8(e, 0x48);
            em_u8(e, 0xF7); em_u8(e, 0xD9);
            if (is64) em_u8(e, 0x48);
            em_u8(e, 0x21); em_u8(e, 0xC8);
        } else if (i->reg == 1) {
            /* dec ecx/rcx; and eax/rax, ecx/rcx */
            if (is64) em_u8(e, 0x48);
            em_u8(e, 0xFF); em_u8(e, 0xC9);
            if (is64) em_u8(e, 0x48);
            em_u8(e, 0x21); em_u8(e, 0xC8);
        } else {
            /* dec ecx/rcx; xor eax/rax, ecx/rcx */
            if (is64) em_u8(e, 0x48);
            em_u8(e, 0xFF); em_u8(e, 0xC9);
            if (is64) em_u8(e, 0x48);
            em_u8(e, 0x31); em_u8(e, 0xC8);
        }

        /* Patch exact CF (and clear ZF=0 for BLSMSK) in RFLAGS via pushfq/popfq */
        em_u8(e, 0x9C); /* pushfq */
        if (i->reg == 2) {
            const uint8_t clr_zf[] = { 0x80, 0x24, 0x24, 0xBF }; /* and byte ptr [rsp], ~0x40 */
            em_bytes(e, clr_zf, 4);
        }
        const uint8_t set_cf[] = { 0x08, 0x14, 0x24 }; /* or byte ptr [rsp], dl */
        em_bytes(e, set_cf, 3);
        em_u8(e, 0x9D); /* popfq */

        if (dst == 0) {
            const uint8_t st[] = { 0x48, 0x89, 0x04, 0x24 };
            em_bytes(e, st, 4);
        } else if (dst == 1) {
            const uint8_t st[] = { 0x48, 0x89, 0x44, 0x24, 0x08 };
            em_bytes(e, st, 5);
        } else if (dst == 2) {
            const uint8_t st[] = { 0x48, 0x89, 0x44, 0x24, 0x10 };
            em_bytes(e, st, 5);
        } else {
            em_mov_gpr(e, dst, 0, is64);
        }

        const uint8_t rest_acd[] = {
            0x48, 0x8B, 0x04, 0x24,
            0x48, 0x8B, 0x4C, 0x24, 0x08,
            0x48, 0x8B, 0x54, 0x24, 0x10
        };
        em_bytes(e, rest_acd, sizeof(rest_acd));
        em_lea_rsp(e, 24);
        return 1;
    }

    return 0;
}

int jit_try_promote(uintptr_t rip, const x86_insn_t *insn, x86_isa_cat_t cat) {
    if (g_no_jit || !insn || insn->len == 0) return 0;

    /* Tier A: 1-instruction in-place native AVX1 rewrite on very first hit */
    if (cat == ISA_AVX2 && try_tier_a_inplace(rip, insn)) {
        return 1;
    }

    /* Tier B requires >= 5 bytes for E9 rel32 */
    if (insn->len < 5 || !g_hits) return 0;

    AcquireSRWLockExclusive(&g_jit_lock);
    size_t idx = hash_rip(rip) & (JIT_HIT_SLOTS - 1);
    jit_hit_entry_t *h = &g_hits[idx];
    if (h->rip != rip) {
        h->rip = rip;
        h->hits = 1;
        h->done = 0;
        ReleaseSRWLockExclusive(&g_jit_lock);
        return 0;
    }
    if (h->done) {
        ReleaseSRWLockExclusive(&g_jit_lock);
        return 0;
    }
    if (++h->hits < 2) {
        ReleaseSRWLockExclusive(&g_jit_lock);
        return 0;
    }

    uint8_t *orig = (uint8_t *)rip;
    if (orig[0] == 0xE9 || orig[0] == 0xCC) {
        h->done = 1;
        ReleaseSRWLockExclusive(&g_jit_lock);
        return 0;
    }

    uint8_t *code_buf = jit_reserve_locked(rip, 128);
    if (!code_buf) {
        h->done = 1;
        ReleaseSRWLockExclusive(&g_jit_lock);
        return 0;
    }

    emit_buf_t eb = { .base = code_buf, .len = 0, .cap = 120, .err = 0 };
    int built = 0;
    if (cat == ISA_FMA3) {
        built = gen_fma3(&eb, rip, insn);
    } else if (cat == ISA_AVX2) {
        if (insn->vex_map == 3 && (insn->opcode == 0x00 || insn->opcode == 0x01))
            built = gen_vpermpd(&eb, rip, insn);
        else if (insn->vex_map == 1)
            built = gen_avx2_map1_bin(&eb, rip, insn);
    } else if (cat == ISA_BMI2) {
        built = gen_bmi2_shift_ror(&eb, rip, insn);
    } else if (cat == ISA_BMI1) {
        built = gen_bmi1_ops(&eb, rip, insn);
    }

    if (!built || eb.err) {
        h->done = 1;
        ReleaseSRWLockExclusive(&g_jit_lock);
        return 0;
    }

    uintptr_t next_rip = rip + insn->len;
    uintptr_t jmp_back_end = (uintptr_t)(eb.base + eb.len + 5);
    int64_t back_rel = (int64_t)next_rip - (int64_t)jmp_back_end;
    int64_t fwd_rel  = (int64_t)(uintptr_t)eb.base - (int64_t)(rip + 5);
    if (back_rel < INT32_MIN || back_rel > INT32_MAX ||
        fwd_rel  < INT32_MIN || fwd_rel  > INT32_MAX) {
        h->done = 1;
        ReleaseSRWLockExclusive(&g_jit_lock);
        return 0;
    }

    em_u8(&eb, 0xE9);
    em_u32(&eb, (uint32_t)(int32_t)back_rel);
    FlushInstructionCache(GetCurrentProcess(), eb.base, eb.len);
    jit_commit_locked(eb.base, eb.len);

    uint8_t jmp_patch[5];
    jmp_patch[0] = 0xE9;
    uint32_t fwd32 = (uint32_t)(int32_t)fwd_rel;
    memcpy(jmp_patch + 1, &fwd32, 4);

    int ok = patch_multi_bytes_locked(orig, insn->len, jmp_patch, 5);
    h->done = 1;
    ReleaseSRWLockExclusive(&g_jit_lock);

    if (ok) {
        InterlockedIncrement64(&g_jit_stats.trampolines_built);
        return 1;
    }
    return 0;
}
