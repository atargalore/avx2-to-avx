#include "avx2_emu.h"
#include "jit_patch.h"
#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

/* Verify Windows x64 CONTEXT lays out Rax..R15 contiguously in exact x86-64 index order 0..15 */
_Static_assert(offsetof(CONTEXT, R15) - offsetof(CONTEXT, Rax) == 15 * sizeof(DWORD64),
               "Windows x64 CONTEXT GPR layout mismatch");

avx2_emu_stats_t g_emu_stats = {0};

/* XState dynamic function pointers */
typedef BOOL  (WINAPI *PFN_GetXStateFeaturesMask)(PCONTEXT Context, PDWORD64 FeatureMask);
typedef BOOL  (WINAPI *PFN_SetXStateFeaturesMask)(PCONTEXT Context, DWORD64 FeatureMask);
typedef PVOID (WINAPI *PFN_LocateXStateFeature)(PCONTEXT Context, DWORD FeatureId, PDWORD Length);

static PFN_GetXStateFeaturesMask pGetXStateFeaturesMask = NULL;
static PFN_SetXStateFeaturesMask pSetXStateFeaturesMask = NULL;
static PFN_LocateXStateFeature   pLocateXStateFeature   = NULL;

#ifndef XSTATE_AVX
#define XSTATE_AVX 2
#endif
#ifndef XSTATE_MASK_AVX
#define XSTATE_MASK_AVX (1ULL << 2)
#endif

#define EFLAG_CF (1UL << 0)
#define EFLAG_ZF (1UL << 6)
#define EFLAG_SF (1UL << 7)
#define EFLAG_TF (1UL << 8)
#define EFLAG_OF (1UL << 11)

/* ==================== Aligned 256-bit YMM Union ==================== */
typedef union __attribute__((aligned(32))) ymm_u {
    struct { __m128i lo; __m128i hi; };
    struct { __m128  flo; __m128  fhi; };
    struct { __m128d dlo; __m128d dhi; };
    uint8_t  u8[32];
    int8_t   i8[32];
    uint16_t u16[16];
    int16_t  i16[16];
    uint32_t u32[8];
    int32_t  i32[8];
    uint64_t u64[4];
    int64_t  i64[4];
    float    f32[8];
    double   f64[4];
} ymm_t;

/* ==================== XState Session Cache (per VEH trap) ==================== */
typedef struct xstate_sess {
    PCONTEXT ctx;
    M128A   *ymm_hi;
    uint8_t  resolved;
    uint8_t  writable;
} xstate_sess_t;

static inline void xstate_init_sess(xstate_sess_t *xs, PCONTEXT ctx) {
    xs->ctx = ctx;
    xs->ymm_hi = NULL;
    xs->resolved = 0;
    xs->writable = 0;
}

static inline M128A *xstate_get_read(xstate_sess_t *xs) {
    if (!xs->resolved) {
        xs->resolved = 1;
        if (pGetXStateFeaturesMask && pLocateXStateFeature) {
            DWORD64 mask = 0;
            if (pGetXStateFeaturesMask(xs->ctx, &mask) && (mask & XSTATE_MASK_AVX)) {
                DWORD len = 0;
                M128A *hi = (M128A *)pLocateXStateFeature(xs->ctx, XSTATE_AVX, &len);
                if (hi && len >= 256) {
                    xs->ymm_hi = hi;
                    xs->writable = 1;
                }
            }
        }
    }
    return xs->ymm_hi;
}

static inline M128A *xstate_get_write256(xstate_sess_t *xs) {
    if (xs->writable) return xs->ymm_hi;
    xstate_get_read(xs);
    if (xs->writable) return xs->ymm_hi;

    if (pGetXStateFeaturesMask && pSetXStateFeaturesMask && pLocateXStateFeature) {
        DWORD64 mask = 0;
        if (pGetXStateFeaturesMask(xs->ctx, &mask)) {
            if (pSetXStateFeaturesMask(xs->ctx, mask | XSTATE_MASK_AVX)) {
                DWORD len = 0;
                M128A *hi = (M128A *)pLocateXStateFeature(xs->ctx, XSTATE_AVX, &len);
                if (hi && len >= 256) {
                    memset(hi, 0, 256);
                    xs->ymm_hi = hi;
                    xs->writable = 1;
                    return hi;
                }
            }
        }
    }
    return NULL;
}

/* ==================== Fast Register & EA Helpers ==================== */
static inline uint64_t *gpr_ptr(PCONTEXT ctx, int reg) {
    return (uint64_t *)(&ctx->Rax) + (reg & 15);
}

static inline uint64_t read_gpr(PCONTEXT ctx, int reg, int is64) {
    uint64_t v = ((const uint64_t *)&ctx->Rax)[reg & 15];
    return is64 ? v : (uint32_t)v;
}

static inline void write_gpr(PCONTEXT ctx, int reg, uint64_t val, int is64) {
    ((uint64_t *)&ctx->Rax)[reg & 15] = is64 ? val : (uint64_t)(uint32_t)val;
}

static inline void get_ymm(xstate_sess_t *xs, int reg, ymm_t *out) {
    reg &= 15;
    const M128A *xmms = &xs->ctx->Xmm0;
    out->lo = _mm_loadu_si128((const __m128i *)&xmms[reg]);
    M128A *hi = xstate_get_read(xs);
    out->hi = hi ? _mm_loadu_si128((const __m128i *)&hi[reg]) : _mm_setzero_si128();
}

static inline __m128i get_xmm_lo(PCONTEXT ctx, int reg) {
    return _mm_loadu_si128((const __m128i *)&(&ctx->Xmm0)[reg & 15]);
}

static inline int set_ymm256(xstate_sess_t *xs, int reg, const ymm_t *val) {
    reg &= 15;
    M128A *xmms = &xs->ctx->Xmm0;
    _mm_storeu_si128((__m128i *)&xmms[reg], val->lo);
    M128A *hi = xstate_get_write256(xs);
    if (!hi) return 0;
    _mm_storeu_si128((__m128i *)&hi[reg], val->hi);
    return 1;
}

static inline void set_ymm128(xstate_sess_t *xs, int reg, __m128i val) {
    reg &= 15;
    M128A *xmms = &xs->ctx->Xmm0;
    _mm_storeu_si128((__m128i *)&xmms[reg], val);
    M128A *hi = xstate_get_read(xs);
    if (hi) _mm_storeu_si128((__m128i *)&hi[reg], _mm_setzero_si128());
}

/* ==================== Pre-Decoded UOP & Per-Thread I-Cache ==================== */
#define UOP_MOD3     0x0001u
#define UOP_RIPREL   0x0002u
#define UOP_SIB      0x0004u
#define UOP_NOBASE   0x0008u
#define UOP_NOINDEX  0x0010u
#define UOP_L256     0x0020u
#define UOP_W64      0x0040u
#define UOP_HAS66    0x0080u
#define UOP_HAS67    0x0100u
#define UOP_SEG_GS   0x0200u

struct emu_uop;
typedef int (*emu_uop_fn)(xstate_sess_t *xs, const struct emu_uop *u, uint64_t next_rip);

typedef struct emu_uop {
    uintptr_t  rip;
    emu_uop_fn handler;     /* NULL = cached non-emulated (native) instruction */
    uint32_t   head32;      /* first up-to-4 bytes at rip for self-mod/reload safety */
    uint32_t   tail32;      /* last up-to-4 bytes at rip + len - 4 */
    int32_t    disp;
    uint16_t   flags;
    uint8_t    len;
    uint8_t    opcode;
    uint8_t    pp;
    uint8_t    reg_raw;     /* 0..7 raw modrm.reg (for shift /1../7 sub-opcodes) */
    uint8_t    dst;         /* 0..15 extended reg */
    uint8_t    vvvv;        /* 0..15 VEX.vvvv */
    uint8_t    rm_ext;      /* 0..15 extended rm */
    uint8_t    base_ext;    /* 0..15 extended SIB base */
    uint8_t    index_ext;   /* 0..15 extended SIB index */
    uint8_t    sib_scale;   /* 0..3 */
    uint8_t    imm8;
    uint8_t    cat;         /* x86_isa_cat_t */
    uint8_t    jit_done;    /* 0,1 = counting hits; >=2 = already JIT-promoted or permanently un-JIT-able */
} emu_uop_t;

#define EMU_ICACHE_BITS 12
#define EMU_ICACHE_SIZE (1u << EMU_ICACHE_BITS)
#define EMU_ICACHE_MASK (EMU_ICACHE_SIZE - 1u)

typedef struct emu_tls {
    struct emu_tls *next;
    int64_t counts[8];      /* indexed by x86_isa_cat_t */
    int64_t flushed[8];     /* already flushed to g_emu_stats */
    emu_uop_t icache[EMU_ICACHE_SIZE];
} emu_tls_t;

static DWORD    g_tls_slot = TLS_OUT_OF_INDEXES;
static SRWLOCK  g_tls_lock = SRWLOCK_INIT;
static emu_tls_t *g_tls_head = NULL;

void avx2_emu_init(void) {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (k32) {
        pGetXStateFeaturesMask = (PFN_GetXStateFeaturesMask)GetProcAddress(k32, "GetXStateFeaturesMask");
        pSetXStateFeaturesMask = (PFN_SetXStateFeaturesMask)GetProcAddress(k32, "SetXStateFeaturesMask");
        pLocateXStateFeature   = (PFN_LocateXStateFeature)GetProcAddress(k32, "LocateXStateFeature");
    }
    if (g_tls_slot == TLS_OUT_OF_INDEXES) {
        g_tls_slot = TlsAlloc();
    }
}

void avx2_emu_flush_stats(void) {
    AcquireSRWLockShared(&g_tls_lock);
    for (emu_tls_t *t = g_tls_head; t; t = t->next) {
        int64_t d_avx2  = t->counts[ISA_AVX2]  - t->flushed[ISA_AVX2];
        int64_t d_fma3  = t->counts[ISA_FMA3]  - t->flushed[ISA_FMA3];
        int64_t d_bmi1  = t->counts[ISA_BMI1]  - t->flushed[ISA_BMI1];
        int64_t d_bmi2  = t->counts[ISA_BMI2]  - t->flushed[ISA_BMI2];
        int64_t d_movbe = t->counts[ISA_MOVBE] - t->flushed[ISA_MOVBE];
        if (d_avx2)  { InterlockedAdd64(&g_emu_stats.avx2_count,  d_avx2);  t->flushed[ISA_AVX2]  += d_avx2; }
        if (d_fma3)  { InterlockedAdd64(&g_emu_stats.fma3_count,  d_fma3);  t->flushed[ISA_FMA3]  += d_fma3; }
        if (d_bmi1)  { InterlockedAdd64(&g_emu_stats.bmi1_count,  d_bmi1);  t->flushed[ISA_BMI1]  += d_bmi1; }
        if (d_bmi2)  { InterlockedAdd64(&g_emu_stats.bmi2_count,  d_bmi2);  t->flushed[ISA_BMI2]  += d_bmi2; }
        if (d_movbe) { InterlockedAdd64(&g_emu_stats.movbe_count, d_movbe); t->flushed[ISA_MOVBE] += d_movbe; }
    }
    ReleaseSRWLockShared(&g_tls_lock);
}

void avx2_emu_shutdown(void) {
    avx2_emu_flush_stats();
    if (g_tls_slot != TLS_OUT_OF_INDEXES) {
        TlsFree(g_tls_slot);
        g_tls_slot = TLS_OUT_OF_INDEXES;
    }
    AcquireSRWLockExclusive(&g_tls_lock);
    emu_tls_t *cur = g_tls_head;
    g_tls_head = NULL;
    ReleaseSRWLockExclusive(&g_tls_lock);
    while (cur) {
        emu_tls_t *nxt = cur->next;
        VirtualFree(cur, 0, MEM_RELEASE);
        cur = nxt;
    }
}

static inline emu_tls_t *get_tls(void) {
    if (g_tls_slot == TLS_OUT_OF_INDEXES) return NULL;
    emu_tls_t *t = (emu_tls_t *)TlsGetValue(g_tls_slot);
    if (__builtin_expect(t != NULL, 1)) return t;

    t = (emu_tls_t *)VirtualAlloc(NULL, sizeof(emu_tls_t), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!t) return NULL;
    TlsSetValue(g_tls_slot, t);

    AcquireSRWLockExclusive(&g_tls_lock);
    t->next = g_tls_head;
    g_tls_head = t;
    ReleaseSRWLockExclusive(&g_tls_lock);
    return t;
}

static inline uintptr_t calc_ea_uop(PCONTEXT ctx, const emu_uop_t *u, uint64_t next_rip) {
    const uint64_t *gprs = (const uint64_t *)&ctx->Rax;
    uint16_t f = u->flags;
    uintptr_t ea;
    if (__builtin_expect(!(f & (UOP_SIB | UOP_RIPREL)), 1)) {
        ea = (uintptr_t)(gprs[u->rm_ext] + (int64_t)u->disp);
    } else if (f & UOP_RIPREL) {
        ea = (uintptr_t)(next_rip + (int64_t)u->disp);
    } else {
        uint64_t base = (f & UOP_NOBASE)  ? 0 : gprs[u->base_ext];
        uint64_t idx  = (f & UOP_NOINDEX) ? 0 : (gprs[u->index_ext] << u->sib_scale);
        ea = (uintptr_t)(base + idx + (int64_t)u->disp);
    }
    if (__builtin_expect(f & (UOP_HAS67 | UOP_SEG_GS), 0)) {
        if (f & UOP_HAS67)  ea &= 0xFFFFFFFFULL;
        if (f & UOP_SEG_GS) ea += (uintptr_t)__readgsqword(0x30);
    }
    return ea;
}

static inline void load_ymm256_uop(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip, ymm_t *out) {
    if (u->flags & UOP_MOD3) {
        get_ymm(xs, u->rm_ext, out);
    } else {
        const __m128i *p = (const __m128i *)calc_ea_uop(xs->ctx, u, next_rip);
        out->lo = _mm_loadu_si128(p);
        out->hi = _mm_loadu_si128(p + 1);
    }
}

static inline void load_ymm_width_uop(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip, ymm_t *out) {
    if (u->flags & UOP_MOD3) {
        get_ymm(xs, u->rm_ext, out);
    } else {
        const __m128i *p = (const __m128i *)calc_ea_uop(xs->ctx, u, next_rip);
        out->lo = _mm_loadu_si128(p);
        out->hi = (u->flags & UOP_L256) ? _mm_loadu_si128(p + 1) : _mm_setzero_si128();
    }
}

static inline void write_ymm_uop(xstate_sess_t *xs, const emu_uop_t *u, int reg, const ymm_t *val) {
    if (u->flags & UOP_L256) set_ymm256(xs, reg, val);
    else set_ymm128(xs, reg, val->lo);
}

/* ==================== Vectorized SSSE3 / SSE4.2 / AVX1 Helpers ==================== */
static const int8_t g_bsr_lut[32] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
};
static const int8_t g_bsl_lut[32] = {
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
};

static const uint32_t __attribute__((aligned(16))) g_blendd_lut[16][4] = {
    {0,0,0,0},             {~0u,0,0,0},           {0,~0u,0,0},           {~0u,~0u,0,0},
    {0,0,~0u,0},           {~0u,0,~0u,0},         {0,~0u,~0u,0},         {~0u,~0u,~0u,0},
    {0,0,0,~0u},           {~0u,0,0,~0u},         {0,~0u,0,~0u},         {~0u,~0u,0,~0u},
    {0,0,~0u,~0u},         {~0u,0,~0u,~0u},       {0,~0u,~0u,~0u},       {~0u,~0u,~0u,~0u}
};

static inline __m128i byte_shift_right(__m128i a, uint8_t cnt) {
    if (cnt >= 16) return _mm_setzero_si128();
    return _mm_shuffle_epi8(a, _mm_loadu_si128((const __m128i *)(g_bsr_lut + cnt)));
}

static inline __m128i byte_shift_left(__m128i a, uint8_t cnt) {
    if (cnt >= 16) return _mm_setzero_si128();
    return _mm_shuffle_epi8(a, _mm_loadu_si128((const __m128i *)(g_bsl_lut + (16 - cnt))));
}

static inline __m128i shufd_mask(uint8_t imm) {
    return _mm_setr_epi32(
        (int)(0x03020100u + ((imm & 3u) * 0x04040404u)),
        (int)(0x03020100u + (((imm >> 2) & 3u) * 0x04040404u)),
        (int)(0x03020100u + (((imm >> 4) & 3u) * 0x04040404u)),
        (int)(0x03020100u + (((imm >> 6) & 3u) * 0x04040404u)));
}

static inline __m128i shuflw_mask(uint8_t imm) {
    uint64_t lo =
        ((uint64_t)(0x0100u + ((imm & 3u) * 0x0202u))) |
        ((uint64_t)(0x0100u + (((imm >> 2) & 3u) * 0x0202u)) << 16) |
        ((uint64_t)(0x0100u + (((imm >> 4) & 3u) * 0x0202u)) << 32) |
        ((uint64_t)(0x0100u + (((imm >> 6) & 3u) * 0x0202u)) << 48);
    return _mm_set_epi64x(0x0F0E0D0C0B0A0908LL, (long long)lo);
}

static inline __m128i shufhw_mask(uint8_t imm) {
    uint64_t hi =
        ((uint64_t)(0x0908u + ((imm & 3u) * 0x0202u))) |
        ((uint64_t)(0x0908u + (((imm >> 2) & 3u) * 0x0202u)) << 16) |
        ((uint64_t)(0x0908u + (((imm >> 4) & 3u) * 0x0202u)) << 32) |
        ((uint64_t)(0x0908u + (((imm >> 6) & 3u) * 0x0202u)) << 48);
    return _mm_set_epi64x((long long)hi, 0x0706050403020100LL);
}

static inline __m128i blendw_mask(uint8_t imm) {
    const __m128i bit = _mm_setr_epi8(1,1, 2,2, 4,4, 8,8, 16,16, 32,32, 64,64, (char)0x80,(char)0x80);
    __m128i m = _mm_set1_epi8((char)imm);
    return _mm_cmpeq_epi8(_mm_and_si128(m, bit), bit);
}

static inline __m128i alignr_fast(__m128i a, __m128i b, uint8_t imm) {
    if (imm == 0) return b;
    if (imm < 16) {
        __m128i lo = _mm_shuffle_epi8(b, _mm_loadu_si128((const __m128i *)(g_bsr_lut + imm)));
        __m128i hi = _mm_shuffle_epi8(a, _mm_loadu_si128((const __m128i *)(g_bsl_lut + imm)));
        return _mm_or_si128(lo, hi);
    }
    if (imm < 32) {
        return _mm_shuffle_epi8(a, _mm_loadu_si128((const __m128i *)(g_bsr_lut + (imm - 16))));
    }
    return _mm_setzero_si128();
}

/* Shift count intrinsics using native SSE2 variable shift (`_mm_srl_epi*` / `_mm_sll_epi*` / `_mm_sra_epi*`)! */
static inline __m128i srlw_cnt(__m128i a, __m128i c) { return _mm_srl_epi16(a, c); }
static inline __m128i srld_cnt(__m128i a, __m128i c) { return _mm_srl_epi32(a, c); }
static inline __m128i srlq_cnt(__m128i a, __m128i c) { return _mm_srl_epi64(a, c); }
static inline __m128i sraw_cnt(__m128i a, __m128i c) { return _mm_sra_epi16(a, c); }
static inline __m128i srad_cnt(__m128i a, __m128i c) { return _mm_sra_epi32(a, c); }
static inline __m128i sllw_cnt(__m128i a, __m128i c) { return _mm_sll_epi16(a, c); }
static inline __m128i slld_cnt(__m128i a, __m128i c) { return _mm_sll_epi32(a, c); }
static inline __m128i sllq_cnt(__m128i a, __m128i c) { return _mm_sll_epi64(a, c); }

static __m128i mpsadbw_dyn(__m128i a, __m128i b, uint8_t sel) {
    /* Native SSE4.1 _mm_mpsadbw_epu8 dispatch for all 8 selector values! */
    switch (sel & 7) {
    case 0: return _mm_mpsadbw_epu8(a, b, 0);
    case 1: return _mm_mpsadbw_epu8(a, b, 1);
    case 2: return _mm_mpsadbw_epu8(a, b, 2);
    case 3: return _mm_mpsadbw_epu8(a, b, 3);
    case 4: return _mm_mpsadbw_epu8(a, b, 4);
    case 5: return _mm_mpsadbw_epu8(a, b, 5);
    case 6: return _mm_mpsadbw_epu8(a, b, 6);
    default: return _mm_mpsadbw_epu8(a, b, 7);
    }
}

/* ==================== Specialized UOP Handlers ==================== */

/* Fast dedicated handlers for the hottest AVX2 instructions */
static int uop_vpaddd(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    ymm_t a, b, r;
    get_ymm(xs, u->vvvv, &a);
    load_ymm256_uop(xs, u, next_rip, &b);
    r.lo = _mm_add_epi32(a.lo, b.lo);
    r.hi = _mm_add_epi32(a.hi, b.hi);
    return set_ymm256(xs, u->dst, &r);
}

static int uop_vpsubd(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    ymm_t a, b, r;
    get_ymm(xs, u->vvvv, &a);
    load_ymm256_uop(xs, u, next_rip, &b);
    r.lo = _mm_sub_epi32(a.lo, b.lo);
    r.hi = _mm_sub_epi32(a.hi, b.hi);
    return set_ymm256(xs, u->dst, &r);
}

static int uop_vpxor(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    ymm_t a, b, r;
    if ((u->flags & UOP_MOD3) && u->vvvv == u->rm_ext) {
        r.lo = _mm_setzero_si128();
        r.hi = _mm_setzero_si128();
        return set_ymm256(xs, u->dst, &r);
    }
    get_ymm(xs, u->vvvv, &a);
    load_ymm256_uop(xs, u, next_rip, &b);
    r.lo = _mm_xor_si128(a.lo, b.lo);
    r.hi = _mm_xor_si128(a.hi, b.hi);
    return set_ymm256(xs, u->dst, &r);
}

static int uop_vpand(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    ymm_t a, b, r;
    get_ymm(xs, u->vvvv, &a);
    load_ymm256_uop(xs, u, next_rip, &b);
    r.lo = _mm_and_si128(a.lo, b.lo);
    r.hi = _mm_and_si128(a.hi, b.hi);
    return set_ymm256(xs, u->dst, &r);
}

static int uop_vpor(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    ymm_t a, b, r;
    get_ymm(xs, u->vvvv, &a);
    load_ymm256_uop(xs, u, next_rip, &b);
    r.lo = _mm_or_si128(a.lo, b.lo);
    r.hi = _mm_or_si128(a.hi, b.hi);
    return set_ymm256(xs, u->dst, &r);
}

static int uop_vpshufd(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    ymm_t b, r;
    load_ymm256_uop(xs, u, next_rip, &b);
    __m128i m = shufd_mask(u->imm8);
    r.lo = _mm_shuffle_epi8(b.lo, m);
    r.hi = _mm_shuffle_epi8(b.hi, m);
    return set_ymm256(xs, u->dst, &r);
}

static int uop_vpmovmskb(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    (void)next_rip;
    ymm_t b;
    get_ymm(xs, u->rm_ext, &b);
    uint32_t m_lo = (uint32_t)_mm_movemask_epi8(b.lo);
    uint32_t m_hi = (uint32_t)_mm_movemask_epi8(b.hi);
    write_gpr(xs->ctx, u->dst, (uint64_t)(m_lo | (m_hi << 16)), 0);
    return 1;
}

static int uop_vpblendd(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    ymm_t a, b, r;
    get_ymm(xs, u->vvvv, &a);
    load_ymm_width_uop(xs, u, next_rip, &b);
    __m128i mlo = _mm_load_si128((const __m128i *)g_blendd_lut[u->imm8 & 15]);
    r.lo = _mm_blendv_epi8(a.lo, b.lo, mlo);
    if (u->flags & UOP_L256) {
        __m128i mhi = _mm_load_si128((const __m128i *)g_blendd_lut[(u->imm8 >> 4) & 15]);
        r.hi = _mm_blendv_epi8(a.hi, b.hi, mhi);
        return set_ymm256(xs, u->dst, &r);
    }
    set_ymm128(xs, u->dst, r.lo);
    return 1;
}

/* General Map 1 handler */
static int uop_avx2_map1(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    uint8_t op = u->opcode;
    uint8_t pp = u->pp;
    ymm_t a, b, r;

    if ((pp == 2 || pp == 3) && op == 0x70) {
        load_ymm256_uop(xs, u, next_rip, &b);
        __m128i m = (pp == 2) ? shufhw_mask(u->imm8) : shuflw_mask(u->imm8);
        r.lo = _mm_shuffle_epi8(b.lo, m);
        r.hi = _mm_shuffle_epi8(b.hi, m);
        return set_ymm256(xs, u->dst, &r);
    }

    if (op == 0x71 || op == 0x72 || op == 0x73) {
        get_ymm(xs, u->rm_ext, &a);
        __m128i cv = _mm_cvtsi32_si128(u->imm8);
        if (op == 0x71) {
            if (u->reg_raw == 2)      { r.lo = srlw_cnt(a.lo, cv); r.hi = srlw_cnt(a.hi, cv); }
            else if (u->reg_raw == 4) { r.lo = sraw_cnt(a.lo, cv); r.hi = sraw_cnt(a.hi, cv); }
            else if (u->reg_raw == 6) { r.lo = sllw_cnt(a.lo, cv); r.hi = sllw_cnt(a.hi, cv); }
            else return 0;
        } else if (op == 0x72) {
            if (u->reg_raw == 2)      { r.lo = srld_cnt(a.lo, cv); r.hi = srld_cnt(a.hi, cv); }
            else if (u->reg_raw == 4) { r.lo = srad_cnt(a.lo, cv); r.hi = srad_cnt(a.hi, cv); }
            else if (u->reg_raw == 6) { r.lo = slld_cnt(a.lo, cv); r.hi = slld_cnt(a.hi, cv); }
            else return 0;
        } else {
            if (u->reg_raw == 2)      { r.lo = srlq_cnt(a.lo, cv); r.hi = srlq_cnt(a.hi, cv); }
            else if (u->reg_raw == 3) { r.lo = byte_shift_right(a.lo, u->imm8); r.hi = byte_shift_right(a.hi, u->imm8); }
            else if (u->reg_raw == 6) { r.lo = sllq_cnt(a.lo, cv); r.hi = sllq_cnt(a.hi, cv); }
            else if (u->reg_raw == 7) { r.lo = byte_shift_left(a.lo, u->imm8);  r.hi = byte_shift_left(a.hi, u->imm8); }
            else return 0;
        }
        return set_ymm256(xs, u->vvvv, &r);
    }

    if (op == 0xD1 || op == 0xD2 || op == 0xD3 ||
        op == 0xE1 || op == 0xE2 ||
        op == 0xF1 || op == 0xF2 || op == 0xF3) {
        get_ymm(xs, u->vvvv, &a);
        __m128i cv;
        if (u->flags & UOP_MOD3) {
            cv = get_xmm_lo(xs->ctx, u->rm_ext);
        } else {
            uint64_t cnt = *(const uint64_t *)calc_ea_uop(xs->ctx, u, next_rip);
            cv = _mm_cvtsi64_si128((long long)cnt);
        }
        switch (op) {
        case 0xD1: r.lo = srlw_cnt(a.lo, cv); r.hi = srlw_cnt(a.hi, cv); break;
        case 0xD2: r.lo = srld_cnt(a.lo, cv); r.hi = srld_cnt(a.hi, cv); break;
        case 0xD3: r.lo = srlq_cnt(a.lo, cv); r.hi = srlq_cnt(a.hi, cv); break;
        case 0xE1: r.lo = sraw_cnt(a.lo, cv); r.hi = sraw_cnt(a.hi, cv); break;
        case 0xE2: r.lo = srad_cnt(a.lo, cv); r.hi = srad_cnt(a.hi, cv); break;
        case 0xF1: r.lo = sllw_cnt(a.lo, cv); r.hi = sllw_cnt(a.hi, cv); break;
        case 0xF2: r.lo = slld_cnt(a.lo, cv); r.hi = slld_cnt(a.hi, cv); break;
        default:   r.lo = sllq_cnt(a.lo, cv); r.hi = sllq_cnt(a.hi, cv); break;
        }
        return set_ymm256(xs, u->dst, &r);
    }

    get_ymm(xs, u->vvvv, &a);
    load_ymm256_uop(xs, u, next_rip, &b);
    switch (op) {
    case 0x60: r.lo = _mm_unpacklo_epi8(a.lo, b.lo);  r.hi = _mm_unpacklo_epi8(a.hi, b.hi);  break;
    case 0x61: r.lo = _mm_unpacklo_epi16(a.lo, b.lo); r.hi = _mm_unpacklo_epi16(a.hi, b.hi); break;
    case 0x62: r.lo = _mm_unpacklo_epi32(a.lo, b.lo); r.hi = _mm_unpacklo_epi32(a.hi, b.hi); break;
    case 0x63: r.lo = _mm_packs_epi16(a.lo, b.lo);    r.hi = _mm_packs_epi16(a.hi, b.hi);    break;
    case 0x64: r.lo = _mm_cmpgt_epi8(a.lo, b.lo);     r.hi = _mm_cmpgt_epi8(a.hi, b.hi);     break;
    case 0x65: r.lo = _mm_cmpgt_epi16(a.lo, b.lo);    r.hi = _mm_cmpgt_epi16(a.hi, b.hi);    break;
    case 0x66: r.lo = _mm_cmpgt_epi32(a.lo, b.lo);    r.hi = _mm_cmpgt_epi32(a.hi, b.hi);    break;
    case 0x67: r.lo = _mm_packus_epi16(a.lo, b.lo);   r.hi = _mm_packus_epi16(a.hi, b.hi);   break;
    case 0x68: r.lo = _mm_unpackhi_epi8(a.lo, b.lo);  r.hi = _mm_unpackhi_epi8(a.hi, b.hi);  break;
    case 0x69: r.lo = _mm_unpackhi_epi16(a.lo, b.lo); r.hi = _mm_unpackhi_epi16(a.hi, b.hi); break;
    case 0x6A: r.lo = _mm_unpackhi_epi32(a.lo, b.lo); r.hi = _mm_unpackhi_epi32(a.hi, b.hi); break;
    case 0x6B: r.lo = _mm_packs_epi32(a.lo, b.lo);    r.hi = _mm_packs_epi32(a.hi, b.hi);    break;
    case 0x6C: r.lo = _mm_unpacklo_epi64(a.lo, b.lo); r.hi = _mm_unpacklo_epi64(a.hi, b.hi); break;
    case 0x6D: r.lo = _mm_unpackhi_epi64(a.lo, b.lo); r.hi = _mm_unpackhi_epi64(a.hi, b.hi); break;
    case 0x74: r.lo = _mm_cmpeq_epi8(a.lo, b.lo);     r.hi = _mm_cmpeq_epi8(a.hi, b.hi);     break;
    case 0x75: r.lo = _mm_cmpeq_epi16(a.lo, b.lo);    r.hi = _mm_cmpeq_epi16(a.hi, b.hi);    break;
    case 0x76: r.lo = _mm_cmpeq_epi32(a.lo, b.lo);    r.hi = _mm_cmpeq_epi32(a.hi, b.hi);    break;
    case 0xD4: r.lo = _mm_add_epi64(a.lo, b.lo);      r.hi = _mm_add_epi64(a.hi, b.hi);      break;
    case 0xD5: r.lo = _mm_mullo_epi16(a.lo, b.lo);    r.hi = _mm_mullo_epi16(a.hi, b.hi);    break;
    case 0xD8: r.lo = _mm_subs_epu8(a.lo, b.lo);      r.hi = _mm_subs_epu8(a.hi, b.hi);      break;
    case 0xD9: r.lo = _mm_subs_epu16(a.lo, b.lo);     r.hi = _mm_subs_epu16(a.hi, b.hi);     break;
    case 0xDA: r.lo = _mm_min_epu8(a.lo, b.lo);       r.hi = _mm_min_epu8(a.hi, b.hi);       break;
    case 0xDB: r.lo = _mm_and_si128(a.lo, b.lo);      r.hi = _mm_and_si128(a.hi, b.hi);      break;
    case 0xDC: r.lo = _mm_adds_epu8(a.lo, b.lo);      r.hi = _mm_adds_epu8(a.hi, b.hi);      break;
    case 0xDD: r.lo = _mm_adds_epu16(a.lo, b.lo);     r.hi = _mm_adds_epu16(a.hi, b.hi);     break;
    case 0xDE: r.lo = _mm_max_epu8(a.lo, b.lo);       r.hi = _mm_max_epu8(a.hi, b.hi);       break;
    case 0xDF: r.lo = _mm_andnot_si128(a.lo, b.lo);   r.hi = _mm_andnot_si128(a.hi, b.hi);   break;
    case 0xE0: r.lo = _mm_avg_epu8(a.lo, b.lo);       r.hi = _mm_avg_epu8(a.hi, b.hi);       break;
    case 0xE3: r.lo = _mm_avg_epu16(a.lo, b.lo);      r.hi = _mm_avg_epu16(a.hi, b.hi);      break;
    case 0xE4: r.lo = _mm_mulhi_epu16(a.lo, b.lo);    r.hi = _mm_mulhi_epu16(a.hi, b.hi);    break;
    case 0xE5: r.lo = _mm_mulhi_epi16(a.lo, b.lo);    r.hi = _mm_mulhi_epi16(a.hi, b.hi);    break;
    case 0xE8: r.lo = _mm_subs_epi8(a.lo, b.lo);      r.hi = _mm_subs_epi8(a.hi, b.hi);      break;
    case 0xE9: r.lo = _mm_subs_epi16(a.lo, b.lo);     r.hi = _mm_subs_epi16(a.hi, b.hi);     break;
    case 0xEA: r.lo = _mm_min_epi16(a.lo, b.lo);      r.hi = _mm_min_epi16(a.hi, b.hi);      break;
    case 0xEB: r.lo = _mm_or_si128(a.lo, b.lo);       r.hi = _mm_or_si128(a.hi, b.hi);       break;
    case 0xEC: r.lo = _mm_adds_epi8(a.lo, b.lo);      r.hi = _mm_adds_epi8(a.hi, b.hi);      break;
    case 0xED: r.lo = _mm_adds_epi16(a.lo, b.lo);     r.hi = _mm_adds_epi16(a.hi, b.hi);     break;
    case 0xEE: r.lo = _mm_max_epi16(a.lo, b.lo);      r.hi = _mm_max_epi16(a.hi, b.hi);      break;
    case 0xEF: r.lo = _mm_xor_si128(a.lo, b.lo);      r.hi = _mm_xor_si128(a.hi, b.hi);      break;
    case 0xF4: r.lo = _mm_mul_epu32(a.lo, b.lo);      r.hi = _mm_mul_epu32(a.hi, b.hi);      break;
    case 0xF5: r.lo = _mm_madd_epi16(a.lo, b.lo);     r.hi = _mm_madd_epi16(a.hi, b.hi);     break;
    case 0xF6: r.lo = _mm_sad_epu8(a.lo, b.lo);       r.hi = _mm_sad_epu8(a.hi, b.hi);       break;
    case 0xF8: r.lo = _mm_sub_epi8(a.lo, b.lo);       r.hi = _mm_sub_epi8(a.hi, b.hi);       break;
    case 0xF9: r.lo = _mm_sub_epi16(a.lo, b.lo);      r.hi = _mm_sub_epi16(a.hi, b.hi);      break;
    case 0xFA: r.lo = _mm_sub_epi32(a.lo, b.lo);      r.hi = _mm_sub_epi32(a.hi, b.hi);      break;
    case 0xFB: r.lo = _mm_sub_epi64(a.lo, b.lo);      r.hi = _mm_sub_epi64(a.hi, b.hi);      break;
    case 0xFC: r.lo = _mm_add_epi8(a.lo, b.lo);       r.hi = _mm_add_epi8(a.hi, b.hi);       break;
    case 0xFD: r.lo = _mm_add_epi16(a.lo, b.lo);      r.hi = _mm_add_epi16(a.hi, b.hi);      break;
    case 0xFE: r.lo = _mm_add_epi32(a.lo, b.lo);      r.hi = _mm_add_epi32(a.hi, b.hi);      break;
    default: return 0;
    }
    return set_ymm256(xs, u->dst, &r);
}

/* ==================== AVX1-Accelerated FMA3 ==================== */
static inline __m128 fma_ps4_avx1(uint8_t lo_op, __m128 p1, __m128 p2, __m128 p3) {
    /* Exact 48-bit float product in 53-bit AVX1 double hardware! */
    __m256d d1 = _mm256_cvtps_pd(p1);
    __m256d d2 = _mm256_cvtps_pd(p2);
    __m256d d3 = _mm256_cvtps_pd(p3);
    __m256d prod = _mm256_mul_pd(d1, d2);
    __m256d res;
    switch (lo_op) {
    case 0x06: /* FMADDSUB: even -d3, odd +d3 */
        res = _mm256_addsub_pd(prod, d3);
        break;
    case 0x07: /* FMSUBADD: even +d3, odd -d3 */
        res = _mm256_addsub_pd(prod, _mm256_xor_pd(d3, _mm256_set1_pd(-0.0)));
        break;
    case 0x08: /* FMADD */
        res = _mm256_add_pd(prod, d3);
        break;
    case 0x0A: /* FMSUB */
        res = _mm256_sub_pd(prod, d3);
        break;
    case 0x0C: /* FNMADD: -d1*d2 + d3 = d3 - prod */
        res = _mm256_sub_pd(d3, prod);
        break;
    default:   /* FNMSUB: -d1*d2 - d3 */
        res = _mm256_sub_pd(_mm256_xor_pd(prod, _mm256_set1_pd(-0.0)), d3);
        break;
    }
    return _mm256_cvtpd_ps(res);
}

static inline double fma_f64_lane(uint8_t lo_op, int lane, double op1, double op2, double op3) {
    switch (lo_op) {
    case 0x06: return (lane & 1) ? fma(op1, op2, op3) : fma(op1, op2, -op3);
    case 0x07: return (lane & 1) ? fma(op1, op2, -op3) : fma(op1, op2, op3);
    case 0x08: case 0x09: return fma(op1, op2, op3);
    case 0x0A: case 0x0B: return fma(op1, op2, -op3);
    case 0x0C: case 0x0D: return fma(-op1, op2, op3);
    default:              return fma(-op1, op2, -op3);
    }
}

static int uop_fma3(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    uint8_t op = u->opcode;
    uint8_t hi = op & 0xF0;
    uint8_t lo = op & 0x0F;
    int is_scalar = (lo == 0x09 || lo == 0x0B || lo == 0x0D || lo == 0x0F);
    int is_double = (u->flags & UOP_W64) != 0;

    if (!is_double) {
        if (is_scalar) {
            ymm_t r;
            r.lo = get_xmm_lo(xs->ctx, u->dst);
            __m128i vb = get_xmm_lo(xs->ctx, u->vvvv);
            float fa, fb, fc;
            memcpy(&fa, &r.lo, 4);
            memcpy(&fb, &vb, 4);
            if (u->flags & UOP_MOD3) {
                __m128i vc = get_xmm_lo(xs->ctx, u->rm_ext);
                memcpy(&fc, &vc, 4);
            } else {
                fc = *(const float *)calc_ea_uop(xs->ctx, u, next_rip);
            }
            double op1, op2, op3;
            if (hi == 0x90)      { op1 = fa; op2 = fc; op3 = fb; }
            else if (hi == 0xA0) { op1 = fb; op2 = fa; op3 = fc; }
            else                 { op1 = fb; op2 = fc; op3 = fa; }
            double prod = op1 * op2;
            double res;
            if (lo == 0x09)      res = prod + op3;
            else if (lo == 0x0B) res = prod - op3;
            else if (lo == 0x0D) res = op3 - prod;
            else                 res = (-prod) - op3;
            r.f32[0] = (float)res;
            set_ymm128(xs, u->dst, r.lo);
            return 1;
        }

        /* Packed single-precision FMA3: 100% hardware AVX1 256-bit double vector pipeline! */
        ymm_t a, b, c, r;
        if (u->flags & UOP_L256) {
            get_ymm(xs, u->dst, &a);
            get_ymm(xs, u->vvvv, &b);
            load_ymm256_uop(xs, u, next_rip, &c);
            const ymm_t *p1, *p2, *p3;
            if (hi == 0x90)      { p1 = &a; p2 = &c; p3 = &b; }
            else if (hi == 0xA0) { p1 = &b; p2 = &a; p3 = &c; }
            else                 { p1 = &b; p2 = &c; p3 = &a; }
            r.flo = fma_ps4_avx1(lo, p1->flo, p2->flo, p3->flo);
            r.fhi = fma_ps4_avx1(lo, p1->fhi, p2->fhi, p3->fhi);
            return set_ymm256(xs, u->dst, &r);
        } else {
            a.lo = get_xmm_lo(xs->ctx, u->dst);
            b.lo = get_xmm_lo(xs->ctx, u->vvvv);
            c.lo = (u->flags & UOP_MOD3) ? get_xmm_lo(xs->ctx, u->rm_ext)
                                         : _mm_loadu_si128((const __m128i *)calc_ea_uop(xs->ctx, u, next_rip));
            __m128 p1, p2, p3;
            if (hi == 0x90)      { p1 = a.flo; p2 = c.flo; p3 = b.flo; }
            else if (hi == 0xA0) { p1 = b.flo; p2 = a.flo; p3 = c.flo; }
            else                 { p1 = b.flo; p2 = c.flo; p3 = a.flo; }
            r.flo = fma_ps4_avx1(lo, p1, p2, p3);
            set_ymm128(xs, u->dst, r.lo);
            return 1;
        }
    } else {
        /* Double-precision FMA3: IEEE-754 exact fma() without stack memcpy */
        ymm_t a, b, c, r;
        if (is_scalar) {
            r.lo = get_xmm_lo(xs->ctx, u->dst);
            b.lo = get_xmm_lo(xs->ctx, u->vvvv);
            double dc = (u->flags & UOP_MOD3)
                        ? ((ymm_t){ .lo = get_xmm_lo(xs->ctx, u->rm_ext) }).f64[0]
                        : *(const double *)calc_ea_uop(xs->ctx, u, next_rip);
            double da = r.f64[0], db = b.f64[0];
            double op1, op2, op3;
            if (hi == 0x90)      { op1 = da; op2 = dc; op3 = db; }
            else if (hi == 0xA0) { op1 = db; op2 = da; op3 = dc; }
            else                 { op1 = db; op2 = dc; op3 = da; }
            r.f64[0] = fma_f64_lane(lo, 0, op1, op2, op3);
            set_ymm128(xs, u->dst, r.lo);
            return 1;
        }

        get_ymm(xs, u->dst, &a);
        get_ymm(xs, u->vvvv, &b);
        load_ymm_width_uop(xs, u, next_rip, &c);
        const ymm_t *p1, *p2, *p3;
        if (hi == 0x90)      { p1 = &a; p2 = &c; p3 = &b; }
        else if (hi == 0xA0) { p1 = &b; p2 = &a; p3 = &c; }
        else                 { p1 = &b; p2 = &c; p3 = &a; }
        int count = (u->flags & UOP_L256) ? 4 : 2;
        for (int k = 0; k < count; k++) {
            r.f64[k] = fma_f64_lane(lo, k, p1->f64[k], p2->f64[k], p3->f64[k]);
        }
        write_ymm_uop(xs, u, u->dst, &r);
        return 1;
    }
}

/* ==================== AVX2 Map 2 & Map 3 ==================== */
static int uop_vpsllvd(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    ymm_t a, b, r;
    get_ymm(xs, u->vvvv, &a);
    load_ymm_width_uop(xs, u, next_rip, &b);
    int n = (u->flags & UOP_L256) ? 8 : 4;
    for (int k = 0; k < n; k++) {
        uint32_t cnt = b.u32[k];
        r.u32[k] = (cnt >= 32) ? 0 : (a.u32[k] << cnt);
    }
    write_ymm_uop(xs, u, u->dst, &r);
    return 1;
}

static int uop_avx2_map2(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    uint8_t op = u->opcode;
    int L = (u->flags & UOP_L256) != 0;
    int W = (u->flags & UOP_W64) != 0;
    ymm_t a, b, r;

    /* Broadcasts */
    if (op == 0x18 || op == 0x58) {
        int32_t s;
        if (u->flags & UOP_MOD3) { __m128i x = get_xmm_lo(xs->ctx, u->rm_ext); s = _mm_cvtsi128_si32(x); }
        else { s = *(const int32_t *)calc_ea_uop(xs->ctx, u, next_rip); }
        r.lo = _mm_set1_epi32(s);
        if (L) { r.hi = r.lo; return set_ymm256(xs, u->dst, &r); }
        set_ymm128(xs, u->dst, r.lo);
        return 1;
    }
    if (op == 0x19 || op == 0x59) {
        long long s;
        if (u->flags & UOP_MOD3) { __m128i x = get_xmm_lo(xs->ctx, u->rm_ext); s = _mm_cvtsi128_si64(x); }
        else { s = *(const long long *)calc_ea_uop(xs->ctx, u, next_rip); }
        r.lo = _mm_set1_epi64x(s);
        if (L) { r.hi = r.lo; return set_ymm256(xs, u->dst, &r); }
        set_ymm128(xs, u->dst, r.lo);
        return 1;
    }
    if (op == 0x78) {
        char s;
        if (u->flags & UOP_MOD3) { __m128i x = get_xmm_lo(xs->ctx, u->rm_ext); s = (char)_mm_cvtsi128_si32(x); }
        else { s = *(const char *)calc_ea_uop(xs->ctx, u, next_rip); }
        r.lo = _mm_set1_epi8(s);
        if (L) { r.hi = r.lo; return set_ymm256(xs, u->dst, &r); }
        set_ymm128(xs, u->dst, r.lo);
        return 1;
    }
    if (op == 0x79) {
        short s;
        if (u->flags & UOP_MOD3) { __m128i x = get_xmm_lo(xs->ctx, u->rm_ext); s = (short)_mm_cvtsi128_si32(x); }
        else { s = *(const short *)calc_ea_uop(xs->ctx, u, next_rip); }
        r.lo = _mm_set1_epi16(s);
        if (L) { r.hi = r.lo; return set_ymm256(xs, u->dst, &r); }
        set_ymm128(xs, u->dst, r.lo);
        return 1;
    }
    if (op == 0x5A) {
        r.lo = _mm_loadu_si128((const __m128i *)calc_ea_uop(xs->ctx, u, next_rip));
        r.hi = r.lo;
        return set_ymm256(xs, u->dst, &r);
    }

    /* Variable shifts (45, 46, 47) */
    if (op == 0x45 || op == 0x46 || op == 0x47) {
        get_ymm(xs, u->vvvv, &a);
        load_ymm_width_uop(xs, u, next_rip, &b);
        if (!W) {
            int n = L ? 8 : 4;
            for (int k = 0; k < n; k++) {
                uint32_t cnt = b.u32[k];
                if (op == 0x45)      r.u32[k] = (cnt >= 32) ? 0 : (a.u32[k] >> cnt);
                else if (op == 0x46) r.i32[k] = (cnt >= 31) ? (a.i32[k] >> 31) : (a.i32[k] >> cnt);
                else                 r.u32[k] = (cnt >= 32) ? 0 : (a.u32[k] << cnt);
            }
        } else {
            int n = L ? 4 : 2;
            for (int k = 0; k < n; k++) {
                uint64_t cnt = b.u64[k];
                if (op == 0x45) r.u64[k] = (cnt >= 64) ? 0 : (a.u64[k] >> cnt);
                else            r.u64[k] = (cnt >= 64) ? 0 : (a.u64[k] << cnt);
            }
        }
        write_ymm_uop(xs, u, u->dst, &r);
        return 1;
    }

    /* Cross-lane permutes: VPERMPS (16), VPERMD (36) */
    if (op == 0x16 || op == 0x36) {
        get_ymm(xs, u->vvvv, &a);
        load_ymm256_uop(xs, u, next_rip, &b);
        for (int k = 0; k < 8; k++) r.u32[k] = b.u32[a.u32[k] & 7];
        return set_ymm256(xs, u->dst, &r);
    }

    /* Masked load/store: VPMASKMOVD/Q (8C load, 8E store) */
    if (op == 0x8C || op == 0x8E) {
        uintptr_t ea = calc_ea_uop(xs->ctx, u, next_rip);
        ymm_t maskv;
        get_ymm(xs, u->vvvv, &maskv);
        int n = W ? (L ? 4 : 2) : (L ? 8 : 4);
        if (op == 0x8C) {
            r.lo = _mm_setzero_si128();
            r.hi = _mm_setzero_si128();
            if (!W) {
                for (int k = 0; k < n; k++)
                    if (maskv.i32[k] < 0) memcpy(&r.u32[k], (const void *)(ea + (size_t)k * 4), 4);
            } else {
                for (int k = 0; k < n; k++)
                    if (maskv.i64[k] < 0) memcpy(&r.u64[k], (const void *)(ea + (size_t)k * 8), 8);
            }
            write_ymm_uop(xs, u, u->dst, &r);
        } else {
            ymm_t datav;
            get_ymm(xs, u->dst, &datav);
            if (!W) {
                for (int k = 0; k < n; k++)
                    if (maskv.i32[k] < 0) memcpy((void *)(ea + (size_t)k * 4), &datav.u32[k], 4);
            } else {
                for (int k = 0; k < n; k++)
                    if (maskv.i64[k] < 0) memcpy((void *)(ea + (size_t)k * 8), &datav.u64[k], 8);
            }
        }
        return 1;
    }

    /* Gather instructions: 90..93 */
    if (op >= 0x90 && op <= 0x93) {
        /* Intel SDM: overlapping dst, mask (vvvv), or index raises #UD */
        if (u->dst == u->vvvv || u->dst == u->index_ext || u->vvvv == u->index_ext)
            return 0;

        int idx_q = (op == 0x91 || op == 0x93);
        int elem_q = W;
        int scale = 1 << u->sib_scale;
        const uint64_t *gprs = (const uint64_t *)&xs->ctx->Rax;
        uintptr_t base = ((u->flags & UOP_NOBASE) ? 0 : (uintptr_t)gprs[u->base_ext]) + (uintptr_t)(int64_t)u->disp;
        uintptr_t seg_off = (u->flags & UOP_SEG_GS) ? (uintptr_t)__readgsqword(0x30) : 0;

        ymm_t dreg, mreg, vidx;
        get_ymm(xs, u->dst, &dreg);
        get_ymm(xs, u->vvvv, &mreg);
        get_ymm(xs, u->index_ext, &vidx);

        int n_elems = (!idx_q && !elem_q) ? (L ? 8 : 4) : (L ? 4 : 2);

        if (!elem_q) {
            for (int k = 0; k < n_elems; k++) {
                if (mreg.i32[k] < 0) {
                    int64_t off = idx_q ? (vidx.i64[k] * scale) : ((int64_t)vidx.i32[k] * scale);
                    uintptr_t ea = base + (uintptr_t)off;
                    if (u->flags & UOP_HAS67) ea &= 0xFFFFFFFFULL;
                    ea += seg_off;
                    memcpy(&dreg.u32[k], (const void *)ea, 4);
                }
            }
            if (idx_q) {
                for (int k = n_elems; k < 4; k++) dreg.u32[k] = 0;
            }
        } else {
            for (int k = 0; k < n_elems; k++) {
                if (mreg.i64[k] < 0) {
                    int64_t off = idx_q ? (vidx.i64[k] * scale) : ((int64_t)vidx.i32[k] * scale);
                    uintptr_t ea = base + (uintptr_t)off;
                    if (u->flags & UOP_HAS67) ea &= 0xFFFFFFFFULL;
                    ea += seg_off;
                    memcpy(&dreg.u64[k], (const void *)ea, 8);
                }
            }
        }

        /* Intel SDM: mask register is unconditionally zeroed upon gather completion */
        ymm_t zero_y = { .lo = _mm_setzero_si128(), .hi = _mm_setzero_si128() };
        if (idx_q && !elem_q) {
            set_ymm128(xs, u->dst, dreg.lo);
            set_ymm128(xs, u->vvvv, zero_y.lo);
        } else {
            write_ymm_uop(xs, u, u->dst, &dreg);
            write_ymm_uop(xs, u, u->vvvv, &zero_y);
        }
        return 1;
    }

    /* Sign/zero extend (20..25, 30..35, L=1) */
    if ((op >= 0x20 && op <= 0x25) || (op >= 0x30 && op <= 0x35)) {
        size_t sz = 16;
        uint8_t base_op = op & 0x0F;
        if (base_op == 0x01 || base_op == 0x04) sz = 8;
        else if (base_op == 0x02) sz = 4;

        uint8_t raw[16] = {0};
        if (u->flags & UOP_MOD3) {
            __m128i x = get_xmm_lo(xs->ctx, u->rm_ext);
            _mm_storeu_si128((__m128i *)raw, x);
        } else {
            memcpy(raw, (const void *)calc_ea_uop(xs->ctx, u, next_rip), sz);
        }
        __m128i lo = _mm_setzero_si128();
        __m128i hi = _mm_setzero_si128();
        memcpy(&lo, raw, sz / 2);
        memcpy(&hi, raw + sz / 2, sz / 2);
        switch (op) {
        case 0x20: r.lo = _mm_cvtepi8_epi16(lo);  r.hi = _mm_cvtepi8_epi16(hi);  break;
        case 0x21: r.lo = _mm_cvtepi8_epi32(lo);  r.hi = _mm_cvtepi8_epi32(hi);  break;
        case 0x22: r.lo = _mm_cvtepi8_epi64(lo);  r.hi = _mm_cvtepi8_epi64(hi);  break;
        case 0x23: r.lo = _mm_cvtepi16_epi32(lo); r.hi = _mm_cvtepi16_epi32(hi); break;
        case 0x24: r.lo = _mm_cvtepi16_epi64(lo); r.hi = _mm_cvtepi16_epi64(hi); break;
        case 0x25: r.lo = _mm_cvtepi32_epi64(lo); r.hi = _mm_cvtepi32_epi64(hi); break;
        case 0x30: r.lo = _mm_cvtepu8_epi16(lo);  r.hi = _mm_cvtepu8_epi16(hi);  break;
        case 0x31: r.lo = _mm_cvtepu8_epi32(lo);  r.hi = _mm_cvtepu8_epi32(hi);  break;
        case 0x32: r.lo = _mm_cvtepu8_epi64(lo);  r.hi = _mm_cvtepu8_epi64(hi);  break;
        case 0x33: r.lo = _mm_cvtepu16_epi32(lo); r.hi = _mm_cvtepu16_epi32(hi); break;
        case 0x34: r.lo = _mm_cvtepu16_epi64(lo); r.hi = _mm_cvtepu16_epi64(hi); break;
        default:   r.lo = _mm_cvtepu32_epi64(lo); r.hi = _mm_cvtepu32_epi64(hi); break;
        }
        return set_ymm256(xs, u->dst, &r);
    }

    if (op == 0x2A) { /* VMOVNTDQA */
        const __m128i *p = (const __m128i *)calc_ea_uop(xs->ctx, u, next_rip);
        r.lo = _mm_loadu_si128(p);
        r.hi = _mm_loadu_si128(p + 1);
        return set_ymm256(xs, u->dst, &r);
    }

    if (op == 0x1C || op == 0x1D || op == 0x1E) {
        load_ymm256_uop(xs, u, next_rip, &b);
        if (op == 0x1C)      { r.lo = _mm_abs_epi8(b.lo);  r.hi = _mm_abs_epi8(b.hi); }
        else if (op == 0x1D) { r.lo = _mm_abs_epi16(b.lo); r.hi = _mm_abs_epi16(b.hi); }
        else                 { r.lo = _mm_abs_epi32(b.lo); r.hi = _mm_abs_epi32(b.hi); }
        return set_ymm256(xs, u->dst, &r);
    }

    get_ymm(xs, u->vvvv, &a);
    load_ymm256_uop(xs, u, next_rip, &b);
    switch (op) {
    case 0x00: r.lo = _mm_shuffle_epi8(a.lo, b.lo);  r.hi = _mm_shuffle_epi8(a.hi, b.hi);  break;
    case 0x01: r.lo = _mm_hadd_epi16(a.lo, b.lo);    r.hi = _mm_hadd_epi16(a.hi, b.hi);    break;
    case 0x02: r.lo = _mm_hadd_epi32(a.lo, b.lo);    r.hi = _mm_hadd_epi32(a.hi, b.hi);    break;
    case 0x03: r.lo = _mm_hadds_epi16(a.lo, b.lo);   r.hi = _mm_hadds_epi16(a.hi, b.hi);   break;
    case 0x04: r.lo = _mm_maddubs_epi16(a.lo, b.lo); r.hi = _mm_maddubs_epi16(a.hi, b.hi); break;
    case 0x05: r.lo = _mm_hsub_epi16(a.lo, b.lo);    r.hi = _mm_hsub_epi16(a.hi, b.hi);    break;
    case 0x06: r.lo = _mm_hsub_epi32(a.lo, b.lo);    r.hi = _mm_hsub_epi32(a.hi, b.hi);    break;
    case 0x07: r.lo = _mm_hsubs_epi16(a.lo, b.lo);   r.hi = _mm_hsubs_epi16(a.hi, b.hi);   break;
    case 0x08: r.lo = _mm_sign_epi8(a.lo, b.lo);     r.hi = _mm_sign_epi8(a.hi, b.hi);     break;
    case 0x09: r.lo = _mm_sign_epi16(a.lo, b.lo);    r.hi = _mm_sign_epi16(a.hi, b.hi);    break;
    case 0x0A: r.lo = _mm_sign_epi32(a.lo, b.lo);    r.hi = _mm_sign_epi32(a.hi, b.hi);    break;
    case 0x0B: r.lo = _mm_mulhrs_epi16(a.lo, b.lo);  r.hi = _mm_mulhrs_epi16(a.hi, b.hi);  break;
    case 0x28: r.lo = _mm_mul_epi32(a.lo, b.lo);     r.hi = _mm_mul_epi32(a.hi, b.hi);     break;
    case 0x29: r.lo = _mm_cmpeq_epi64(a.lo, b.lo);   r.hi = _mm_cmpeq_epi64(a.hi, b.hi);   break;
    case 0x2B: r.lo = _mm_packus_epi32(a.lo, b.lo);  r.hi = _mm_packus_epi32(a.hi, b.hi);  break;
    case 0x37: r.lo = _mm_cmpgt_epi64(a.lo, b.lo);   r.hi = _mm_cmpgt_epi64(a.hi, b.hi);   break;
    case 0x38: r.lo = _mm_min_epi8(a.lo, b.lo);      r.hi = _mm_min_epi8(a.hi, b.hi);      break;
    case 0x39: r.lo = _mm_min_epi32(a.lo, b.lo);     r.hi = _mm_min_epi32(a.hi, b.hi);     break;
    case 0x3A: r.lo = _mm_min_epu16(a.lo, b.lo);     r.hi = _mm_min_epu16(a.hi, b.hi);     break;
    case 0x3B: r.lo = _mm_min_epu32(a.lo, b.lo);     r.hi = _mm_min_epu32(a.hi, b.hi);     break;
    case 0x3C: r.lo = _mm_max_epi8(a.lo, b.lo);      r.hi = _mm_max_epi8(a.hi, b.hi);      break;
    case 0x3D: r.lo = _mm_max_epi32(a.lo, b.lo);     r.hi = _mm_max_epi32(a.hi, b.hi);     break;
    case 0x3E: r.lo = _mm_max_epu16(a.lo, b.lo);     r.hi = _mm_max_epu16(a.hi, b.hi);     break;
    case 0x3F: r.lo = _mm_max_epu32(a.lo, b.lo);     r.hi = _mm_max_epu32(a.hi, b.hi);     break;
    case 0x40: r.lo = _mm_mullo_epi32(a.lo, b.lo);   r.hi = _mm_mullo_epi32(a.hi, b.hi);   break;
    default: return 0;
    }
    return set_ymm256(xs, u->dst, &r);
}

static int uop_avx2_map3(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    uint8_t op = u->opcode;
    uint8_t imm = u->imm8;
    ymm_t a, b, c, r;

    switch (op) {
    case 0x00: /* VPERMQ */
    case 0x01: /* VPERMPD */
        load_ymm256_uop(xs, u, next_rip, &b);
        r.u64[0] = b.u64[imm & 3];
        r.u64[1] = b.u64[(imm >> 2) & 3];
        r.u64[2] = b.u64[(imm >> 4) & 3];
        r.u64[3] = b.u64[(imm >> 6) & 3];
        return set_ymm256(xs, u->dst, &r);

    case 0x02:
        return uop_vpblendd(xs, u, next_rip);

    case 0x0E: /* VPBLENDW */
        get_ymm(xs, u->vvvv, &a);
        load_ymm256_uop(xs, u, next_rip, &b);
        {
            __m128i m = blendw_mask(imm);
            r.lo = _mm_blendv_epi8(a.lo, b.lo, m);
            r.hi = _mm_blendv_epi8(a.hi, b.hi, m);
        }
        return set_ymm256(xs, u->dst, &r);

    case 0x0F: /* VPALIGNR */
        get_ymm(xs, u->vvvv, &a);
        load_ymm256_uop(xs, u, next_rip, &b);
        r.lo = alignr_fast(a.lo, b.lo, imm);
        r.hi = alignr_fast(a.hi, b.hi, imm);
        return set_ymm256(xs, u->dst, &r);

    case 0x38: /* VINSERTI128 */
        get_ymm(xs, u->vvvv, &a);
        b.lo = (u->flags & UOP_MOD3) ? get_xmm_lo(xs->ctx, u->rm_ext)
                                     : _mm_loadu_si128((const __m128i *)calc_ea_uop(xs->ctx, u, next_rip));
        r = a;
        if (imm & 1) r.hi = b.lo;
        else r.lo = b.lo;
        return set_ymm256(xs, u->dst, &r);

    case 0x39: /* VEXTRACTI128 */
        get_ymm(xs, u->dst, &a);
        {
            __m128i lane = (imm & 1) ? a.hi : a.lo;
            if (u->flags & UOP_MOD3) set_ymm128(xs, u->rm_ext, lane);
            else _mm_storeu_si128((__m128i *)calc_ea_uop(xs->ctx, u, next_rip), lane);
        }
        return 1;

    case 0x42: /* VMPSADBW */
        get_ymm(xs, u->vvvv, &a);
        load_ymm256_uop(xs, u, next_rip, &b);
        r.lo = mpsadbw_dyn(a.lo, b.lo, imm & 0x07);
        r.hi = mpsadbw_dyn(a.hi, b.hi, (imm >> 3) & 0x07);
        return set_ymm256(xs, u->dst, &r);

    case 0x46: /* VPERM2I128 */
        get_ymm(xs, u->vvvv, &a);
        load_ymm256_uop(xs, u, next_rip, &b);
        {
            __m128i lanes[4] = { a.lo, a.hi, b.lo, b.hi };
            r.lo = (imm & 0x08) ? _mm_setzero_si128() : lanes[imm & 3];
            r.hi = (imm & 0x80) ? _mm_setzero_si128() : lanes[(imm >> 4) & 3];
        }
        return set_ymm256(xs, u->dst, &r);

    case 0x4C: /* VPBLENDVB */
        get_ymm(xs, u->vvvv, &a);
        load_ymm256_uop(xs, u, next_rip, &b);
        get_ymm(xs, (imm >> 4) & 0x0F, &c);
        r.lo = _mm_blendv_epi8(a.lo, b.lo, c.lo);
        r.hi = _mm_blendv_epi8(a.hi, b.hi, c.hi);
        return set_ymm256(xs, u->dst, &r);

    default:
        return 0;
    }
}

/* ==================== BMI1 / BMI2 / MOVBE (Zero XState Overhead!) ==================== */
static inline void update_flags_logic(PCONTEXT ctx, uint64_t res, int is64, int cf) {
    DWORD ef = ctx->EFlags & ~(EFLAG_CF | EFLAG_OF | EFLAG_SF | EFLAG_ZF);
    if (cf) ef |= EFLAG_CF;
    if (is64) {
        if (res == 0) ef |= EFLAG_ZF;
        if ((int64_t)res < 0) ef |= EFLAG_SF;
    } else {
        uint32_t r32 = (uint32_t)res;
        if (r32 == 0) ef |= EFLAG_ZF;
        if ((int32_t)r32 < 0) ef |= EFLAG_SF;
    }
    ctx->EFlags = ef;
}

static inline uint64_t load_gpr_or_mem_uop(PCONTEXT ctx, const emu_uop_t *u, uint64_t next_rip, int is64) {
    if (u->flags & UOP_MOD3) return read_gpr(ctx, u->rm_ext, is64);
    uintptr_t ea = calc_ea_uop(ctx, u, next_rip);
    return is64 ? *(const uint64_t *)ea : (uint64_t)(*(const uint32_t *)ea);
}

static int uop_bmi1(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    PCONTEXT ctx = xs->ctx;
    int is64 = (u->flags & UOP_W64) != 0;
    uint64_t src = load_gpr_or_mem_uop(ctx, u, next_rip, is64);
    uint64_t mask = is64 ? ~0ULL : 0xFFFFFFFFULL;

    if (u->opcode == 0xF2) { /* ANDN */
        uint64_t s1 = read_gpr(ctx, u->vvvv, is64);
        uint64_t res = ((~s1) & src) & mask;
        write_gpr(ctx, u->dst, res, is64);
        update_flags_logic(ctx, res, is64, 0);
        return 1;
    }
    if (u->opcode == 0xF3) {
        uint64_t res;
        int cf;
        if (u->reg_raw == 1)      { res = (src - 1) & src; cf = (src == 0); }
        else if (u->reg_raw == 2) { res = (src - 1) ^ src; cf = (src == 0); }
        else                      { res = ((0ULL - src) & src); cf = (src != 0); }
        res &= mask;
        write_gpr(ctx, u->vvvv, res, is64);
        update_flags_logic(ctx, res, is64, cf);
        if (u->reg_raw == 2) ctx->EFlags &= ~EFLAG_ZF;
        return 1;
    }
    if (u->opcode == 0xF7) { /* BEXTR */
        uint64_t ctrl = read_gpr(ctx, u->vvvv, is64);
        unsigned start = (unsigned)(ctrl & 0xFF);
        unsigned len   = (unsigned)((ctrl >> 8) & 0xFF);
        unsigned width = is64 ? 64u : 32u;
        uint64_t res = 0;
        if (start < width && len > 0) {
            uint64_t shifted = src >> start;
            res = (len >= width) ? shifted : (shifted & ((1ULL << len) - 1));
        }
        res &= mask;
        write_gpr(ctx, u->dst, res, is64);
        update_flags_logic(ctx, res, is64, 0);
        return 1;
    }
    return 0;
}

static inline uint64_t pdep_u64(uint64_t src, uint64_t mask) {
    uint64_t res = 0, sbit = 1;
    for (uint64_t m = mask; m; m &= m - 1) {
        if (src & sbit) res |= (m & (0ULL - m));
        sbit <<= 1;
    }
    return res;
}

static inline uint64_t pext_u64(uint64_t src, uint64_t mask) {
    uint64_t res = 0, dbit = 1;
    for (uint64_t m = mask; m; m &= m - 1) {
        if (src & (m & (0ULL - m))) res |= dbit;
        dbit <<= 1;
    }
    return res;
}

static int uop_rorx(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    PCONTEXT ctx = xs->ctx;
    int is64 = (u->flags & UOP_W64) != 0;
    unsigned width = is64 ? 64u : 32u;
    uint64_t src = load_gpr_or_mem_uop(ctx, u, next_rip, is64);
    unsigned cnt = (unsigned)(u->imm8 & (width - 1));
    uint64_t res = cnt ? ((src >> cnt) | (src << (width - cnt))) : src;
    write_gpr(ctx, u->dst, res, is64);
    return 1;
}

static int uop_shiftx(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    PCONTEXT ctx = xs->ctx;
    int is64 = (u->flags & UOP_W64) != 0;
    unsigned width = is64 ? 64u : 32u;
    uint64_t src = load_gpr_or_mem_uop(ctx, u, next_rip, is64);
    unsigned cnt = (unsigned)(read_gpr(ctx, u->vvvv, is64) & (width - 1));
    uint64_t res;
    if (u->pp == 1)      res = src << cnt;
    else if (u->pp == 3) res = src >> cnt;
    else                 res = is64 ? (uint64_t)((int64_t)src >> cnt) : (uint32_t)((int32_t)src >> cnt);
    write_gpr(ctx, u->dst, res, is64);
    return 1;
}

static int uop_bmi2(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    PCONTEXT ctx = xs->ctx;
    int is64 = (u->flags & UOP_W64) != 0;
    unsigned width = is64 ? 64u : 32u;
    uint64_t wmask = is64 ? ~0ULL : 0xFFFFFFFFULL;
    uint64_t src = load_gpr_or_mem_uop(ctx, u, next_rip, is64);
    uint64_t sv = read_gpr(ctx, u->vvvv, is64);

    if (u->opcode == 0xF5) {
        if (u->pp == 0) { /* BZHI */
            unsigned idx = (unsigned)(sv & 0xFF);
            int cf = (idx > width - 1);
            uint64_t res = ((idx >= width) ? src : (src & ((1ULL << idx) - 1))) & wmask;
            write_gpr(ctx, u->dst, res, is64);
            update_flags_logic(ctx, res, is64, cf);
            return 1;
        }
        if (u->pp == 2) { write_gpr(ctx, u->dst, pext_u64(sv, src), is64); return 1; }
        if (u->pp == 3) { write_gpr(ctx, u->dst, pdep_u64(sv, src), is64); return 1; }
    }
    if (u->opcode == 0xF6 && u->pp == 3) { /* MULX */
        uint64_t s1 = read_gpr(ctx, 2 /* RDX */, is64);
        uint64_t lo, hi;
        if (is64) {
            unsigned __int128 prod = (unsigned __int128)s1 * (unsigned __int128)src;
            lo = (uint64_t)prod;
            hi = (uint64_t)(prod >> 64);
        } else {
            uint64_t prod = (uint64_t)(uint32_t)s1 * (uint64_t)(uint32_t)src;
            lo = (uint32_t)prod;
            hi = (uint32_t)(prod >> 32);
        }
        write_gpr(ctx, u->vvvv, lo, is64);
        write_gpr(ctx, u->dst, hi, is64);
        return 1;
    }
    return 0;
}

static int uop_movbe(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    PCONTEXT ctx = xs->ctx;
    uintptr_t ea = calc_ea_uop(ctx, u, next_rip);
    int reg = u->dst;
    if (u->opcode == 0xF0) {
        if (u->flags & UOP_W64) {
            write_gpr(ctx, reg, __builtin_bswap64(*(const uint64_t *)ea), 1);
        } else if (u->flags & UOP_HAS66) {
            uint64_t *p = gpr_ptr(ctx, reg);
            *p = (*p & ~0xFFFFULL) | __builtin_bswap16(*(const uint16_t *)ea);
        } else {
            write_gpr(ctx, reg, __builtin_bswap32(*(const uint32_t *)ea), 0);
        }
    } else {
        if (u->flags & UOP_W64) {
            *(uint64_t *)ea = __builtin_bswap64(read_gpr(ctx, reg, 1));
        } else if (u->flags & UOP_HAS66) {
            *(uint16_t *)ea = __builtin_bswap16((uint16_t)*gpr_ptr(ctx, reg));
        } else {
            *(uint32_t *)ea = __builtin_bswap32((uint32_t)read_gpr(ctx, reg, 0));
        }
    }
    return 1;
}

static int uop_bridge_vmov_load(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    ymm_t b;
    load_ymm_width_uop(xs, u, next_rip, &b);
    write_ymm_uop(xs, u, u->dst, &b);
    return 1;
}

static int uop_bridge_vmov_store(xstate_sess_t *xs, const emu_uop_t *u, uint64_t next_rip) {
    ymm_t a;
    get_ymm(xs, u->dst, &a);
    if (u->flags & UOP_MOD3) {
        write_ymm_uop(xs, u, u->rm_ext, &a);
    } else {
        __m128i *p = (__m128i *)calc_ea_uop(xs->ctx, u, next_rip);
        _mm_storeu_si128(p, a.lo);
        if (u->flags & UOP_L256) _mm_storeu_si128(p + 1, a.hi);
    }
    return 1;
}

/* ==================== UOP Compilation & Fast Dispatch ==================== */
static emu_uop_fn select_chain_bridge(const x86_insn_t *i) {
    /* Bridge unaligned VEX moves (vmovdqu, vmovups, vmovupd) and reg-reg aligned moves
     * inside active basic-block chains so interleaved loads/stores don't force kernel transitions. */
    if (!i->is_vex || i->vex_map != 1) return NULL;
    uint8_t op = i->opcode, pp = i->vex_pp;
    int is_reg = (i->has_modrm && i->mod == 3);
    if ((op == 0x6F && (pp == 2 || (pp == 1 && is_reg))) ||
        (op == 0x10 && (pp == 0 || pp == 1)) ||
        (op == 0x28 && (pp == 0 || pp == 1) && is_reg)) {
        return uop_bridge_vmov_load;
    }
    if ((op == 0x7F && (pp == 2 || (pp == 1 && is_reg))) ||
        (op == 0x11 && (pp == 0 || pp == 1)) ||
        (op == 0x29 && (pp == 0 || pp == 1) && is_reg)) {
        return uop_bridge_vmov_store;
    }
    return NULL;
}

static emu_uop_fn select_handler(const x86_insn_t *i, x86_isa_cat_t cat) {
    switch (cat) {
    case ISA_MOVBE: return uop_movbe;
    case ISA_BMI1:  return uop_bmi1;
    case ISA_BMI2:
        if (i->vex_map == 3 && i->opcode == 0xF0) return uop_rorx;
        if (i->vex_map == 2 && i->opcode == 0xF7) return uop_shiftx;
        return uop_bmi2;
    case ISA_FMA3:  return uop_fma3;
    case ISA_AVX2:
        if (i->vex_map == 1) {
            if (i->vex_pp == 1) {
                switch (i->opcode) {
                case 0xFE: return uop_vpaddd;
                case 0xFA: return uop_vpsubd;
                case 0xEF: return uop_vpxor;
                case 0xDB: return uop_vpand;
                case 0xEB: return uop_vpor;
                case 0x70: return uop_vpshufd;
                case 0xD7: return uop_vpmovmskb;
                default: break;
                }
            }
            return uop_avx2_map1;
        }
        if (i->vex_map == 2) {
            if (i->opcode == 0x47 && !i->vex_w) return uop_vpsllvd;
            return uop_avx2_map2;
        }
        if (i->vex_map == 3) {
            if (i->opcode == 0x02) return uop_vpblendd;
            return uop_avx2_map3;
        }
        return NULL;
    default:
        return NULL;
    }
}

static void build_uop(uintptr_t rip, const uint8_t *code, const x86_insn_t *i, x86_isa_cat_t cat, emu_uop_t *u) {
    u->rip = rip;
    u->handler = (cat == ISA_BASE) ? select_chain_bridge(i) : select_handler(i, cat);
    u->len = i->len;
    if (i->len >= 4) {
        memcpy(&u->head32, code, 4);
        memcpy(&u->tail32, code + i->len - 4, 4);
    } else {
        u->head32 = code[0];
        u->tail32 = code[i->len - 1];
    }
    u->disp = (int32_t)i->disp;
    u->opcode = i->opcode;
    u->pp = i->vex_pp;
    u->reg_raw = i->reg;
    u->dst = (uint8_t)x86_reg_ext(i);
    u->vvvv = i->vex_vvvv;
    u->rm_ext = (uint8_t)x86_rm_ext(i);
    u->base_ext = (uint8_t)x86_base_ext(i);
    u->index_ext = (uint8_t)x86_index_ext(i);
    u->sib_scale = i->sib_scale;
    u->imm8 = (uint8_t)i->imm;
    u->cat = (uint8_t)cat;
    u->jit_done = (i->len < 5 && cat != ISA_AVX2) ? 2 : 0;

    uint16_t f = 0;
    if (i->mod == 3) f |= UOP_MOD3;
    else if (i->mod == 0 && i->rm == 5) f |= UOP_RIPREL;
    else if (i->rm == 4 && i->has_sib) {
        f |= UOP_SIB;
        if (i->mod == 0 && i->sib_base == 5) f |= UOP_NOBASE;
        if (u->index_ext == 4) f |= UOP_NOINDEX;
    }
    if (i->is_vex) {
        if (i->vex_l) f |= UOP_L256;
        if (i->vex_w) f |= UOP_W64;
    } else {
        if (i->rex_w) f |= UOP_W64;
        if (i->has_66) f |= UOP_HAS66;
    }
    if (i->has_67) f |= UOP_HAS67;
    if (i->seg_prefix == 0x65) f |= UOP_SEG_GS;
    u->flags = f;
}

static inline int sig_matches(const uint8_t *code, const emu_uop_t *u) {
    if (__builtin_expect(u->len >= 4, 1)) {
        uint32_t h, t;
        memcpy(&h, code, 4);
        memcpy(&t, code + u->len - 4, 4);
        return (h == u->head32) & (t == u->tail32);
    }
    return code[0] == (uint8_t)u->head32 && code[u->len - 1] == (uint8_t)u->tail32;
}

static inline emu_uop_t *lookup_or_decode(emu_tls_t *tls, uintptr_t rip, emu_uop_t *stack_uop) {
    const uint8_t *code = (const uint8_t *)rip;
    if (__builtin_expect(tls != NULL, 1)) {
        size_t idx = ((rip >> 1) ^ (rip >> 13)) & EMU_ICACHE_MASK;
        emu_uop_t *u = &tls->icache[idx];
        if (__builtin_expect(u->rip == rip && sig_matches(code, u), 1)) {
            return u;
        }
        /* Copy locally + seqlock verify first byte didn't change mid-read during live JIT patching */
        uint8_t local[15];
        uint8_t b0 = *(const volatile uint8_t *)code;
        if (b0 == 0xCC || b0 == 0xE9) return NULL;
        size_t max_copy = ((rip & 0xFFFULL) <= (4096ULL - 15ULL)) ? 15 : (size_t)(4096ULL - (rip & 0xFFFULL));
        if (max_copy < 15) max_copy = 15; /* fault site or chain-checked page is mapped */
        memcpy(local, code, max_copy);
        MemoryBarrier();
        if (*(const volatile uint8_t *)code != b0) return NULL;

        x86_insn_t insn;
        int len = x86_decode(local, max_copy, &insn);
        if (len <= 0) return NULL;
        x86_isa_cat_t cat = x86_classify(&insn);
        build_uop(rip, local, &insn, cat, u);
        return u;
    }

    uint8_t local[15];
    uint8_t b0 = *(const volatile uint8_t *)code;
    if (b0 == 0xCC || b0 == 0xE9) return NULL;
    memcpy(local, code, 15);
    MemoryBarrier();
    if (*(const volatile uint8_t *)code != b0) return NULL;

    x86_insn_t insn;
    if (x86_decode(local, 15, &insn) <= 0) return NULL;
    build_uop(rip, local, &insn, x86_classify(&insn), stack_uop);
    return stack_uop;
}

/* Check if promoting `rip` to an E9 jump would split an active chain right before a 4-byte un-JIT-able AVX2 op */
static int next_has_unpatchable_4byte_avx2(uintptr_t next_rip) {
    uintptr_t cur = next_rip;
    for (int k = 0; k < 4; k++) {
        if ((cur & 0xFFFULL) > (4096ULL - 15ULL)) return 0;
        uint8_t b0 = *(const uint8_t *)cur;
        if (b0 != 0xC5 && b0 != 0xC4) return 0;
        x86_insn_t ni;
        int len = x86_decode((const uint8_t *)cur, 15, &ni);
        if (len <= 0) return 0;
        x86_isa_cat_t nc = x86_classify(&ni);
        if (nc != ISA_BASE && len < 5) return 1;
        if (nc == ISA_BASE && !select_chain_bridge(&ni)) return 0;
        cur += (uintptr_t)len;
    }
    return 0;
}

static inline void maybe_promote_uop(emu_uop_t *u, uintptr_t rip, int inside_chain) {
    if (inside_chain || __builtin_expect(u->jit_done >= 2, 1)) return;
    u->jit_done++;
    if (u->len < 5 || next_has_unpatchable_4byte_avx2(rip + u->len)) {
        u->jit_done = 2;
        return;
    }
    uint8_t local[15];
    uint8_t b0 = *(const volatile uint8_t *)rip;
    if (b0 == 0xCC || b0 == 0xE9) { u->jit_done = 2; return; }
    memcpy(local, (const void *)rip, u->len);
    MemoryBarrier();
    if (*(const volatile uint8_t *)rip != b0) return;

    x86_insn_t promote_insn;
    if (x86_decode(local, u->len, &promote_insn) > 0) {
        jit_try_promote(rip, &promote_insn, (x86_isa_cat_t)u->cat);
    }
}

int avx2_emu_handle_fault(PCONTEXT ctx) {
    emu_tls_t *tls = get_tls();
    xstate_sess_t xs;
    xstate_init_sess(&xs, ctx);

    uintptr_t rip = (uintptr_t)ctx->Rip;
    emu_uop_t tmp;
    emu_uop_t *u = lookup_or_decode(tls, rip, &tmp);
    if (!u || !u->handler || u->cat == ISA_BASE) {
        if (u && (u->cat == ISA_AVX2 || u->cat == ISA_FMA3 || u->cat == ISA_BMI1 || u->cat == ISA_BMI2 || u->cat == ISA_MOVBE)) {
            InterlockedIncrement64(&g_emu_stats.unsupported_count);
        }
        return 0;
    }

    uint64_t next_rip = rip + u->len;
    if (!u->handler(&xs, u, next_rip)) {
        InterlockedIncrement64(&g_emu_stats.unsupported_count);
        return 0;
    }

    ctx->Rip = next_rip;
    if (tls) tls->counts[u->cat]++;
    else InterlockedIncrement64(&g_emu_stats.avx2_count);

    maybe_promote_uop(u, rip, 0);

    /* Basic-block chaining: execute consecutive back-to-back emulated instructions
     * within the same 4 KB page without returning to the Windows kernel! */
    if (__builtin_expect(!(ctx->EFlags & EFLAG_TF), 1)) {
        for (int step = 0; step < 64; step++) {
            rip = (uintptr_t)ctx->Rip;
            /* Stay strictly >=15 bytes away from end of current 4 KB page so fetch never crosses page */
            if ((rip & 0xFFFULL) > (4096ULL - 15ULL)) break;

            uint8_t b0 = *(const uint8_t *)rip;
            /* Quick 1-byte filter: stop immediately on ordinary x86-64 ALU/branch opcodes */
            if (b0 != 0xC5 && b0 != 0xC4 && b0 != 0x0F &&
                b0 != 0x66 && b0 != 0x67 && b0 != 0x65 &&
                (b0 < 0x40 || b0 > 0x4F)) {
                break;
            }

            u = lookup_or_decode(tls, rip, &tmp);
            if (!u || !u->handler) break;

            next_rip = rip + u->len;
            if (!u->handler(&xs, u, next_rip)) break;

            ctx->Rip = next_rip;
            if (tls && u->cat != ISA_BASE) {
                tls->counts[u->cat]++;
                maybe_promote_uop(u, rip, 1);
            }
        }
    }

    return 1;
}

int avx2_emu_execute(PCONTEXT ctx, const x86_insn_t *i) {
    if (!ctx || !i || i->len == 0) return 0;
    x86_isa_cat_t cat = x86_classify(i);
    emu_uop_t u;
    build_uop((uintptr_t)ctx->Rip, (const uint8_t *)(uintptr_t)ctx->Rip, i, cat, &u);
    if (!u.handler) {
        InterlockedIncrement64(&g_emu_stats.unsupported_count);
        return 0;
    }
    xstate_sess_t xs;
    xstate_init_sess(&xs, ctx);
    uint64_t next_rip = ctx->Rip + u.len;
    if (!u.handler(&xs, &u, next_rip)) {
        InterlockedIncrement64(&g_emu_stats.unsupported_count);
        return 0;
    }
    ctx->Rip = next_rip;
    emu_tls_t *tls = get_tls();
    if (tls) tls->counts[cat]++;
    return 1;
}
