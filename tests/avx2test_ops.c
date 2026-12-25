#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

/* Force fresh thread 256-bit AVX2 write with no prior AVX instructions */
__attribute__((noinline))
int test_fresh_thread_avx2(void) {
    uint32_t a[8] = {1,2,3,4,5,6,7,8};
    uint32_t b[8] = {10,20,30,40,50,60,70,80};
    uint32_t c[8] = {0};
    __asm__ volatile (
        "vmovdqu (%1), %%ymm1\n"
        "vmovdqu (%2), %%ymm2\n"
        "vpaddd %%ymm2, %%ymm1, %%ymm0\n"
        "vmovdqu %%ymm0, (%0)\n"
        :
        : "r"(c), "r"(a), "r"(b)
        : "ymm0", "ymm1", "ymm2", "memory"
    );
    for (int i = 0; i < 8; i++) {
        if (c[i] != a[i] + b[i]) return 0;
    }
    return 1;
}

__attribute__((noinline))
int test_vex128_zeroing(void) {
    uint32_t full[8] = {0xAAAAAAAA,0xBBBBBBBB,0xCCCCCCCC,0xDDDDDDDD,0x11111111,0x22222222,0x33333333,0x44444444};
    uint32_t val = 0x12345678;
    uint32_t out[8] = {0};
    __asm__ volatile (
        "vmovdqu (%1), %%ymm0\n"
        "vpbroadcastd (%2), %%xmm0\n"
        "vmovdqu %%ymm0, (%0)\n"
        :
        : "r"(out), "r"(full), "r"(&val)
        : "ymm0", "memory"
    );
    for (int i = 0; i < 4; i++) if (out[i] != val) return 0;
    for (int i = 4; i < 8; i++) if (out[i] != 0) return 0;
    return 1;
}

static volatile int32_t g_a32[8] = {1, -2, 3, -4, 5, -6, 7, -8};
static volatile int32_t g_b32[8] = {10, 20, 30, 40, 50, 60, 70, 80};
static volatile int32_t g_cnt32[8] = {1, 2, 3, 4, 0, 32, 1, 2};
static volatile int32_t g_sra_cnt[8] = {1, 2, 3, 4, 5, 31, 32, 0};
static volatile int32_t g_idx32[8] = {7, 6, 5, 4, 3, 2, 1, 0};
static volatile int32_t g_shift4 = 4;
static volatile uint8_t g_bval = 0x5A;
static volatile float g_fval = 3.5f;
static volatile int8_t g_sb[8] = {-1, -2, 3, 4, -5, 6, -7, 8};
static volatile uint32_t g_uz[4] = {0xFFFFFFFFU, 1, 2, 3};
static volatile int32_t g_neg16 = -16;
static volatile uint64_t g_q64[4] = {0x100, 0x200, 0x400, 0x800};
static volatile uint64_t g_p64[4] = {100, 200, 300, 400};

__attribute__((noinline))
int test_avx2_all(void) {
    __m256i a = _mm256_loadu_si256((const __m256i *)g_a32);
    __m256i b = _mm256_loadu_si256((const __m256i *)g_b32);
    int32_t r[8];

    /* vpaddd */
    _mm256_storeu_si256((__m256i *)r, _mm256_add_epi32(a, b));
    if (r[0] != 11 || r[1] != 18 || r[4] != 55 || r[7] != 72) { printf("  vpaddd\n"); return 0; }

    /* vpsubd, vpmulld */
    _mm256_storeu_si256((__m256i *)r, _mm256_mullo_epi32(a, b));
    if (r[0] != 10 || r[1] != -40 || r[7] != -640) { printf("  vpmulld\n"); return 0; }

    /* vpabsd */
    _mm256_storeu_si256((__m256i *)r, _mm256_abs_epi32(a));
    if (r[1] != 2 || r[7] != 8) { printf("  vpabsd\n"); return 0; }

    /* vpmovmskb */
    __m256i neg = _mm256_cmpgt_epi32(_mm256_setzero_si256(), a);
    int m = _mm256_movemask_epi8(neg);
    if ((uint32_t)m != 0xF0F0F0F0U) { printf("  vpmovmskb: got 0x%X\n", m); return 0; }

    /* vpsllvd variable, vpsravd */
    __m256i cnt = _mm256_loadu_si256((const __m256i *)g_cnt32);
    __m256i vs = _mm256_sllv_epi32(_mm256_set1_epi32(1), cnt);
    _mm256_storeu_si256((__m256i *)r, vs);
    if (r[0] != 2 || r[3] != 16 || r[4] != 1 || r[5] != 0 || r[7] != 4) { printf("  vpsllvd\n"); return 0; }

    __m256i sra = _mm256_srav_epi32(_mm256_set1_epi32(g_neg16), _mm256_loadu_si256((const __m256i *)g_sra_cnt));
    _mm256_storeu_si256((__m256i *)r, sra);
    if (r[0] != -8 || r[3] != -1 || r[5] != -1 || r[6] != -1 || r[7] != -16) { printf("  vpsravd\n"); return 0; }

    /* vpsrlq reg-count (128-bit XMM shift count applied to both lanes) */
    __m256i q = _mm256_loadu_si256((const __m256i *)g_q64);
    __m256i qr = _mm256_srl_epi64(q, _mm_cvtsi32_si128(g_shift4));
    uint64_t qout[4];
    _mm256_storeu_si256((__m256i *)qout, qr);
    if (qout[0] != 0x10 || qout[1] != 0x20 || qout[2] != 0x40 || qout[3] != 0x80) { printf("  vpsrlq\n"); return 0; }

    /* vpermd cross-lane */
    __m256i idx = _mm256_loadu_si256((const __m256i *)g_idx32);
    _mm256_storeu_si256((__m256i *)r, _mm256_permutevar8x32_epi32(b, idx));
    if (r[0] != 80 || r[7] != 10) { printf("  vpermd\n"); return 0; }

    /* vpermq imm */
    _mm256_storeu_si256((__m256i *)qout, _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i *)g_p64), 0x1B));
    if (qout[0] != 400 || qout[1] != 300 || qout[2] != 200 || qout[3] != 100) { printf("  vpermq\n"); return 0; }

    /* vpblendd */
    _mm256_storeu_si256((__m256i *)r, _mm256_blend_epi32(a, b, 0xA5));
    if (r[0] != 10 || r[1] != -2 || r[2] != 30 || r[5] != 60 || r[7] != 80) { printf("  vpblendd\n"); return 0; }

    /* vinserti128 / vextracti128 */
    __m128i hi = _mm_setr_epi32(111, 222, 333, 444);
    __m256i ins = _mm256_inserti128_si256(a, hi, 1);
    __m128i ext = _mm256_extracti128_si256(ins, 1);
    int32_t e[4]; _mm_storeu_si128((__m128i *)e, ext);
    if (e[0] != 111 || e[3] != 444) { printf("  vinserti128/vextracti128\n"); return 0; }

    /* vpmovsxbd / vpmovzxdq */
    _mm256_storeu_si256((__m256i *)r, _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)g_sb)));
    if (r[0] != -1 || r[4] != -5 || r[7] != 8) { printf("  vpmovsxbd\n"); return 0; }

    _mm256_storeu_si256((__m256i *)qout, _mm256_cvtepu32_epi64(_mm_loadu_si128((const __m128i *)g_uz)));
    if (qout[0] != 0xFFFFFFFFULL || qout[3] != 3ULL) { printf("  vpmovzxdq\n"); return 0; }

    /* vpbroadcastb + reg-reg vbroadcastss */
    uint8_t br[32];
    _mm256_storeu_si256((__m256i *)br, _mm256_broadcastb_epi8(_mm_cvtsi32_si128(g_bval)));
    for (int i = 0; i < 32; i++) if (br[i] != 0x5A) { printf("  vpbroadcastb\n"); return 0; }

    float fv = g_fval, fout[8];
    __m256 bss = _mm256_broadcastss_ps(_mm_set_ss(fv));
    _mm256_storeu_ps(fout, bss);
    for (int i = 0; i < 8; i++) if (fout[i] != 3.5f) { printf("  vbroadcastss reg\n"); return 0; }

    /* vperm2i128 with zero bit */
    __m256i p2 = _mm256_permute2x128_si256(a, b, 0x82);
    _mm256_storeu_si256((__m256i *)r, p2);
    if (r[0] != 10 || r[4] != 0 || r[7] != 0) { printf("  vperm2i128\n"); return 0; }

    /* vpalignr */
    __m256i al = _mm256_alignr_epi8(b, a, 4);
    _mm256_storeu_si256((__m256i *)r, al);
    if (r[0] != -2 || r[3] != 10 || r[4] != -6 || r[7] != 50) { printf("  vpalignr\n"); return 0; }

    /* vpshufhw / vpshuflw / vpslldq / vpsrldq / vpblendw */
    __m256i words = _mm256_setr_epi16(1,2,3,4, 10,20,30,40, 5,6,7,8, 50,60,70,80);
    uint16_t wout[16];
    _mm256_storeu_si256((__m256i *)wout, _mm256_shufflehi_epi16(words, 0x1B));
    if (wout[0] != 1 || wout[4] != 40 || wout[7] != 10 || wout[12] != 80 || wout[15] != 50) { printf("  vpshufhw\n"); return 0; }
    _mm256_storeu_si256((__m256i *)wout, _mm256_shufflelo_epi16(words, 0x1B));
    if (wout[0] != 4 || wout[3] != 1 || wout[4] != 10 || wout[8] != 8 || wout[11] != 5) { printf("  vpshuflw\n"); return 0; }

    _mm256_storeu_si256((__m256i *)r, _mm256_bslli_epi128(b, 4));
    if (r[0] != 0 || r[1] != 10 || r[3] != 30 || r[4] != 0 || r[5] != 50 || r[7] != 70) { printf("  vpslldq\n"); return 0; }
    _mm256_storeu_si256((__m256i *)r, _mm256_bsrli_epi128(b, 4));
    if (r[0] != 20 || r[2] != 40 || r[3] != 0 || r[4] != 60 || r[6] != 80 || r[7] != 0) { printf("  vpsrldq\n"); return 0; }

    _mm256_storeu_si256((__m256i *)wout, _mm256_blend_epi16(_mm256_set1_epi16(11), _mm256_set1_epi16(22), 0xA5));
    if (wout[0] != 22 || wout[1] != 11 || wout[2] != 22 || wout[7] != 22 || wout[8] != 22 || wout[15] != 22) { printf("  vpblendw\n"); return 0; }

    /* vmpsadbw (tests upper/lower imm8[5:3] vs [2:0]) */
    __m256i m1 = _mm256_setr_epi8(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,
                                  2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2);
    __m256i m2 = _mm256_setr_epi8(1,2,3,4, 0,0,0,0, 0,0,0,0, 0,0,0,0,
                                  1,1,1,1, 0,0,0,0, 0,0,0,0, 0,0,0,0);
    uint16_t mps[16];
    _mm256_storeu_si256((__m256i *)mps, _mm256_mpsadbw_epu8(m1, m2, 0x00));
    if (mps[0] != 0 || mps[1] != 4 || mps[8] != 4) { printf("  vmpsadbw\n"); return 0; }

    return 1;
}

static volatile int32_t g_mask[8] = {-1, 0, -1, 0, 0, -1, 0, -1};

__attribute__((noinline))
int test_masked_and_gather(void) {
    /* VPMASKMOVD load/store */
    int32_t data[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    __m256i mask = _mm256_loadu_si256((const __m256i *)g_mask);
    int32_t res[8];
    _mm256_storeu_si256((__m256i *)res, _mm256_maskload_epi32(data, mask));
    if (res[0] != 10 || res[1] != 0 || res[2] != 30 || res[5] != 60 || res[7] != 80) {
        printf("  vpmaskmovd load\n"); return 0;
    }

    int32_t dst[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    _mm256_maskstore_epi32(dst, mask, _mm256_set1_epi32(999));
    if (dst[0] != 999 || dst[1] != 2 || dst[2] != 999 || dst[4] != 5 || dst[7] != 999) {
        printf("  vpmaskmovd store\n"); return 0;
    }

    /* VPGATHERDD with bogus index + non-zero positive mask (0x7FFFFFFF) on masked-off lanes + verify full mask zeroed */
    int32_t table[16];
    for (int i = 0; i < 16; i++) table[i] = 1000 + i * 7;
    __m256i vidx = _mm256_setr_epi32(0, 0x3FFFFFFF, 3, -0x3FFFFFFF, 7, 15, 0x2FFFFFFF, 1);
    __m256i src  = _mm256_setr_epi32(-1,-2,-3,-4,-5,-6,-7,-8);
    __m256i gmask = _mm256_setr_epi32(-1, 0x7FFFFFFF, -1, 0x12345678, -1, -1, 0x55555555, -1);
    int32_t g_out[8] = {0}, g_m[8] = {0};
    __asm__ volatile (
        "vmovdqu %2, %%ymm0\n"
        "vmovdqu %3, %%ymm1\n"
        "vmovdqu %4, %%ymm2\n"
        "vpgatherdd %%ymm2, (%5, %%ymm1, 4), %%ymm0\n"
        "vmovdqu %%ymm0, %0\n"
        "vmovdqu %%ymm2, %1\n"
        : "=m"(g_out), "=m"(g_m)
        : "m"(src), "m"(vidx), "m"(gmask), "r"(table)
        : "ymm0", "ymm1", "ymm2", "memory"
    );
    if (g_out[0] != 1000 || g_out[1] != -2 || g_out[2] != 1021 || g_out[4] != 1049 || g_out[5] != 1105 || g_out[7] != 1007) {
        printf("  vpgatherdd vals\n"); return 0;
    }
    for (int i = 0; i < 8; i++) if (g_m[i] != 0) { printf("  vpgatherdd mask not zeroed\n"); return 0; }

    return 1;
}

static volatile double g_fa = 1.0 + 7.450580596923828125e-9; /* 1 + 2^-27 */
static volatile double g_fc = -1.0;
static volatile float g_f3 = 3.0f, g_f4 = 4.0f, g_f2 = 2.0f;

__attribute__((noinline))
int test_fma3_all(void) {
    double a = g_fa, b = g_fa, c = g_fc;
    __m256d va = _mm256_set1_pd(a);
    __m256d vb = _mm256_set1_pd(b);
    __m256d vc = _mm256_set1_pd(c);
    double r[4];
    _mm256_storeu_pd(r, _mm256_fmadd_pd(va, vb, vc));
    double expected = fma(a, b, c);
    if (r[0] != expected || r[3] != expected) { printf("  vfmaddpd exact rounding\n"); return 0; }

    /* vfmaddsubps */
    float fs[8];
    _mm256_storeu_ps(fs, _mm256_fmaddsub_ps(_mm256_set1_ps(g_f3), _mm256_set1_ps(g_f4), _mm256_set1_ps(g_f2)));
    if (fs[0] != 10.0f || fs[1] != 14.0f || fs[6] != 10.0f || fs[7] != 14.0f) { printf("  vfmaddsubps\n"); return 0; }

    /* vfmadd213ss scalar preserves upper lanes */
    __m128 s1 = _mm_setr_ps(g_f2, 11.0f, 22.0f, 33.0f);
    __m128 s2 = _mm_setr_ps(5.0f, 99.0f, 99.0f, 99.0f);
    __m128 s3 = _mm_setr_ps(7.0f, 88.0f, 88.0f, 88.0f);
    float ss[4];
    _mm_storeu_ps(ss, _mm_fmadd_ss(s1, s2, s3));
    if (ss[0] != 17.0f || ss[1] != 11.0f || ss[2] != 22.0f || ss[3] != 33.0f) { printf("  vfmaddss\n"); return 0; }

    return 1;
}

static volatile uint64_t g_bx = 0xF0F0F0F012345678ULL;
static volatile uint64_t g_by = 0x00FF00FF00FF00FFULL;
static volatile uint64_t g_bv = 0x1230ULL;
static volatile uint64_t g_bext = 0xABCD1234ULL;
static volatile uint64_t g_bctrl = (12ULL << 8) | 8ULL;
static volatile uint64_t g_bmask = 0x10101010ULL;
static volatile uint64_t g_bdep = 0x0BULL;
static volatile uint64_t g_m1 = 0x100000000ULL;
static volatile uint64_t g_m2 = 0x100000005ULL;

__attribute__((noinline))
int test_bmi1_bmi2_all(void) {
    uint64_t x = g_bx, y = g_by, v = g_bv, res = 0;

    /* BMI1 */
    __asm__ volatile ("andn %2, %1, %0" : "=r"(res) : "r"(y), "r"(x) : "cc");
    if (res != ((~y) & x)) { printf("  andn\n"); return 0; }

    __asm__ volatile ("blsi %1, %0" : "=r"(res) : "r"(v) : "cc");
    if (res != 0x10ULL) { printf("  blsi\n"); return 0; }

    uint8_t zf = 0, cf = 0;
    uint64_t single = 0x10ULL;
    __asm__ volatile (
        "blsr %2, %0\n"
        "setz %1\n"
        : "=r"(res), "=q"(zf) : "r"(single) : "cc"
    );
    if (res != 0 || !zf) { printf("  blsr zf\n"); return 0; }

    uint64_t zero = 0;
    __asm__ volatile (
        "blsmsk %2, %0\n"
        "setc %1\n"
        : "=r"(res), "=q"(cf) : "r"(zero) : "cc"
    );
    if (res != ~0ULL || !cf) { printf("  blsmsk cf\n"); return 0; }

    uint64_t bext_src = g_bext, bext_ctrl = g_bctrl;
    __asm__ volatile ("bextr %2, %1, %0" : "=r"(res) : "r"(bext_src), "r"(bext_ctrl) : "cc");
    if (res != 0xD12ULL) { printf("  bextr\n"); return 0; }

    /* BMI2 */
    uint64_t all1 = ~0ULL, idx12 = 12;
    __asm__ volatile ("bzhi %2, %1, %0" : "=r"(res) : "r"(all1), "r"(idx12) : "cc");
    if (res != 0xFFFULL) { printf("  bzhi\n"); return 0; }

    uint64_t bm = g_bmask, bd = g_bdep;
    __asm__ volatile ("pdep %2, %1, %0" : "=r"(res) : "r"(bd), "r"(bm));
    if (res != 0x10001010ULL) { printf("  pdep\n"); return 0; }

    uint64_t pext_in = res;
    __asm__ volatile ("pext %2, %1, %0" : "=r"(res) : "r"(pext_in), "r"(bm));
    if (res != 0x0BULL) { printf("  pext\n"); return 0; }

    uint64_t m1 = g_m1, m2 = g_m2, hi = 0, lo = 0;
    __asm__ volatile ("mulx %3, %0, %1" : "=r"(lo), "=r"(hi) : "d"(m1), "r"(m2));
    if (hi != 1ULL || lo != 0x500000000ULL) { printf("  mulx\n"); return 0; }

    uint64_t ror_in = 0x123456789ABCDEF0ULL, ror_res = 0;
    __asm__ volatile ("rorx $4, %1, %0" : "=r"(ror_res) : "r"(ror_in));
    if (ror_res != 0x0123456789ABCDEFULL) { printf("  rorx\n"); return 0; }

    uint64_t one = 1, ten = 10, sh_res = 0;
    __asm__ volatile ("shlx %2, %1, %0" : "=r"(sh_res) : "r"(one), "r"(ten));
    if (sh_res != 1024ULL) { printf("  shlx\n"); return 0; }

    uint64_t neg64 = (uint64_t)-64LL, three = 3;
    __asm__ volatile ("sarx %2, %1, %0" : "=r"(sh_res) : "r"(neg64), "r"(three));
    if ((int64_t)sh_res != -8LL) { printf("  sarx\n"); return 0; }

    return 1;
}

__attribute__((noinline))
int test_movbe_all(void) {
    uint16_t m16 = 0, o16 = 0;
    uint32_t m32 = 0, o32 = 0;
    uint64_t m64 = 0, o64 = 0;

    uint16_t v16 = 0x1234;
    uint32_t v32 = 0x12345678U;
    uint64_t v64 = 0x0102030405060708ULL;

    __asm__ volatile ("movbe %1, %0" : "=m"(m16) : "r"(v16));
    __asm__ volatile ("movbe %1, %0" : "=r"(o16) : "m"(m16));
    if (m16 != 0x3412 || o16 != v16) { printf("  movbe16\n"); return 0; }

    __asm__ volatile ("movbe %1, %0" : "=m"(m32) : "r"(v32));
    __asm__ volatile ("movbe %1, %0" : "=r"(o32) : "m"(m32));
    if (m32 != 0x78563412U || o32 != v32) { printf("  movbe32\n"); return 0; }

    __asm__ volatile ("movbe %1, %0" : "=m"(m64) : "r"(v64));
    __asm__ volatile ("movbe %1, %0" : "=r"(o64) : "m"(m64));
    if (m64 != 0x0807060504030201ULL || o64 != v64) { printf("  movbe64\n"); return 0; }

    return 1;
}

__attribute__((noinline))
int test_lzcnt_all(void) {
    /* On bare Ivy Bridge, F3 0F BD executes BSR (where BSR(1)==0 instead of 63/31!).
     * Our runtime patcher replaces LZCNT with UD2 -> exact LZCNT emulation. */
    uint64_t r64 = 999, v1 = 1ULL, v0 = 0ULL, vtop = 0x8000000000000000ULL;
    uint8_t cf = 0, zf = 0;

    __asm__ volatile ("lzcntq %1, %0" : "=r"(r64) : "r"(v1) : "cc");
    if (r64 != 63) { printf("  lzcnt64(1)=%llu (expected 63)\n", (unsigned long long)r64); return 0; }

    __asm__ volatile ("lzcntq %2, %0\nsetc %1" : "=r"(r64), "=q"(cf) : "r"(v0) : "cc");
    if (r64 != 64 || !cf) { printf("  lzcnt64(0)=%llu cf=%u\n", (unsigned long long)r64, cf); return 0; }

    __asm__ volatile ("lzcntq %2, %0\nsetz %1" : "=r"(r64), "=q"(zf) : "r"(vtop) : "cc");
    if (r64 != 0 || !zf) { printf("  lzcnt64(top)=%llu zf=%u\n", (unsigned long long)r64, zf); return 0; }

    uint32_t r32 = 999, s32 = 0x00100000U;
    __asm__ volatile ("lzcntl %1, %0" : "=r"(r32) : "m"(s32) : "cc");
    if (r32 != 11) { printf("  lzcnt32(0x100000)=%u\n", r32); return 0; }

    uint16_t r16 = 999, s16 = 0x0008U;
    __asm__ volatile ("lzcntw %1, %0" : "=r"(r16) : "r"(s16) : "cc");
    if (r16 != 12) { printf("  lzcnt16(8)=%u\n", r16); return 0; }

    return 1;
}

__attribute__((noinline))
int test_jit_hot_loops(void) {
    /* Run 8 iterations so iter 1/2 trigger Tier A in-place & Tier B JIT trampolines,
     * and iters 3..8 execute the generated native Ivy Bridge machine code directly on CPU! */
    volatile double stack_dbl = 4.0;
    volatile uint32_t stack_vec[8] = {10,20,30,40,50,60,70,80};

    for (int iter = 0; iter < 8; iter++) {
        /* 1. Scalar FMA3 SD with [rsp+disp] memory operand + upper-lane preservation */
        double sd_in[2] = { 3.0, 777.0 }, sd_b[2] = { 5.0, 888.0 }, sd_out[2] = {0};
        __asm__ volatile (
            "vmovupd %1, %%xmm0\n"
            "vmovupd %2, %%xmm1\n"
            "vfmadd213sd %3, %%xmm1, %%xmm0\n"
            "vmovupd %%xmm0, %0\n"
            : "=m"(sd_out) : "m"(sd_in), "m"(sd_b), "m"(stack_dbl) : "xmm0", "xmm1", "memory"
        );
        if (sd_out[0] != 19.0 || sd_out[1] != 777.0) { printf("  jit vfmadd213sd iter=%d (%f, %f)\n", iter, sd_out[0], sd_out[1]); return 0; }

        /* 2. Packed 256-bit FMA3 PD (231 and fnmadd) */
        double pd_a[4] = {1,2,3,4}, pd_b[4] = {2,3,4,5}, pd_c[4] = {10,20,30,40}, pd_r[4];
        __m256d va = _mm256_loadu_pd(pd_a), vb = _mm256_loadu_pd(pd_b), vc = _mm256_loadu_pd(pd_c);
        _mm256_storeu_pd(pd_r, _mm256_fmadd_pd(va, vb, vc));
        if (pd_r[0] != 12.0 || pd_r[3] != 60.0) { printf("  jit vfmaddpd iter=%d\n", iter); return 0; }
        _mm256_storeu_pd(pd_r, _mm256_fnmadd_pd(va, vb, vc));
        if (pd_r[0] != 8.0 || pd_r[3] != 20.0) { printf("  jit vfnmaddpd iter=%d\n", iter); return 0; }

        /* 3. VPERMPD self-alias (ymm0, ymm0, 0x1B) */
        double perm_in[4] = {11.0, 22.0, 33.0, 44.0}, perm_out[4];
        __asm__ volatile (
            "vmovupd %1, %%ymm0\n"
            "vpermpd $0x1B, %%ymm0, %%ymm0\n"
            "vmovupd %%ymm0, %0\n"
            : "=m"(perm_out) : "m"(perm_in) : "ymm0", "memory"
        );
        if (perm_out[0] != 44.0 || perm_out[1] != 33.0 || perm_out[2] != 22.0 || perm_out[3] != 11.0) {
            printf("  jit vpermpd iter=%d\n", iter); return 0;
        }

        /* 4. 5-byte+ 256-bit VPADDD with [rsp+disp] stack memory & extended YMM8 */
        uint32_t padd_out[8] = {0};
        __asm__ volatile (
            "vmovdqu %1, %%ymm8\n"
            "vpaddd %1, %%ymm8, %%ymm8\n"
            "vmovdqu %%ymm8, %0\n"
            : "=m"(padd_out) : "m"(stack_vec) : "ymm8", "memory"
        );
        if (padd_out[0] != 20 || padd_out[4] != 100 || padd_out[7] != 160) {
            printf("  jit vpaddd iter=%d\n", iter); return 0;
        }

        /* 5. BMI2 SHLX / RORX with RAX/RCX register aliasing + CF preservation */
        uint64_t rax_val = 7, rcx_cnt = 4;
        uint8_t cf_out = 0;
        __asm__ volatile (
            "stc\n"
            "shlx %%rcx, %%rax, %%rax\n"
            "setc %1\n"
            : "+a"(rax_val), "=q"(cf_out) : "c"(rcx_cnt) : "cc"
        );
        if (rax_val != 112 || !cf_out) { printf("  jit shlx rax/rcx iter=%d\n", iter); return 0; }

        /* 6. BMI1 ANDN + BLSR/BLSMSK/BLSI with RAX/RCX/RDX + ZF/CF flag checks */
        uint64_t andn_a = ~0ULL, andn_b = 0x1234ULL, andn_r = 1;
        uint8_t zf_out = 0, cf_b = 0;
        __asm__ volatile (
            "andn %3, %2, %0\n"
            "setz %1\n"
            : "=a"(andn_r), "=q"(zf_out) : "a"(andn_a), "c"(andn_b) : "cc"
        );
        if (andn_r != 0 || !zf_out) { printf("  jit andn iter=%d\n", iter); return 0; }

        uint64_t bls_in = 0x1040ULL, bls_r = 0;
        __asm__ volatile ("blsr %2, %0\nsetc %1" : "=a"(bls_r), "=q"(cf_b) : "d"(bls_in) : "cc");
        if (bls_r != 0x1000ULL || cf_b != 0) { printf("  jit blsr iter=%d\n", iter); return 0; }
        uint64_t bls_z = 0;
        __asm__ volatile ("blsmsk %2, %0\nsetc %1" : "=c"(bls_r), "=q"(cf_b) : "a"(bls_z) : "cc");
        if (bls_r != ~0ULL || cf_b != 1) { printf("  jit blsmsk iter=%d\n", iter); return 0; }
        __asm__ volatile ("blsi %2, %0\nsetc %1" : "=d"(bls_r), "=q"(cf_b) : "c"(bls_in) : "cc");
        if (bls_r != 0x40ULL || cf_b != 1) { printf("  jit blsi iter=%d\n", iter); return 0; }
    }
    return 1;
}

/* Separate fresh unpatched code block hammered concurrently by 12 worker threads on barrier release,
 * including the exact two Dune crash-site encodings: `shrx eax, ecx, eax` (C4 E2 7B F7 C1)
 * and `shlx r10d, eax, edx` (C4 62 71 F7 D0)! */
__attribute__((noinline))
int test_mt_jit_storm_body(int iters) {
    for (int i = 0; i < iters; i++) {
        uint32_t a = 4, c = 0xF00u, r10_out = 0;
        __asm__ volatile (
            "shrx %%eax, %%ecx, %%eax\n"
            : "+a"(a) : "c"(c)
        );
        if (a != 0xF0u) return 0;

        uint32_t one = 1, sh = 5;
        __asm__ volatile (
            "mov %1, %%eax\n"
            "mov %2, %%edx\n"
            "shlx %%edx, %%eax, %%r10d\n"
            "mov %%r10d, %0\n"
            : "=r"(r10_out) : "r"(one), "r"(sh) : "rax", "rdx", "r10"
        );
        if (r10_out != 32u) return 0;

        double x = 2.0, y = 3.0, z = 4.0;
        __asm__ volatile (
            "vfmadd231sd %2, %1, %0\n"
            : "+x"(z) : "x"(x), "x"(y)
        );
        if (z != 10.0) return 0;

        double pv[4] = {1,2,3,4};
        __asm__ volatile (
            "vmovupd (%0), %%ymm0\n"
            "vpermpd $0x1B, %%ymm0, %%ymm0\n"
            "vextracti128 $1, %%ymm0, %%xmm1\n"
            "vmovupd %%ymm0, (%0)\n"
            : : "r"(pv) : "ymm0", "xmm1", "memory"
        );
        if (pv[0] != 4.0 || pv[3] != 1.0) return 0;
    }
    return 1;
}
