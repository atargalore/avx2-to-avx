#include <immintrin.h>
#include <stdint.h>

/* Exactly 8 trapped instructions per loop iteration:
 * 1. vpaddd      (AVX2 map1)
 * 2. vpshufd     (AVX2 map1 imm)
 * 3. vpblendd    (AVX2 map3 imm)
 * 4. vpsllvd     (AVX2 map2 var shift)
 * 5. vfmadd213ps (FMA3 256-bit single)
 * 6. vpmovmskb   (AVX2 map1 -> GPR)
 * 7. rorx        (BMI2 map3)
 * 8. shlx        (BMI2 map2)
 */
__attribute__((noinline))
uint64_t bench_run_avx2_fma_bmi(int iters) {
    uint32_t init_a[8] = {1,2,3,4,5,6,7,8};
    uint32_t init_b[8] = {3,1,2,0,1,2,3,1};
    float    init_f[8] = {1.01f, 1.02f, 1.03f, 1.04f, 0.99f, 0.98f, 0.97f, 0.96f};
    uint64_t acc = 0x123456789ABCDEF0ULL;
    uint64_t sh = 3;

    __asm__ volatile (
        "vmovdqu (%2), %%ymm0\n"
        "vmovdqu (%3), %%ymm1\n"
        "vmovups (%4), %%ymm2\n"
        "vmovups (%4), %%ymm3\n"
        "1:\n"
        "vpaddd %%ymm1, %%ymm0, %%ymm0\n"
        "vpshufd $0x39, %%ymm0, %%ymm0\n"
        "vpblendd $0xAA, %%ymm1, %%ymm0, %%ymm0\n"
        "vpsllvd %%ymm1, %%ymm0, %%ymm0\n"
        "vfmadd213ps %%ymm3, %%ymm2, %%ymm2\n"
        "vpmovmskb %%ymm0, %%eax\n"
        "rorx $7, %0, %0\n"
        "shlx %5, %%rax, %%rax\n"
        "xor %%rax, %0\n"
        "dec %1\n"
        "jnz 1b\n"
        : "+r"(acc), "+r"(iters)
        : "r"(init_a), "r"(init_b), "r"(init_f), "r"(sh)
        : "rax", "ymm0", "ymm1", "ymm2", "ymm3", "cc", "memory"
    );
    return acc;
}

/* Dune: Awakening UE5 Large World Coordinates hot instruction mix (7 ops/iter) */
__attribute__((noinline))
double bench_run_ue5_lwc(int iters) {
    double v[4] = { 1.000001, 0.999999, 1.000002, 0.999998 };
    double s[4] = { 0.5, 0.25, 0.125, 0.0625 };
    uint64_t bits = 0x123456789ABCDEF0ULL, sh = 3, mask = 0x0F0F0F0FULL;
    double out = 0.0;

    __asm__ volatile (
        "vmovupd (%3), %%ymm0\n"
        "vmovupd (%4), %%ymm1\n"
        "1:\n"
        "vfmadd231sd %%xmm1, %%xmm1, %%xmm0\n"
        "vpermpd $0x39, %%ymm0, %%ymm0\n"
        "vfmadd213pd %%ymm1, %%ymm1, %%ymm0\n"
        "vextracti128 $1, %%ymm0, %%xmm2\n"
        "shlx %5, %1, %%rax\n"
        "rorx $5, %%rax, %%rax\n"
        "andn %%rax, %6, %%rax\n"
        "xor %%rax, %1\n"
        "dec %2\n"
        "jnz 1b\n"
        "vmovsd %%xmm2, %0\n"
        : "=m"(out), "+r"(bits), "+r"(iters)
        : "r"(v), "r"(s), "r"(sh), "r"(mask)
        : "rax", "ymm0", "ymm1", "ymm2", "cc", "memory"
    );
    return out + (double)(bits & 0xFF);
}
