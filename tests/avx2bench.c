#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <stdio.h>
#include <stdint.h>

extern uint64_t bench_run_avx2_fma_bmi(int iters);
extern double   bench_run_ue5_lwc(int iters);

int main(void) {
    int iters = 25000; /* 8 trapped instructions per iter = 200,000 ops */
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    bench_run_avx2_fma_bmi(500);

    QueryPerformanceCounter(&t0);
    uint64_t sink = bench_run_avx2_fma_bmi(iters);
    QueryPerformanceCounter(&t1);

    double elapsed_ms = (double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)freq.QuadPart;
    double total_insns = (double)iters * 8.0;
    double kips = (total_insns / (elapsed_ms / 1000.0)) / 1000.0;
    printf("Mixed 4B+5B Chain Bench: %.0f ops in %.2f ms (%.1f K ops/sec) [sink=0x%llX]\n",
           total_insns, elapsed_ms, kips, (unsigned long long)sink);

    /* UE5 LWC workload (Dune Awakening's top instructions: vfmadd231sd, vpermpd, vfmadd213pd, vextracti128, shlx, rorx, andn) */
    int ue_iters = 250000; /* 7 ops * 250,000 = 1,750,000 ops! */
    bench_run_ue5_lwc(100);
    QueryPerformanceCounter(&t0);
    double dsink = bench_run_ue5_lwc(ue_iters);
    QueryPerformanceCounter(&t1);
    double ue_ms = (double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)freq.QuadPart;
    double ue_ops = (double)ue_iters * 7.0;
    double mips = (ue_ops / (ue_ms / 1000.0)) / 1000000.0;
    printf("UE5 LWC (Dune) Bench:    %.0f ops in %.2f ms (%.1f M ops/sec) [dsink=%.3f]\n",
           ue_ops, ue_ms, mips, dsink);
    return 0;
}
