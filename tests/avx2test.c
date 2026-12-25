#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef PF_AVX2_INSTRUCTIONS_AVAILABLE
#define PF_AVX2_INSTRUCTIONS_AVAILABLE 40
#endif

extern int test_avx2_all(void);
extern int test_fma3_all(void);
extern int test_bmi1_bmi2_all(void);
extern int test_movbe_all(void);
extern int test_lzcnt_all(void);
extern int test_jit_hot_loops(void);
extern int test_mt_jit_storm_body(int iters);
extern int test_fresh_thread_avx2(void);

static volatile LONG g_storm_ready = 0;
static volatile LONG g_storm_go = 0;
static volatile LONG g_storm_fails = 0;

static DWORD WINAPI storm_worker(LPVOID param) {
    (void)param;
    InterlockedIncrement(&g_storm_ready);
    while (!g_storm_go) { YieldProcessor(); }
    if (!test_mt_jit_storm_body(5000)) {
        InterlockedIncrement(&g_storm_fails);
    }
    return 0;
}
extern int test_vex128_zeroing(void);
extern int test_masked_and_gather(void);

static DWORD WINAPI worker_proc(LPVOID param) {
    int *ok = (int *)param;
    *ok = test_fresh_thread_avx2();
    return 0;
}

static void check_features(int *out_avx2, int *out_fma3, int *out_bmi1, int *out_bmi2, int *out_pf40) {
    int r1[4] = {0}, r7[4] = {0};
    __cpuidex(r1, 1, 0);
    __cpuidex(r7, 7, 0);
    *out_fma3 = (r1[2] >> 12) & 1;
    *out_bmi1 = (r7[1] >> 3) & 1;
    *out_avx2 = (r7[1] >> 5) & 1;
    *out_bmi2 = (r7[1] >> 8) & 1;
    *out_pf40 = IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) ? 1 : 0;
}

int main(int argc, char **argv) {
    int check_only = 0;
    int with_version_call = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--check-only") == 0) check_only = 1;
        if (strcmp(argv[i], "--with-version-call") == 0) with_version_call = 1;
    }

    if (with_version_call) {
        HMODULE ver = LoadLibraryW(L"version.dll");
        if (!ver) { printf("FAIL: LoadLibrary(version.dll)\n"); return 1; }
        typedef DWORD (WINAPI *PFN_GetFileVersionInfoSizeW)(LPCWSTR, LPDWORD);
        PFN_GetFileVersionInfoSizeW pSize = (PFN_GetFileVersionInfoSizeW)GetProcAddress(ver, "GetFileVersionInfoSizeW");
        if (!pSize) { printf("FAIL: GetProcAddress(GetFileVersionInfoSizeW)\n"); return 1; }
        DWORD dummy = 0;
        DWORD sz = pSize(L"C:\\Windows\\System32\\kernel32.dll", &dummy);
        printf("[version.dll] GetFileVersionInfoSizeW(kernel32.dll) = %lu\n", sz);
        if (sz == 0) { printf("FAIL: GetFileVersionInfoSizeW returned 0\n"); return 1; }
    }

    int avx2, fma3, bmi1, bmi2, pf40;
    check_features(&avx2, &fma3, &bmi1, &bmi2, &pf40);
    printf("Features: AVX2=%d FMA3=%d BMI1=%d BMI2=%d IsProcessorFeaturePresent(40)=%d\n",
           avx2, fma3, bmi1, bmi2, pf40);

    if (check_only) return 0;

    int fails = 0;
    if (!(avx2 && fma3 && bmi1 && bmi2 && pf40)) {
        printf("FAIL: Expected all spoofed feature flags to be 1\n");
        fails++;
    } else {
        printf("PASS: CPUID & IsProcessorFeaturePresent spoof\n");
    }

    /* Fresh worker thread test BEFORE running any AVX2 on main thread */
    int thread_ok = 0;
    HANDLE ht = CreateThread(NULL, 0, worker_proc, &thread_ok, 0, NULL);
    WaitForSingleObject(ht, INFINITE);
    CloseHandle(ht);
    if (!thread_ok) { printf("FAIL: fresh worker thread AVX2 (XSTATE_MASK_AVX)\n"); fails++; }
    else printf("PASS: fresh worker thread AVX2 (XSTATE_MASK_AVX)\n");

    if (!test_vex128_zeroing()) { printf("FAIL: VEX 128-bit upper-half zeroing\n"); fails++; }
    else printf("PASS: VEX 128-bit upper-half zeroing\n");

    if (!test_avx2_all()) { printf("FAIL: AVX2 ops\n"); fails++; }
    else printf("PASS: AVX2 ops (arith/logic/cmp/shift/shuffle/perm/extend/broadcast/blend)\n");

    if (!test_masked_and_gather()) { printf("FAIL: AVX2 masked load/store & gather\n"); fails++; }
    else printf("PASS: AVX2 masked load/store & gather\n");

    if (!test_fma3_all()) { printf("FAIL: FMA3 ops\n"); fails++; }
    else printf("PASS: FMA3 ops (packed/scalar f32/f64 exact fused rounding)\n");

    if (!test_bmi1_bmi2_all()) { printf("FAIL: BMI1/BMI2 ops\n"); fails++; }
    else printf("PASS: BMI1/BMI2 ops (+ flags)\n");

    if (!test_movbe_all()) { printf("FAIL: MOVBE ops\n"); fails++; }
    else printf("PASS: MOVBE 16/32/64-bit load & store\n");

    if (!test_lzcnt_all()) { printf("FAIL: LZCNT 16/32/64-bit + flags\n"); fails++; }
    else printf("PASS: LZCNT 16/32/64-bit + flags (no silent BSR bug!)\n");

    if (!test_jit_hot_loops()) { printf("FAIL: Live In-Place AVX1 & JIT Trampoline hot loops\n"); fails++; }
    else printf("PASS: Live In-Place AVX1 & JIT Trampoline hot loops\n");

    /* 12-thread simultaneous barrier storm onto fresh unpatched Dune crash-site instructions */
    {
        HANDLE th[12];
        g_storm_ready = 0; g_storm_go = 0; g_storm_fails = 0;
        for (int t = 0; t < 12; t++) th[t] = CreateThread(NULL, 0, storm_worker, NULL, 0, NULL);
        while (g_storm_ready < 12) Sleep(1);
        InterlockedExchange(&g_storm_go, 1);
        WaitForMultipleObjects(12, th, TRUE, INFINITE);
        for (int t = 0; t < 12; t++) CloseHandle(th[t]);
        if (g_storm_fails != 0) { printf("FAIL: 12-thread concurrent JIT live-patch storm\n"); fails++; }
        else printf("PASS: 12-thread concurrent JIT live-patch storm (Background Worker race fixed!)\n");
    }

    if (fails == 0) {
        printf("ALL TESTS PASSED!\n");
        return 0;
    }
    printf("%d TEST GROUP(S) FAILED!\n", fails);
    return 1;
}
