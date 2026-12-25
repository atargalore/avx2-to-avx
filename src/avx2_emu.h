#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <stdint.h>
#include "x86_decode.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct avx2_emu_stats {
    volatile LONG64 cpuid_spoofed;
    volatile LONG64 avx2_count;
    volatile LONG64 fma3_count;
    volatile LONG64 bmi1_count;
    volatile LONG64 bmi2_count;
    volatile LONG64 movbe_count;
    volatile LONG64 unsupported_count;
} avx2_emu_stats_t;

extern avx2_emu_stats_t g_emu_stats;

void avx2_emu_init(void);
void avx2_emu_shutdown(void);
void avx2_emu_flush_stats(void);

/* Fast path invoked from VEH: decodes/caches instruction at ctx->Rip, emulates it,
 * and chains consecutive back-to-back emulated instructions within the same page
 * to avoid repeated kernel exception transitions.
 * Returns 1 if at least the initial instruction at ctx->Rip was emulated, 0 otherwise. */
int avx2_emu_handle_fault(PCONTEXT ctx);

/* Fallback single-instruction execution (used if needed). */
int avx2_emu_execute(PCONTEXT ctx, const x86_insn_t *insn);

#ifdef __cplusplus
}
#endif
