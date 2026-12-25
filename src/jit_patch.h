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

typedef struct jit_stats {
    volatile LONG64 inplace_patched;
    volatile LONG64 trampolines_built;
    volatile LONG64 race_retries;
} jit_stats_t;

extern jit_stats_t g_jit_stats;

void jit_patch_init(void);
void jit_patch_shutdown(void);

/* Returns 1 if `rip` is currently being patched or has ALREADY been patched by another thread
 * (waits for any active 0xCC fence to finish so the caller can return EXCEPTION_CONTINUE_EXECUTION
 * and let hardware execute the newly patched native Ivy Bridge instruction at `rip`). */
int jit_check_already_patched(uintptr_t rip);

/* Attempt Tier A (1st hit in-place AVX1 opcode rewrite) or Tier B (2nd hit native Ivy Bridge
 * JIT trampoline + atomic E9 rel32 patch). */
int jit_try_promote(uintptr_t rip, const x86_insn_t *insn, x86_isa_cat_t cat);

#ifdef __cplusplus
}
#endif
