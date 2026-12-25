#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <stdint.h>

void cpuid_patch_init(HMODULE self_mod);
int  cpuid_patch_module(HMODULE mod);
int  cpuid_table_contains(uintptr_t addr);
void cpuid_handle_spoof(PCONTEXT ctx);

/* Patched LZCNT (F3 [REX] 0F BD -> UD2) lookup & emulation */
int  lzcnt_try_handle(PCONTEXT ctx, uintptr_t rip);

void cpuid_patch_shutdown(void);
int  cpuid_should_patch_module(HMODULE mod);
int  cpuid_is_spoof_disabled(void);
