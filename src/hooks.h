#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

void hooks_init(void);
void hooks_patch_module_iat(HMODULE mod);
