#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

void avx2_log_init(void);
void avx2_log_close(void);
void avx2_log_write(const char *fmt, ...);
