#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum x86_isa_cat {
    ISA_BASE = 0,
    ISA_CPUID,
    ISA_AVX2,
    ISA_FMA3,
    ISA_BMI1,
    ISA_BMI2,
    ISA_MOVBE,
    ISA_EVEX,
    ISA_LZCNT   /* F3 0F BD: informational for --scan (executes as BSR without #UD on Ivy Bridge) */
} x86_isa_cat_t;

typedef struct x86_insn {
    uint8_t  len;          /* total length in bytes, 0 on error */

    /* Legacy prefixes */
    uint8_t  has_66;
    uint8_t  has_f2;
    uint8_t  has_f3;
    uint8_t  has_67;
    uint8_t  has_lock;
    uint8_t  seg_prefix;   /* 0 or segment override byte (0x2E,0x36,0x3E,0x26,0x64,0x65) */
    uint8_t  rex;          /* 0 if none, otherwise 0x40..0x4F */
    uint8_t  rex_w;
    uint8_t  rex_r;
    uint8_t  rex_x;
    uint8_t  rex_b;

    /* VEX / EVEX */
    uint8_t  is_vex;
    uint8_t  is_evex;
    uint8_t  vex_map;      /* 1 = 0F, 2 = 0F 38, 3 = 0F 3A */
    uint8_t  vex_pp;       /* 0 = none, 1 = 66, 2 = F3, 3 = F2 */
    uint8_t  vex_w;
    uint8_t  vex_l;        /* 0 = 128-bit, 1 = 256-bit */
    uint8_t  vex_r;        /* 1 = inverted R bit (extended reg bit 3) */
    uint8_t  vex_x;        /* 1 = inverted X bit (extended index bit 3) */
    uint8_t  vex_b;        /* 1 = inverted B bit (extended rm/base bit 3) */
    uint8_t  vex_vvvv;     /* 0..15 (already inverted from encoding) */

    /* Opcode */
    uint8_t  opcode_map;   /* 0 = 1-byte, 1 = 0F, 2 = 0F 38, 3 = 0F 3A */
    uint8_t  opcode;
    uint8_t  is_3dnow;

    /* ModRM / SIB / disp / imm */
    uint8_t  has_modrm;
    uint8_t  modrm;
    uint8_t  mod;
    uint8_t  reg;          /* 0..7 raw field */
    uint8_t  rm;           /* 0..7 raw field */

    uint8_t  has_sib;
    uint8_t  sib;
    uint8_t  sib_scale;    /* 0..3 */
    uint8_t  sib_index;    /* 0..7 raw field */
    uint8_t  sib_base;     /* 0..7 raw field */

    uint8_t  disp_size;    /* 0, 1, 2, 4, or 8 */
    int64_t  disp;

    uint8_t  imm_size;     /* 0, 1, 2, 3, 4, or 8 */
    uint64_t imm;
    uint8_t  imm_offset;   /* byte offset of imm inside instruction */
} x86_insn_t;

/* Extended register index helpers (0..15) */
static inline int x86_reg_ext(const x86_insn_t *i) {
    return i->reg | ((i->is_vex ? i->vex_r : i->rex_r) << 3);
}
static inline int x86_rm_ext(const x86_insn_t *i) {
    return i->rm | ((i->is_vex ? i->vex_b : i->rex_b) << 3);
}
static inline int x86_index_ext(const x86_insn_t *i) {
    return i->sib_index | ((i->is_vex ? i->vex_x : i->rex_x) << 3);
}
static inline int x86_base_ext(const x86_insn_t *i) {
    return i->sib_base | ((i->is_vex ? i->vex_b : i->rex_b) << 3);
}

int x86_decode(const uint8_t *code, size_t max_len, x86_insn_t *out);
x86_isa_cat_t x86_classify(const x86_insn_t *insn);
const char *x86_isa_name(x86_isa_cat_t cat);
void x86_format_mnemonic(const x86_insn_t *insn, char *buf, size_t cap);
void x86_format_avx1_translation(const x86_insn_t *insn, char *buf, size_t cap);

#ifdef __cplusplus
}
#endif
