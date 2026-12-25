#include "x86_decode.h"
#include <stdio.h>
#include <string.h>

/* Flags for opcode metadata tables */
#define F_MODRM   0x01
#define F_IMM8    0x02
#define F_IMM16   0x04
#define F_IMMZ    0x08   /* 16-bit if 66 (and no REX.W), else 32-bit */
#define F_IMMV    0x10   /* 16-bit if 66, 64-bit if REX.W, else 32-bit */
#define F_REL8    0x20
#define F_RELZ    0x40   /* 32-bit in 64-bit mode */
#define F_MOFFS   0x80   /* 32-bit if 67, else 64-bit */
#define F_INV64   0xFF   /* Invalid opcode in 64-bit mode */

static const uint8_t op1_flags[256] = {
    /* 0x00..0x0F */
    F_MODRM, F_MODRM, F_MODRM, F_MODRM, F_IMM8, F_IMMZ, F_INV64, F_INV64,
    F_MODRM, F_MODRM, F_MODRM, F_MODRM, F_IMM8, F_IMMZ, F_INV64, 0,
    /* 0x10..0x1F */
    F_MODRM, F_MODRM, F_MODRM, F_MODRM, F_IMM8, F_IMMZ, F_INV64, F_INV64,
    F_MODRM, F_MODRM, F_MODRM, F_MODRM, F_IMM8, F_IMMZ, F_INV64, F_INV64,
    /* 0x20..0x2F */
    F_MODRM, F_MODRM, F_MODRM, F_MODRM, F_IMM8, F_IMMZ, 0, F_INV64,
    F_MODRM, F_MODRM, F_MODRM, F_MODRM, F_IMM8, F_IMMZ, 0, F_INV64,
    /* 0x30..0x3F */
    F_MODRM, F_MODRM, F_MODRM, F_MODRM, F_IMM8, F_IMMZ, 0, F_INV64,
    F_MODRM, F_MODRM, F_MODRM, F_MODRM, F_IMM8, F_IMMZ, 0, F_INV64,
    /* 0x40..0x4F (REX handled in prefix loop) */
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    /* 0x50..0x5F */
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    /* 0x60..0x6F */
    F_INV64, F_INV64, F_INV64, F_MODRM, 0, 0, 0, 0,
    F_IMMZ, F_MODRM | F_IMMZ, F_IMM8, F_MODRM | F_IMM8, 0, 0, 0, 0,
    /* 0x70..0x7F */
    F_REL8, F_REL8, F_REL8, F_REL8, F_REL8, F_REL8, F_REL8, F_REL8,
    F_REL8, F_REL8, F_REL8, F_REL8, F_REL8, F_REL8, F_REL8, F_REL8,
    /* 0x80..0x8F */
    F_MODRM | F_IMM8, F_MODRM | F_IMMZ, F_INV64, F_MODRM | F_IMM8,
    F_MODRM, F_MODRM, F_MODRM, F_MODRM,
    F_MODRM, F_MODRM, F_MODRM, F_MODRM,
    F_MODRM, F_MODRM, F_MODRM, F_MODRM,
    /* 0x90..0x9F */
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, F_INV64, 0, 0, 0, 0, 0,
    /* 0xA0..0xAF */
    F_MOFFS, F_MOFFS, F_MOFFS, F_MOFFS, 0, 0, 0, 0,
    F_IMM8, F_IMMZ, 0, 0, 0, 0, 0, 0,
    /* 0xB0..0xBF */
    F_IMM8, F_IMM8, F_IMM8, F_IMM8, F_IMM8, F_IMM8, F_IMM8, F_IMM8,
    F_IMMV, F_IMMV, F_IMMV, F_IMMV, F_IMMV, F_IMMV, F_IMMV, F_IMMV,
    /* 0xC0..0xCF */
    F_MODRM | F_IMM8, F_MODRM | F_IMM8, F_IMM16, 0,
    F_INV64, F_INV64, F_MODRM | F_IMM8, F_MODRM | F_IMMZ,
    F_IMM16, 0, F_IMM16, 0, /* C8 ENTER has extra imm8 handled specially */
    0, F_IMM8, F_INV64, 0,
    /* 0xD0..0xDF */
    F_MODRM, F_MODRM, F_MODRM, F_MODRM, F_INV64, F_INV64, F_INV64, 0,
    F_MODRM, F_MODRM, F_MODRM, F_MODRM, F_MODRM, F_MODRM, F_MODRM, F_MODRM,
    /* 0xE0..0xEF */
    F_REL8, F_REL8, F_REL8, F_REL8, F_IMM8, F_IMM8, F_IMM8, F_IMM8,
    F_RELZ, F_RELZ, F_INV64, F_REL8, 0, 0, 0, 0,
    /* 0xF0..0xFF */
    0, 0, 0, 0, 0, 0,
    F_MODRM, F_MODRM, /* F6/F7 have imm for /0,/1 handled specially */
    0, 0, 0, 0, 0, 0, F_MODRM, F_MODRM
};

static uint8_t op2_flags(uint8_t op) {
    /* 0F xx opcode table */
    switch (op) {
    /* Invalid in 64-bit mode */
    case 0x06: /* CLTS valid in ring0, keep 0 */
        return 0;
    /* No ModRM */
    case 0x05: case 0x07: case 0x08: case 0x09: case 0x0B: case 0x0E:
    case 0x30: case 0x31: case 0x32: case 0x33: case 0x34: case 0x35: case 0x37:
    case 0x77:
    case 0xA0: case 0xA1: case 0xA2: case 0xA8: case 0xA9: case 0xAA:
    case 0xC8: case 0xC9: case 0xCA: case 0xCB: case 0xCC: case 0xCD: case 0xCE: case 0xCF:
        return 0;
    /* Jcc rel32 */
    case 0x80: case 0x81: case 0x82: case 0x83: case 0x84: case 0x85: case 0x86: case 0x87:
    case 0x88: case 0x89: case 0x8A: case 0x8B: case 0x8C: case 0x8D: case 0x8E: case 0x8F:
        return F_RELZ;
    /* ModRM + imm8 */
    case 0x70: case 0x71: case 0x72: case 0x73:
    case 0xA4: case 0xAC:
    case 0xBA:
    case 0xC2: case 0xC4: case 0xC5: case 0xC6:
    case 0x0F: /* 3DNow! */
        return F_MODRM | F_IMM8;
    default:
        return F_MODRM;
    }
}

static inline int64_t read_signed(const uint8_t *p, uint8_t size) {
    switch (size) {
    case 1: return (int64_t)(int8_t)p[0];
    case 2: { int16_t v; memcpy(&v, p, 2); return v; }
    case 4: { int32_t v; memcpy(&v, p, 4); return v; }
    case 8: { int64_t v; memcpy(&v, p, 8); return v; }
    default: return 0;
    }
}

static inline uint64_t read_unsigned(const uint8_t *p, uint8_t size) {
    switch (size) {
    case 1: return p[0];
    case 2: { uint16_t v; memcpy(&v, p, 2); return v; }
    case 4: { uint32_t v; memcpy(&v, p, 4); return v; }
    case 8: { uint64_t v; memcpy(&v, p, 8); return v; }
    default: return 0;
    }
}

int x86_decode(const uint8_t *code, size_t max_len, x86_insn_t *out) {
    memset(out, 0, sizeof(*out));
    if (!code || max_len == 0) return 0;

    size_t limit = max_len < 15 ? max_len : 15;
    size_t pos = 0;

    /* 1. Legacy prefixes and REX (REX only applies if immediately preceding opcode/escape) */
    while (pos < limit) {
        uint8_t b = code[pos];
        if (b >= 0x40 && b <= 0x4F) {
            out->rex = b;
            out->rex_w = (b >> 3) & 1;
            out->rex_r = (b >> 2) & 1;
            out->rex_x = (b >> 1) & 1;
            out->rex_b = b & 1;
            pos++;
            continue;
        }
        int is_pref = 1;
        switch (b) {
        case 0x66: out->has_66 = 1; break;
        case 0x67: out->has_67 = 1; break;
        case 0xF0: out->has_lock = 1; break;
        case 0xF2: out->has_f2 = 1; break;
        case 0xF3: out->has_f3 = 1; break;
        case 0x2E: case 0x36: case 0x3E: case 0x26: case 0x64: case 0x65:
            out->seg_prefix = b; break;
        default:
            is_pref = 0; break;
        }
        if (!is_pref) break;
        /* A legacy prefix after REX nullifies the earlier REX per Intel SDM */
        out->rex = out->rex_w = out->rex_r = out->rex_x = out->rex_b = 0;
        pos++;
    }
    if (pos >= limit) return 0;

    uint8_t flags = 0;

    /* 2. VEX / EVEX / Opcode */
    if (code[pos] == 0xC5) {
        /* 2-byte VEX: illegal if preceded by 66, F2, F3, LOCK, or REX */
        if (out->has_66 || out->has_f2 || out->has_f3 || out->has_lock || out->rex)
            return 0;
        if (pos + 2 >= limit) return 0;
        uint8_t b1 = code[pos + 1];
        out->is_vex = 1;
        out->vex_r = (~b1 >> 7) & 1;
        out->vex_vvvv = (~b1 >> 3) & 0x0F;
        out->vex_l = (b1 >> 2) & 1;
        out->vex_pp = b1 & 3;
        out->vex_map = 1;
        out->opcode_map = 1;
        pos += 2;
        out->opcode = code[pos++];
        flags = op2_flags(out->opcode);
    } else if (code[pos] == 0xC4) {
        /* 3-byte VEX: illegal if preceded by 66, F2, F3, LOCK, or REX */
        if (out->has_66 || out->has_f2 || out->has_f3 || out->has_lock || out->rex)
            return 0;
        if (pos + 3 >= limit) return 0;
        uint8_t b1 = code[pos + 1];
        uint8_t b2 = code[pos + 2];
        out->is_vex = 1;
        out->vex_r = (~b1 >> 7) & 1;
        out->vex_x = (~b1 >> 6) & 1;
        out->vex_b = (~b1 >> 5) & 1;
        out->vex_map = b1 & 0x1F;
        out->vex_w = (b2 >> 7) & 1;
        out->vex_vvvv = (~b2 >> 3) & 0x0F;
        out->vex_l = (b2 >> 2) & 1;
        out->vex_pp = b2 & 3;
        if (out->vex_map < 1 || out->vex_map > 3) return 0;
        out->opcode_map = out->vex_map;
        pos += 3;
        out->opcode = code[pos++];
        if (out->opcode_map == 1) flags = op2_flags(out->opcode);
        else if (out->opcode_map == 2) flags = F_MODRM;
        else flags = F_MODRM | F_IMM8;
    } else if (code[pos] == 0x62) {
        /* 4-byte EVEX */
        if (out->has_66 || out->has_f2 || out->has_f3 || out->has_lock || out->rex)
            return 0;
        if (pos + 4 >= limit) return 0;
        uint8_t p0 = code[pos + 1];
        uint8_t p1 = code[pos + 2];
        uint8_t p2 = code[pos + 3];
        if ((p0 & 0x0C) != 0) return 0;
        if ((p1 & 0x04) != 0x04) return 0;
        out->is_evex = 1;
        out->vex_map = p0 & 3;
        if (out->vex_map < 1 || out->vex_map > 3) return 0;
        out->vex_r = (~p0 >> 7) & 1;
        out->vex_x = (~p0 >> 6) & 1;
        out->vex_b = (~p0 >> 5) & 1;
        out->vex_w = (p1 >> 7) & 1;
        out->vex_vvvv = (~p1 >> 3) & 0x0F;
        out->vex_pp = p1 & 3;
        out->vex_l = (p2 >> 5) & 3;
        out->opcode_map = out->vex_map;
        pos += 4;
        out->opcode = code[pos++];
        if (out->opcode_map == 1) flags = op2_flags(out->opcode);
        else if (out->opcode_map == 2) flags = F_MODRM;
        else flags = F_MODRM | F_IMM8;
    } else {
        uint8_t op = code[pos++];
        if (op == 0x0F) {
            if (pos >= limit) return 0;
            uint8_t op2 = code[pos++];
            if (op2 == 0x38) {
                if (pos >= limit) return 0;
                out->opcode_map = 2;
                out->opcode = code[pos++];
                flags = F_MODRM;
            } else if (op2 == 0x3A) {
                if (pos >= limit) return 0;
                out->opcode_map = 3;
                out->opcode = code[pos++];
                flags = F_MODRM | F_IMM8;
            } else if (op2 == 0x0F) {
                out->opcode_map = 1;
                out->opcode = 0x0F;
                out->is_3dnow = 1;
                flags = F_MODRM | F_IMM8;
            } else {
                out->opcode_map = 1;
                out->opcode = op2;
                flags = op2_flags(op2);
            }
        } else {
            out->opcode_map = 0;
            out->opcode = op;
            flags = op1_flags[op];
            if (flags == F_INV64) return 0;
        }
    }

    /* 3. ModRM + SIB + displacement */
    if (flags & F_MODRM) {
        if (pos >= limit) return 0;
        uint8_t modrm = code[pos++];
        out->has_modrm = 1;
        out->modrm = modrm;
        out->mod = (modrm >> 6) & 3;
        out->reg = (modrm >> 3) & 7;
        out->rm = modrm & 7;

        if (out->mod != 3) {
            if (out->rm == 4) {
                if (pos >= limit) return 0;
                uint8_t sib = code[pos++];
                out->has_sib = 1;
                out->sib = sib;
                out->sib_scale = (sib >> 6) & 3;
                out->sib_index = (sib >> 3) & 7;
                out->sib_base = sib & 7;
            }
            if (out->mod == 0) {
                if (out->rm == 5 || (out->has_sib && out->sib_base == 5)) {
                    out->disp_size = 4;
                }
            } else if (out->mod == 1) {
                out->disp_size = 1;
            } else if (out->mod == 2) {
                out->disp_size = 4;
            }
            if (out->disp_size > 0) {
                if (pos + out->disp_size > limit) return 0;
                out->disp = read_signed(code + pos, out->disp_size);
                pos += out->disp_size;
            }
        }

        /* Special case: F6/F7 /0 and /1 have immediate operand */
        if (!out->is_vex && !out->is_evex && out->opcode_map == 0) {
            if (out->opcode == 0xF6 && (out->reg == 0 || out->reg == 1)) {
                flags |= F_IMM8;
            } else if (out->opcode == 0xF7 && (out->reg == 0 || out->reg == 1)) {
                flags |= F_IMMZ;
            }
        }
    }

    /* 4. Immediate / moffs / rel */
    uint8_t imm_sz = 0;
    if (flags & F_MOFFS) {
        imm_sz = out->has_67 ? 4 : 8;
    } else if (flags & F_REL8) {
        imm_sz = 1;
    } else if (flags & F_RELZ) {
        imm_sz = 4;
    } else if (flags & F_IMMV) {
        if (out->rex_w) imm_sz = 8;
        else if (out->has_66) imm_sz = 2;
        else imm_sz = 4;
    } else if (flags & F_IMMZ) {
        if (out->has_66 && !out->rex_w) imm_sz = 2;
        else imm_sz = 4;
    } else if (flags & F_IMM16) {
        imm_sz = 2;
    } else if (flags & F_IMM8) {
        imm_sz = 1;
    }

    /* ENTER (C8): imm16 + imm8 = 3 bytes */
    if (!out->is_vex && !out->is_evex && out->opcode_map == 0 && out->opcode == 0xC8) {
        imm_sz = 3;
    }

    if (imm_sz > 0) {
        if (pos + imm_sz > limit) return 0;
        out->imm_offset = (uint8_t)pos;
        out->imm_size = imm_sz;
        if (imm_sz == 3) {
            out->imm = read_unsigned(code + pos, 2) | ((uint64_t)code[pos + 2] << 16);
        } else {
            out->imm = read_unsigned(code + pos, imm_sz);
        }
        pos += imm_sz;
    }

    out->len = (uint8_t)pos;
    return (int)pos;
}

x86_isa_cat_t x86_classify(const x86_insn_t *i) {
    if (!i || i->len == 0) return ISA_BASE;
    if (i->is_evex) return ISA_EVEX;

    if (!i->is_vex) {
        if (i->opcode_map == 1 && i->opcode == 0xA2 && !i->has_lock)
            return ISA_CPUID;
        if (i->opcode_map == 1 && i->opcode == 0xBD && i->has_f3 && !i->has_lock)
            return ISA_LZCNT;
        if (i->opcode_map == 2 && (i->opcode == 0xF0 || i->opcode == 0xF1) &&
            !i->has_f2 && !i->has_f3 && !i->has_lock && i->has_modrm && i->mod != 3)
            return ISA_MOVBE;
        return ISA_BASE;
    }

    /* VEX-encoded instructions */
    uint8_t map = i->vex_map;
    uint8_t pp = i->vex_pp;
    uint8_t op = i->opcode;
    uint8_t L = i->vex_l;
    uint8_t W = i->vex_w;

    if (map == 1) {
        if (L == 1 && pp == 1) {
            if (op == 0x71 || op == 0x72) {
                if (i->mod == 3 && (i->reg == 2 || i->reg == 4 || i->reg == 6))
                    return ISA_AVX2;
                return ISA_BASE;
            }
            if (op == 0x73) {
                if (i->mod == 3 && (i->reg == 2 || i->reg == 3 || i->reg == 6 || i->reg == 7))
                    return ISA_AVX2;
                return ISA_BASE;
            }
            if (op == 0xD7) {
                return (i->mod == 3) ? ISA_AVX2 : ISA_BASE;
            }
            if ((op >= 0x60 && op <= 0x6D) ||
                op == 0x70 ||
                (op >= 0x74 && op <= 0x76) ||
                (op >= 0xD1 && op <= 0xD5) ||
                (op >= 0xD8 && op <= 0xDF) ||
                (op >= 0xE0 && op <= 0xE5) ||
                (op >= 0xE8 && op <= 0xEF) ||
                (op >= 0xF1 && op <= 0xF6) ||
                (op >= 0xF8 && op <= 0xFE))
                return ISA_AVX2;
        }
        if (L == 1 && (pp == 2 || pp == 3) && op == 0x70) {
            /* VPSHUFHW / VPSHUFLW */
            return ISA_AVX2;
        }
        return ISA_BASE;
    }

    if (map == 2) {
        /* BMI1 (all require L == 0) */
        if (L == 0 && pp == 0) {
            if (op == 0xF2 || op == 0xF7) return ISA_BMI1;
            if (op == 0xF3 && i->reg >= 1 && i->reg <= 3) return ISA_BMI1;
        }

        /* BMI2 (all require L == 0) */
        if (L == 0) {
            if (op == 0xF5 && (pp == 0 || pp == 2 || pp == 3)) return ISA_BMI2;
            if (op == 0xF6 && pp == 3) return ISA_BMI2;
            if (op == 0xF7 && (pp == 1 || pp == 2 || pp == 3)) return ISA_BMI2;
        }

        if (pp == 1) {
            /* FMA3 */
            if ((op >= 0x96 && op <= 0x9F) ||
                (op >= 0xA6 && op <= 0xAF) ||
                (op >= 0xB6 && op <= 0xBF))
                return ISA_FMA3;

            /* AVX2 (L=0 and L=1) */
            switch (op) {
            case 0x45: case 0x47:            /* VPSRLVD/Q, VPSLLVD/Q */
                return ISA_AVX2;
            case 0x46:                       /* VPSRAVD (W=0 only in AVX2) */
                return (W == 0) ? ISA_AVX2 : ISA_BASE;
            case 0x58: case 0x59:            /* VPBROADCASTD/Q (W=0) */
            case 0x78: case 0x79:            /* VPBROADCASTB/W (W=0) */
                return (W == 0) ? ISA_AVX2 : ISA_BASE;
            case 0x8C: case 0x8E:            /* VPMASKMOVD/Q (mem only) */
                return (i->mod != 3) ? ISA_AVX2 : ISA_BASE;
            case 0x90: case 0x91:            /* VPGATHERD/Q (VSIB mem only) */
            case 0x92: case 0x93:            /* VGATHERDP/QP (VSIB mem only) */
                return (i->mod != 3 && i->has_sib) ? ISA_AVX2 : ISA_BASE;
            case 0x18: /* VBROADCASTSS: reg-reg is AVX2 (L=0/1, W=0), mem is AVX1 */
                if (W == 0 && i->mod == 3) return ISA_AVX2;
                break;
            case 0x19: /* VBROADCASTSD: reg-reg is AVX2 (L=1, W=0), mem is AVX1 */
                if (L == 1 && W == 0 && i->mod == 3) return ISA_AVX2;
                break;
            case 0x16: case 0x36: /* VPERMPS/VPERMD (L=1, W=0) */
                if (L == 1 && W == 0) return ISA_AVX2;
                break;
            case 0x5A: /* VBROADCASTI128 (L=1, W=0, mem only) */
                if (L == 1 && W == 0 && i->mod != 3) return ISA_AVX2;
                break;
            case 0x2A: /* VMOVNTDQA (L=1, mem only) */
                if (L == 1 && i->mod != 3) return ISA_AVX2;
                break;
            default:
                break;
            }

            /* AVX2 L=1 lane-wise & widen */
            if (L == 1) {
                if ((op >= 0x00 && op <= 0x0B) ||
                    (op >= 0x1C && op <= 0x1E) ||
                    (op >= 0x20 && op <= 0x25) ||
                    op == 0x28 || op == 0x29 || op == 0x2B ||
                    (op >= 0x30 && op <= 0x35) ||
                    (op >= 0x37 && op <= 0x40))
                    return ISA_AVX2;
            }
        }
        return ISA_BASE;
    }

    if (map == 3) {
        /* BMI2 RORX (L == 0) */
        if (L == 0 && pp == 3 && op == 0xF0)
            return ISA_BMI2;

        if (pp == 1) {
            if (op == 0x02) return (W == 0) ? ISA_AVX2 : ISA_BASE; /* VPBLENDD L=0/1, W=0 */
            if (L == 1) {
                switch (op) {
                case 0x00: case 0x01: /* VPERMQ/VPERMPD (W=1) */
                    return (W == 1) ? ISA_AVX2 : ISA_BASE;
                case 0x38: case 0x39: case 0x46: /* VINSERTI128/VEXTRACTI128/VPERM2I128 (W=0) */
                    return (W == 0) ? ISA_AVX2 : ISA_BASE;
                case 0x0E: case 0x0F: /* VPBLENDW/VPALIGNR */
                case 0x42: case 0x4C: /* VMPSADBW/VPBLENDVB */
                    return ISA_AVX2;
                default:
                    break;
                }
            }
        }
        return ISA_BASE;
    }

    return ISA_BASE;
}

const char *x86_isa_name(x86_isa_cat_t cat) {
    switch (cat) {
    case ISA_CPUID: return "CPUID";
    case ISA_AVX2:  return "AVX2";
    case ISA_FMA3:  return "FMA3";
    case ISA_BMI1:  return "BMI1";
    case ISA_BMI2:  return "BMI2";
    case ISA_MOVBE: return "MOVBE";
    case ISA_EVEX:  return "AVX-512";
    case ISA_LZCNT: return "LZCNT";
    default:        return "BASE";
    }
}

static const char *map1_name(uint8_t op, uint8_t pp, uint8_t reg) {
    if (pp == 2 && op == 0x70) return "vpshufhw";
    if (pp == 3 && op == 0x70) return "vpshuflw";
    switch (op) {
    case 0x60: return "vpunpcklbw";
    case 0x61: return "vpunpcklwd";
    case 0x62: return "vpunpckldq";
    case 0x63: return "vpacksswb";
    case 0x64: return "vpcmpgtb";
    case 0x65: return "vpcmpgtw";
    case 0x66: return "vpcmpgtd";
    case 0x67: return "vpackuswb";
    case 0x68: return "vpunpckhbw";
    case 0x69: return "vpunpckhwd";
    case 0x6A: return "vpunpckhdq";
    case 0x6B: return "vpackssdw";
    case 0x6C: return "vpunpcklqdq";
    case 0x6D: return "vpunpckhqdq";
    case 0x70: return "vpshufd";
    case 0x71: return (reg == 2) ? "vpsrlw" : (reg == 4) ? "vpsraw" : (reg == 6) ? "vpsllw" : "vshiftw";
    case 0x72: return (reg == 2) ? "vpsrld" : (reg == 4) ? "vpsrad" : (reg == 6) ? "vpslld" : "vshiftd";
    case 0x73: return (reg == 2) ? "vpsrlq" : (reg == 3) ? "vpsrldq" : (reg == 6) ? "vpsllq" : (reg == 7) ? "vpslldq" : "vshiftq";
    case 0x74: return "vpcmpeqb";
    case 0x75: return "vpcmpeqw";
    case 0x76: return "vpcmpeqd";
    case 0xD1: return "vpsrlw";
    case 0xD2: return "vpsrld";
    case 0xD3: return "vpsrlq";
    case 0xD4: return "vpaddq";
    case 0xD5: return "vpmullw";
    case 0xD7: return "vpmovmskb";
    case 0xD8: return "vpsubusb";
    case 0xD9: return "vpsubusw";
    case 0xDA: return "vpminub";
    case 0xDB: return "vpand";
    case 0xDC: return "vpaddusb";
    case 0xDD: return "vpaddusw";
    case 0xDE: return "vpmaxub";
    case 0xDF: return "vpandn";
    case 0xE0: return "vpavgb";
    case 0xE1: return "vpsraw";
    case 0xE2: return "vpsrad";
    case 0xE3: return "vpavgw";
    case 0xE4: return "vpmulhuw";
    case 0xE5: return "vpmulhw";
    case 0xE8: return "vpsubsb";
    case 0xE9: return "vpsubsw";
    case 0xEA: return "vpminsw";
    case 0xEB: return "vpor";
    case 0xEC: return "vpaddsb";
    case 0xED: return "vpaddsw";
    case 0xEE: return "vpmaxsw";
    case 0xEF: return "vpxor";
    case 0xF1: return "vpsllw";
    case 0xF2: return "vpslld";
    case 0xF3: return "vpsllq";
    case 0xF4: return "vpmuludq";
    case 0xF5: return "vpmaddwd";
    case 0xF6: return "vpsadbw";
    case 0xF8: return "vpsubb";
    case 0xF9: return "vpsubw";
    case 0xFA: return "vpsubd";
    case 0xFB: return "vpsubq";
    case 0xFC: return "vpaddb";
    case 0xFD: return "vpaddw";
    case 0xFE: return "vpaddd";
    default: return "avx2_0f";
    }
}

static const char *map2_name(const x86_insn_t *i) {
    uint8_t op = i->opcode, pp = i->vex_pp, w = i->vex_w;
    if (pp == 0) {
        if (op == 0xF2) return "andn";
        if (op == 0xF3) return (i->reg == 1) ? "blsr" : (i->reg == 2) ? "blsmsk" : (i->reg == 3) ? "blsi" : "bmi1_f3";
        if (op == 0xF5) return "bzhi";
        if (op == 0xF7) return "bextr";
    }
    if (op == 0xF5) return (pp == 2) ? "pext" : "pdep";
    if (op == 0xF6) return "mulx";
    if (op == 0xF7) return (pp == 1) ? "shlx" : (pp == 2) ? "sarx" : "shrx";

    switch (op) {
    case 0x00: return "vpshufb";
    case 0x01: return "vphaddw";
    case 0x02: return "vphaddd";
    case 0x03: return "vphaddsw";
    case 0x04: return "vpmaddubsw";
    case 0x05: return "vphsubw";
    case 0x06: return "vphsubd";
    case 0x07: return "vphsubsw";
    case 0x08: return "vpsignb";
    case 0x09: return "vpsignw";
    case 0x0A: return "vpsignd";
    case 0x0B: return "vpmulhrsw";
    case 0x16: return "vpermps";
    case 0x18: return "vbroadcastss";
    case 0x19: return "vbroadcastsd";
    case 0x1C: return "vpabsb";
    case 0x1D: return "vpabsw";
    case 0x1E: return "vpabsd";
    case 0x20: return "vpmovsxbw";
    case 0x21: return "vpmovsxbd";
    case 0x22: return "vpmovsxbq";
    case 0x23: return "vpmovsxwd";
    case 0x24: return "vpmovsxwq";
    case 0x25: return "vpmovsxdq";
    case 0x28: return "vpmuldq";
    case 0x29: return "vpcmpeqq";
    case 0x2A: return "vmovntdqa";
    case 0x2B: return "vpackusdw";
    case 0x30: return "vpmovzxbw";
    case 0x31: return "vpmovzxbd";
    case 0x32: return "vpmovzxbq";
    case 0x33: return "vpmovzxwd";
    case 0x34: return "vpmovzxwq";
    case 0x35: return "vpmovzxdq";
    case 0x36: return "vpermd";
    case 0x37: return "vpcmpgtq";
    case 0x38: return "vpminsb";
    case 0x39: return "vpminsd";
    case 0x3A: return "vpminuw";
    case 0x3B: return "vpminud";
    case 0x3C: return "vpmaxsb";
    case 0x3D: return "vpmaxsd";
    case 0x3E: return "vpmaxuw";
    case 0x3F: return "vpmaxud";
    case 0x40: return "vpmulld";
    case 0x45: return w ? "vpsrlvq" : "vpsrlvd";
    case 0x46: return "vpsravd";
    case 0x47: return w ? "vpsllvq" : "vpsllvd";
    case 0x58: return "vpbroadcastd";
    case 0x59: return "vpbroadcastq";
    case 0x5A: return "vbroadcasti128";
    case 0x78: return "vpbroadcastb";
    case 0x79: return "vpbroadcastw";
    case 0x8C: return w ? "vpmaskmovq" : "vpmaskmovd";
    case 0x8E: return w ? "vpmaskmovq" : "vpmaskmovd";
    case 0x90: return w ? "vpgatherdq" : "vpgatherdd";
    case 0x91: return w ? "vpgatherqq" : "vpgatherqd";
    case 0x92: return w ? "vgatherdpd" : "vgatherdps";
    case 0x93: return w ? "vgatherqpd" : "vgatherqps";
    /* FMA3 */
    case 0x96: return w ? "vfmaddsub132pd" : "vfmaddsub132ps";
    case 0x97: return w ? "vfmsubadd132pd" : "vfmsubadd132ps";
    case 0x98: return w ? "vfmadd132pd" : "vfmadd132ps";
    case 0x99: return w ? "vfmadd132sd" : "vfmadd132ss";
    case 0x9A: return w ? "vfmsub132pd" : "vfmsub132ps";
    case 0x9B: return w ? "vfmsub132sd" : "vfmsub132ss";
    case 0x9C: return w ? "vfnmadd132pd" : "vfnmadd132ps";
    case 0x9D: return w ? "vfnmadd132sd" : "vfnmadd132ss";
    case 0x9E: return w ? "vfnmsub132pd" : "vfnmsub132ps";
    case 0x9F: return w ? "vfnmsub132sd" : "vfnmsub132ss";
    case 0xA6: return w ? "vfmaddsub213pd" : "vfmaddsub213ps";
    case 0xA7: return w ? "vfmsubadd213pd" : "vfmsubadd213ps";
    case 0xA8: return w ? "vfmadd213pd" : "vfmadd213ps";
    case 0xA9: return w ? "vfmadd213sd" : "vfmadd213ss";
    case 0xAA: return w ? "vfmsub213pd" : "vfmsub213ps";
    case 0xAB: return w ? "vfmsub213sd" : "vfmsub213ss";
    case 0xAC: return w ? "vfnmadd213pd" : "vfnmadd213ps";
    case 0xAD: return w ? "vfnmadd213sd" : "vfnmadd213ss";
    case 0xAE: return w ? "vfnmsub213pd" : "vfnmsub213ps";
    case 0xAF: return w ? "vfnmsub213sd" : "vfnmsub213ss";
    case 0xB6: return w ? "vfmaddsub231pd" : "vfmaddsub231ps";
    case 0xB7: return w ? "vfmsubadd231pd" : "vfmsubadd231ps";
    case 0xB8: return w ? "vfmadd231pd" : "vfmadd231ps";
    case 0xB9: return w ? "vfmadd231sd" : "vfmadd231ss";
    case 0xBA: return w ? "vfmsub231pd" : "vfmsub231ps";
    case 0xBB: return w ? "vfmsub231sd" : "vfmsub231ss";
    case 0xBC: return w ? "vfnmadd231pd" : "vfnmadd231ps";
    case 0xBD: return w ? "vfnmadd231sd" : "vfnmadd231ss";
    case 0xBE: return w ? "vfnmsub231pd" : "vfnmsub231ps";
    case 0xBF: return w ? "vfnmsub231sd" : "vfnmsub231ss";
    default: return "avx2_0f38";
    }
}

static const char *map3_name(uint8_t op, uint8_t pp) {
    if (pp == 3 && op == 0xF0) return "rorx";
    switch (op) {
    case 0x00: return "vpermq";
    case 0x01: return "vpermpd";
    case 0x02: return "vpblendd";
    case 0x0E: return "vpblendw";
    case 0x0F: return "vpalignr";
    case 0x38: return "vinserti128";
    case 0x39: return "vextracti128";
    case 0x42: return "vmpsadbw";
    case 0x46: return "vperm2i128";
    case 0x4C: return "vpblendvb";
    default: return "avx2_0f3a";
    }
}

void x86_format_mnemonic(const x86_insn_t *i, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    if (!i || i->len == 0) { snprintf(buf, cap, "<invalid>"); return; }

    x86_isa_cat_t cat = x86_classify(i);
    if (cat == ISA_CPUID) { snprintf(buf, cap, "cpuid"); return; }
    if (cat == ISA_LZCNT) { snprintf(buf, cap, "lzcnt r%d, ...", x86_reg_ext(i)); return; }
    if (cat == ISA_MOVBE) {
        snprintf(buf, cap, "movbe %s", (i->opcode == 0xF0) ? "reg, [mem]" : "[mem], reg");
        return;
    }
    if (cat == ISA_EVEX) {
        snprintf(buf, cap, "evex(map=%u op=%02X)", i->vex_map, i->opcode);
        return;
    }
    if (!i->is_vex) {
        snprintf(buf, cap, "op(map=%u op=%02X)", i->opcode_map, i->opcode);
        return;
    }

    const char *mn = "vex";
    if (i->vex_map == 1) mn = map1_name(i->opcode, i->vex_pp, i->reg);
    else if (i->vex_map == 2) mn = map2_name(i);
    else if (i->vex_map == 3) mn = map3_name(i->opcode, i->vex_pp);

    int dst = x86_reg_ext(i);
    int v = i->vex_vvvv;
    int rm = x86_rm_ext(i);
    const char *vr = i->vex_l ? "ymm" : "xmm";

    if (cat == ISA_BMI1) {
        int bdst = (i->opcode == 0xF3) ? v : dst;
        snprintf(buf, cap, "%s r%d, ...", mn, bdst);
        return;
    }
    if (cat == ISA_BMI2) {
        snprintf(buf, cap, "%s r%d, ...", mn, dst);
        return;
    }

    if (i->has_modrm && i->mod == 3) {
        if (i->vex_map == 1 && (i->opcode == 0x71 || i->opcode == 0x72 || i->opcode == 0x73)) {
            snprintf(buf, cap, "%s %s%d, %s%d, 0x%llx", mn, vr, v, vr, rm, (unsigned long long)i->imm);
        } else if (i->vex_map == 1 && i->opcode == 0xD7) {
            snprintf(buf, cap, "%s r%d, %s%d", mn, dst, vr, rm);
        } else if (i->vex_map == 3 && i->opcode == 0x39) {
            snprintf(buf, cap, "%s xmm%d, ymm%d, 0x%llx", mn, rm, dst, (unsigned long long)i->imm);
        } else if (i->imm_size) {
            snprintf(buf, cap, "%s %s%d, %s%d, %s%d, 0x%llx", mn, vr, dst, vr, v, vr, rm, (unsigned long long)i->imm);
        } else {
            snprintf(buf, cap, "%s %s%d, %s%d, %s%d", mn, vr, dst, vr, v, vr, rm);
        }
    } else if (i->has_modrm) {
        if (i->vex_map == 3 && i->opcode == 0x39) {
            snprintf(buf, cap, "%s [mem], ymm%d, 0x%llx", mn, dst, (unsigned long long)i->imm);
        } else if (i->imm_size) {
            snprintf(buf, cap, "%s %s%d, %s%d, [mem], 0x%llx", mn, vr, dst, vr, v, (unsigned long long)i->imm);
        } else {
            snprintf(buf, cap, "%s %s%d, %s%d, [mem]", mn, vr, dst, vr, v);
        }
    } else {
        snprintf(buf, cap, "%s", mn);
    }
}

void x86_format_avx1_translation(const x86_insn_t *i, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    if (!i || i->len == 0) { snprintf(buf, cap, "invalid instruction"); return; }

    x86_isa_cat_t cat = x86_classify(i);
    if (cat == ISA_CPUID) {
        snprintf(buf, cap, "Patched to UD2 (0F 0B); VEH executes real CPUID and ORs in FMA3/MOVBE/BMI1/BMI2/AVX2 bits");
        return;
    }
    if (cat == ISA_LZCNT) {
        snprintf(buf, cap, "Executes as BSR on Ivy Bridge without #UD (note: differs from LZCNT); CPUID.LZCNT left unspoofed");
        return;
    }
    if (cat == ISA_MOVBE) {
        snprintf(buf, cap, "Scalar load/store + BSWAP16/32/64");
        return;
    }
    if (cat == ISA_BMI1 || cat == ISA_BMI2) {
        snprintf(buf, cap, "Emulated via Ivy Bridge scalar integer ALU ops with exact EFlags preservation/update");
        return;
    }
    if (cat == ISA_FMA3) {
        const char *mn = map2_name(i);
        snprintf(buf, cap, "%s -> AVX1 256-bit double-precision SIMD FMA (f32) / IEEE-754 exact fma() (f64)", mn);
        return;
    }
    if (cat == ISA_AVX2) {
        int dst = x86_reg_ext(i);
        int v = i->vex_vvvv;
        int rm = x86_rm_ext(i);
        const char *mn = (i->vex_map == 1) ? map1_name(i->opcode, i->vex_pp, i->reg)
                       : (i->vex_map == 2) ? map2_name(i)
                       : map3_name(i->opcode, i->vex_pp);
        if (i->vex_map == 1 && i->vex_l == 1) {
            if (i->has_modrm && i->mod == 3) {
                snprintf(buf, cap,
                    "vextractf128 xmm_lo1, ymm%d, 0; vextractf128 xmm_hi1, ymm%d, 1; "
                    "%s xmm_lo, xmm_lo1, ymm%d.lo; %s xmm_hi, xmm_hi1, ymm%d.hi; "
                    "vinsertf128 ymm%d, xmm_lo, xmm_hi, 1  (AVX1 + SSE4.2)",
                    v, v, mn, rm, mn, rm, dst);
            } else {
                snprintf(buf, cap,
                    "Split ymm%d and [mem] into two 128-bit halves; run 128-bit %s on lo & hi lanes; "
                    "reassemble into ymm%d (AVX1 + SSE4.2)",
                    v, mn, dst);
            }
            return;
        }
        if (i->vex_map == 2 && (i->opcode == 0x90 || i->opcode == 0x91 || i->opcode == 0x92 || i->opcode == 0x93)) {
            snprintf(buf, cap, "%s -> Per-lane VSIB masked scalar gather (skip faulting lanes where mask sign=0), zero mask ymm%d", mn, v);
            return;
        }
        if (i->vex_map == 2 && (i->opcode == 0x8C || i->opcode == 0x8E)) {
            snprintf(buf, cap, "%s -> Per-lane masked scalar load/store (skip memory access when mask sign=0)", mn);
            return;
        }
        if (i->vex_map == 2 && (i->opcode == 0x58 || i->opcode == 0x59 || i->opcode == 0x78 || i->opcode == 0x79 || i->opcode == 0x18 || i->opcode == 0x19 || i->opcode == 0x5A)) {
            snprintf(buf, cap, "%s -> Replicate scalar/128-bit element into all lanes of %s%d", mn, i->vex_l ? "ymm" : "xmm", dst);
            return;
        }
        if (i->vex_map == 2 && (i->opcode == 0x16 || i->opcode == 0x36)) {
            snprintf(buf, cap, "%s -> Cross-lane 32-bit element gather from ymm%d indexed by ymm%d[2:0] into ymm%d", mn, rm, v, dst);
            return;
        }
        if (i->vex_map == 3 && (i->opcode == 0x38 || i->opcode == 0x39 || i->opcode == 0x46)) {
            snprintf(buf, cap, "%s -> AVX1 float-domain equivalent (vinsertf128/vextractf128/vperm2f128)", mn);
            return;
        }
        snprintf(buf, cap, "%s -> Split 128-bit lanes and execute via Ivy Bridge AVX1/SSE4.2/scalar ops", mn);
        return;
    }
    snprintf(buf, cap, "Already natively supported on Intel Ivy Bridge (no translation needed)");
}
