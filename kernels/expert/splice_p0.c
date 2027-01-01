/* splice_p0.c — Pure-C RV64 p0.bin symbol inspector & cave splicer (zero Python).
 * Modes:
 *   splice_p0 inspect <p0.bin>
 *       Prints shell-eval'able vars: HOOK=0x... RET=0x... FLUSH=0x... CAVE=0x... ROOM=...
 *   splice_p0 patch <src_p0.bin> <dst_p0.bin> <cave_addr_hex> <code.bin> [hook_addr_hex]
 *       Copies src_p0.bin -> dst_p0.bin, writes code.bin at cave_addr, and if hook_addr_hex
 *       is provided (and non-zero), writes `jal x0, (cave_addr - hook_addr)` at hook_addr.
 *   splice_p0 extend <src_p0.bin> <dst_p0.bin> <code.bin>
 *       Puts more control-core code behind the shell, at 0x36000, up to 32 KB. The start-up code splits the memory into parts and locks that: below 0x80000000 rwx, code r-x, constants r--, everything else rw-. So its
 *       function is replaced (rules below): code and constants r-x, data rw-, the new code r-x, everything else rw-. The file grows to 0x3e000 bytes.
 *       Why not run code from an input buffer: the core guesses where jumps go and keeps only the low 21 bits of the target. Code that lies in another 2 MB than the shell makes it fetch from addresses where nothing is mapped,
 *       and its bus error alarm then stops the program, now and then, at any step (2026-12-31; "fault ... not mapped" in dmesg).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *slurp(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    if (fseek(f, 0, SEEK_END) != 0) { perror(path); exit(1); }
    long sz = ftell(f);
    if (sz < 0) { perror(path); exit(1); }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)(sz ? sz : 1));
    if (!buf) { fprintf(stderr, "OOM\n"); exit(1); }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { perror(path); exit(1); }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static void spit(const char *path, const uint8_t *buf, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(buf, 1, len, f) != len || fclose(f) != 0) { perror(path); exit(1); }
}

static int do_inspect(const char *p0_path) {
    size_t n = 0;
    uint8_t *p0 = slurp(p0_path, &n);
    if (n < 0x18000) { fprintf(stderr, "splice_p0: p0.bin too small (%zu)\n", n); return 1; }

    /* Pattern immediately before hook:
     * sd s1, 48(sp); sd s2, 56(sp); c.addi4spn a1, sp, 48; c.addi4spn a4, sp, 56 */
    static const uint8_t H[8] = { 0x26, 0xf8, 0x4a, 0xfc, 0x0c, 0x18, 0x38, 0x18 };
    uint32_t hook = 0;
    int hhits = 0;
    for (size_t i = 0x8000; i + 24 <= n && i < 0xc000; ++i) {
        if (memcmp(p0 + i, H, sizeof H) == 0) { hook = (uint32_t)(i + 8); ++hhits; }
    }
    if (hhits != 1) { fprintf(stderr, "splice_p0: hook pattern found %d times\n", hhits); return 1; }
    uint32_t ret = hook + 14; /* 4B hook + 2B sd s0 + 4B jal fill + 4B jal sync */

    /* D-cache flush helper signature (lui a2, 0x10104; fence; add a1, a1, a0) */
    static const uint8_t FL[10] = { 0x37, 0x46, 0x10, 0x10, 0x0f, 0x00, 0xf0, 0x0f, 0xaa, 0x95 };
    uint32_t flush = 0;
    for (size_t i = 0x9100; i + 16 <= n && i < 0xa000; ++i) {
        if (memcmp(p0 + i, FL, sizeof FL) == 0) { flush = (uint32_t)i; break; }
    }
    if (!flush) {
        for (size_t i = 0x8000; i + 16 <= n && i < 0xa000; ++i) {
            if (memcmp(p0 + i, FL, sizeof FL) == 0) { flush = (uint32_t)i; break; }
        }
    }
    if (!flush) { fprintf(stderr, "splice_p0: dcache_flush not found\n"); return 1; }

    /* Verify standard DIVE helper entry points */
    uint32_t send_chunk = 0x930e, finish = 0x942e, sync = 0x95c4;

    /* If hook is already patched with `jal x0, target`, recover existing cave; else find zero cave in 0x17000..0x18000 */
    uint32_t hw = 0;
    memcpy(&hw, p0 + hook, 4);
    uint32_t cave = 0x17320, room = 2048;
    if ((hw & 0xfff) == 0x06f) {
        /* Already hooked with jal x0: decode target */
        uint32_t imm = ((hw >> 31) & 1u) << 20 | ((hw >> 12) & 0xffu) << 12 |
                       ((hw >> 20) & 1u) << 11 | ((hw >> 21) & 0x3ffu) << 1;
        if (imm & (1u << 20)) imm -= (1u << 21);
        cave = hook + imm;
        room = 0x18000u - cave;
    } else {
        uint32_t best = 0, st = 0, z = 0;
        for (uint32_t a = 0x17000; a < 0x18000; ++a) {
            z = p0[a] ? 0 : z + 1;
            if (z > best) { best = z; st = a - z + 1; }
        }
        cave = (st + 16 + 15) & ~15u;
        if (st + best <= cave) { fprintf(stderr, "splice_p0: no zero cave\n"); return 1; }
        room = st + best - cave;
    }

    printf("HOOK=0x%x\nRET=0x%x\nFLUSH=0x%x\nSEND_CHUNK=0x%x\nFINISH=0x%x\nSYNC=0x%x\nCAVE=0x%x\nROOM=%u\n",
           hook, ret, flush, send_chunk, finish, sync, cave, room);
    free(p0);
    return 0;
}

static int do_patch(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s patch <src_p0> <dst_p0> <cave_hex> <code.bin> [hook_hex]\n", argv[0]);
        return 2;
    }
    size_t n = 0, nc = 0;
    uint8_t *p0 = slurp(argv[2], &n);
    uint8_t *code = slurp(argv[5], &nc);
    uint32_t cave = (uint32_t)strtoul(argv[4], NULL, 0);
    uint32_t hook = (argc >= 7) ? (uint32_t)strtoul(argv[6], NULL, 0) : 0;

    if ((size_t)cave + nc > n || (size_t)cave + nc > 0x18000) {
        fprintf(stderr, "splice_p0: code (%zu B) overflows cave at 0x%x\n", nc, cave);
        return 1;
    }
    memset(p0 + cave, 0, 0x18000u - cave);
    memcpy(p0 + cave, code, nc);

    if (hook != 0) {
        int32_t off = (int32_t)cave - (int32_t)hook;
        uint32_t u = (uint32_t)off;
        uint32_t w = ((u >> 20) & 1u) << 31 |
                     ((u >> 1)  & 0x3ffu) << 21 |
                     ((u >> 11) & 1u) << 20 |
                     ((u >> 12) & 0xffu) << 12 |
                     0x6fu; /* jal x0, off */
        memcpy(p0 + hook, &w, 4);
    }

    spit(argv[3], p0, n);
    free(p0);
    free(code);
    return 0;
}

/* The start-up code's memory rules, ours (clang --target=riscv64 -march=rv64imac_zicsr):
 *   li a0, 0x20000000      # 0x80000000 / 4: below it rwx (registers)
 *   csrw pmpaddr0, a0
 *   li a0, 0x2000d000      # 0x80034000 / 4: code and constants r-x
 *   csrw pmpaddr1, a0
 *   li a0, 0x2000d800      # 0x80036000 / 4: data rw-
 *   csrw pmpaddr2, a0
 *   li a0, 0x2000f800      # 0x8003e000 / 4: our code r-x
 *   csrw pmpaddr3, a0
 *   li a0, 0x420000000     # 0x1080000000 / 4: everything else rw-
 *   csrw pmpaddr4, a0
 *   li a0, 0x8b8d8b8d8f    # the five rules, each locked
 *   csrw pmpcfg0, a0
 *   ret
 */
static const uint8_t PMP[] = { 0x37, 0x05, 0x00, 0x20, 0x73, 0x10, 0x05, 0x3b, 0x37, 0xd5, 0x00, 0x20, 0x73, 0x10, 0x15, 0x3b, 0x37, 0xe5, 0x00, 0x20, 0x13, 0x05, 0x05, 0x80, 0x73, 0x10, 0x25, 0x3b, 0x37, 0x05, 0x01, 0x20, 0x13, 0x05, 0x05, 0x80, 0x73, 0x10, 0x35, 0x3b, 0x13, 0x05, 0x10, 0x02, 0x76, 0x05, 0x73, 0x10, 0x45, 0x3b, 0x37, 0xe5, 0xb8, 0x08, 0x13, 0x05, 0x95, 0x8b, 0x32, 0x05, 0x13, 0x05, 0xf5, 0xd8, 0x73, 0x10, 0x05, 0x3a, 0x82, 0x80 };
static int do_extend(const char *src, const char *dst, const char *code) {
    enum { AT = 0x36000, END = 0x3e000 };
    size_t n = 0, k = 0; uint8_t *p0 = slurp(src, &n), *c = slurp(code, &k); int hits = 0; size_t f = 0;
    static const uint8_t SET0[4] = { 0x73, 0x10, 0x05, 0x3b };                                        /* csrw pmpaddr0, a0 */
    for (size_t i = 64; i + 192 <= n && i < 0x18000; i += 2) if (!memcmp(p0 + i, SET0, 4)) { ++hits; for (size_t b = 2; b <= 64; b += 2) if (p0[i - b] == 0x41 && p0[i - b + 1] == 0x11) { f = i - b; break; } }   /* back to addi sp, sp, -16 */
    if (hits != 1 || !f) { fprintf(stderr, "splice_p0: memory rules found %d times\n", hits); return 1; }
    if (n > AT || k > END - AT) { fprintf(stderr, "splice_p0: shell %zu or code %zu bytes too long\n", n, k); return 1; }
    memcpy(p0 + f, PMP, sizeof PMP);
    uint8_t *o = (uint8_t *)calloc(1, END); if (!o) return 1; memcpy(o, p0, n); memcpy(o + AT, c, k); spit(dst, o, END); free(o); free(p0); free(c); return 0;
}

int main(int argc, char **argv) {
    if (argc >= 5 && strcmp(argv[1], "extend") == 0) return do_extend(argv[2], argv[3], argv[4]);
    if (argc >= 3 && strcmp(argv[1], "inspect") == 0) return do_inspect(argv[2]);
    if (argc >= 6 && strcmp(argv[1], "patch") == 0) return do_patch(argc, argv);
    fprintf(stderr, "usage:\n  %s inspect <p0.bin>\n  %s patch <src_p0> <dst_p0> <cave_hex> <code.bin> [hook_hex]\n", argv[0], argv[0]);
    return 2;
}
