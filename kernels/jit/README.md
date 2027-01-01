# Own JIT for the G6: programs written while the model loads
No compiler: the host writes the NPU's instructions itself (packet encoders: FreeTPU, Apache-2.0) and starts them at once.
- `g6_gemm_plan.h`, `g6_gemm_pack.h`, `g6_gemm_gen.hpp`: matrix block for any rows x K x N in 4 and 2 bits, with the weight packer in C.
  With `group` (`g6_gemm_make_plan_blocks`) it has one scale per 32, 64, 128 .. inputs, as in GGUF files: loop 3 of the multiply instruction writes a partial sum per group, then one parallel dot product over the groups multiplies each with its own fp16 scale and adds up in f32. Same accuracy as with one scale per row (2.8e-4 against float64), 1-bit, ternary and 4-bit weights, up to 12,288 inputs (2027-01-01: `tests/jit_test.cpp`, 10 shapes).
- `rows.hpp`: steps between the matrices for 16 rows, one row per tile: add (exact), multiply, SiLU(g) x u, sum of squares, x * w * r, position rotation, and attention with the heads side by side (scores, p x v).
- The matrix block keeps its raw sums 64 times smaller (`HEADROOM`) until the row scales are applied in f32, because they go through fp16. Starting any block costs about 9,000 control-core cycles, so short rows are cheaper as simple steps.
- `elem.hpp`: the first version of the simple steps, any 32,768 values.
- `prog.hpp`, `g6_jit.h`: collect blocks and write them as one program. `jit_p0.c`: the control-core loop that works through a list of blocks and simple steps in one NPU call, made once by `build_p0.sh`.
- Still from a compiled program: the start-up code and the description file (`kernels/exprot_m16`).

Checked 2026-12-28 on a Pixel 11 Pro XL, 0 crashes: `tests/jit_test.cpp` (7 matrix shapes in 4 and 2 bits, off by 2.8e-4, with and without root), `tests/jit_rows_test.cpp` (every row block with zeros and tiny values in the data, off by 4.2e-4 at most).
Times by the clock, 16 rows x 2,048: 5 to 10 us per block, attention products for 32 heads x 16 words 9.5 us each. (The cycle counter of the control core stands still while it waits for the matrix part; the cycle numbers in the first commits are too low.)

**When an instruction adds up (reduction loop), mode bit 2219 must be 0.** With it, a zero or a 16-bit number below 2^-14 is read as about 1 and damages the value four places on. Random test data hides this: always put zeros and tiny values into the tests.

**The simple steps have 32 KB of their own** (since 2026-12-31), behind the shell's own code. The gap in the shell has room for 3 KB only. The shell's start-up code allows running code only from its own 96 KB, so `splice_p0 extend` replaces the function that sets these memory rules (70 bytes, its text is in `kernels/expert/splice_p0.c`).

Do **not** run control-core code from an input buffer, although the same change would allow it. It works, and then stops now and then, at any step. The core guesses where jumps go and seems to keep only the low 21 bits of a target. Code in another 2 MB than the shell makes it fetch from addresses where nothing is mapped, and its bus error alarm stops the program. `dmesg | grep "not mapped"` shows it even when nothing stops: every fault address was our 2 MB plus an address in the shell.
