# Own JIT for the G6: programs written while the model loads
No compiler: the host writes the NPU's instructions itself (packet encoders: FreeTPU, Apache-2.0) and starts them at once.
- `g6_gemm_plan.h`, `g6_gemm_pack.h`, `g6_gemm_gen.hpp`: matrix block for any rows x K x N in 4 and 2 bits, with the weight packer in C.
- `rows.hpp`: steps between the matrices for 16 rows, one row per tile: add (exact), multiply, SiLU(g) x u, sum of squares, x * w * r, position rotation, and attention with the heads side by side (scores, p x v).
- `elem.hpp`: the first version of the simple steps, any 32,768 values.
- `prog.hpp`, `g6_jit.h`: collect blocks and write them as one program. `jit_p0.c`: the control-core loop that works through a list of blocks and simple steps in one NPU call, made once by `build_p0.sh`.
- Still from a compiled program: the start-up code and the description file (`kernels/exprot_m16`).

Checked 2026-12-28 on a Pixel 11 Pro XL, 0 crashes: `tests/jit_test.cpp` (7 matrix shapes in 4 and 2 bits, off by 2.8e-4, with and without root), `tests/jit_rows_test.cpp` (every row block with zeros and tiny values in the data, off by 4.2e-4 at most).
Times by the clock, 16 rows x 2,048: 5 to 10 us per block, attention products for 32 heads x 16 words 9.5 us each. (The cycle counter of the control core stands still while it waits for the matrix part; the cycle numbers in the first commits are too low.)

**When an instruction adds up (reduction loop), mode bit 2219 must be 0.** With it, a zero or a 16-bit number below 2^-14 is read as about 1 and damages the value four places on. Random test data hides this: always put zeros and tiny values into the tests.
