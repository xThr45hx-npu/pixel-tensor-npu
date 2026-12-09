# Any model → Tensor NPU, without the LiteRT runtime

**Status:** gnarl, 2026-11-01, from the owner's outline. Each step points at a tool in this repo. The recipe is proven on G6 (Ani motion, Animates and EmbeddingGemma programs, and the LFM2.5 llama.cpp backend) and on G4 for Path B.

The idea: give Google's compiler the easiest possible input, a **full-precision single tflite**. Every op is supported, so it compiles to one partition at 100 % NPU. Then do everything else ourselves: quantization, weight packing, and dispatch over ioctl.

## Path A: beta Tensor SDK available

1. **Export** one fp32 tflite: one subgraph, static shapes.
   - Don't use the converter's quant recipes; they cause the CPU islands and Q/DQ boundary ops we used to fight.
   - Sub-8-bit weights come later, in step 4.
2. **AOT-compile per target.**
   - Google's beta Tensor SDK (`ai_edge_litert.aot`, soc model `Tensor_G6`; `Tensor_G4` for rio_a0 targets), on an x86
     host or under FEX on the phone (10–100 s per model, no PC needed).
   - Check the partition stats: **1 partition, all ops**.
3. **Split** with `tools/aot/split_dgc0.py <compiled.tflite> <dir>`. It produces the same bytes as the phone's `split_program.py` (verified on 12 models).
   - **G5/G6 (v6/v7):**
     - `desc.bin` = DGC0 descriptor;
     - `p0.bin` = DIVE control image;
     - `p1.bin` = weights + scales;
     - `p2.bin` = instruction stream;
     - `io.txt` = DISPATCH_OP I/O in program order. Outputs are **not** alphabetical.
   - **G3/G4 (v5):** one `program.dgc0` with no external params. See `CROSSGEN.md`.
4. **Quantize ourselves** (LLMs, sub-byte weights):
   - Quantizers: llm-compressor / GPTQ / rotation (`tools/quant/`).
   - Pack p1 in the compiler's exact layout: `core/src/npu_g6_pack.c` (int8 per-channel FC + rotated-expert layouts, byte-identical); decoders in `tools/p1_decode_i8.py`.
   - Template programs per shape: `tools/build_fc_templates.py <outdir> [R,...] [NxK,...]` (random valid weights: p1 is
     replaced at load), `kernels/manifest.txt`. The Python builders (`build_fc_templates.py`, `p1_decode_i8.py`, `rot_graph.py`)
     use `tools/tflb.py` and need `pip install ai-edge-litert flatbuffers` (TFLite schema classes), the same Python that runs
     the compiler. `p1_decode_i8.py check <tflite> <p1.bin>` compares the packer layout with a compiled program (byte-identical
     on 2048x2048 and 1024x1024, 2026-12-09).
   - At run time only **p1** swaps (`g6_bind_buf` / `g6_set_param` = SetExternalParameter idx 1). desc/p0/p2 fix the shape, so you work from a menu of shapes.
5. **Run directly** with libnpu_g6. Root; `LD_LIBRARY_PATH=/system/lib64:/vendor/lib64` (system **before** vendor).
   - Calls: `g6_open` → `g6_load(dir)` → `g6_bind` → `g6_submit` / `g6_wait`.
   - Env: `G6_MPS=6 G6_WL_TPU=6 G6_WL_MEM=6`. Memory power state 6 and wake lock (6,6) are 2–4× faster than the defaults.
   - Pad every buffer to 64 B.
   - Generic runner: `tools/run/dgc_run.c <dir> <model> <indir> <outprefix> [iters]`.
   - Every libnpu process flocks `/data/local/tmp/.npu_lock`.
6. **Verify** before claiming anything:
   - CPU fp32 reference (LiteRT interpreter) vs NPU output: cos and rel error. fp16 math on the NPU gives about 0.1–2 % rel.
   - Proof gate for new paths: the TPU rail or cycle counter moves, the output matches a float64 reference, and the CPU stays near idle.

## Path A′: existing LiteRT apps, unchanged code

Ship a plain tflite and serve the precompiled bytecode from a compiler plugin. Stock LiteRT JIT and stock Google dispatch then run it.
- Verified on G6, 2026-11-01: `backends/litert_plugin/`.
- How LiteRT JIT works: `docs/LITERT_JIT.md`.

## Path B: no beta SDK
An on-device vendor-compiler route was used in the Tensor G4 era; it is not part of this repository.

## Sub-byte weights (DGC0 packer)
- The DGC0 packer is `tools/dgc0/dgc0_pack.py`.
  - Its layout tables come from `solve_layout.py`, which bit-probes the beta compiler (14 single-bit models, about 2 min). The tables are `.npy`, which is gitignored, so regenerate them.
  - Proven byte-exact for 128×128 int4. The int2 layout is not verified.

## DGC0 container reference (`docs/re/`)

| doc | what |
|---|---|
| `TIER2_SCHEMA_DECODED.md` | DGC0 / DWS0 / DGD0 flatbuffer schema (2026-05); C++ parser `tools/dgc0/dgc0_parse.cc` |
| `DGC_FORMAT_FINDINGS_2026-05-02.md` | first container findings |
| `DGC0_CROSSGEN.md` | one container across G3–G6: v5 rio_a0, v6 buenos_b0, v7 santafe_a0; DIVE ports on G5/G6 |
| `g6-dgc0-walker-structure.md` | G6 walker notes (phone memory) |
| `NPU_IOCTL_PROTOCOL.md` | `/dev/edgetpu-soc` ioctl protocol notes |

Walker / survey tools: `tools/dgc0/dgc0_walk.py` (full DWS0 walk, dumps parts), `dgc0_survey.py` (header survey across files and generations). Program params: `tools/inspect/dgc_params.py`.
