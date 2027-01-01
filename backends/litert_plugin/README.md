# LiteRT compiler plugin that serves precompiled programs (no compile)

`g6serve_plugin.c`: a LiteRT compiler plugin whose `Compile` returns precompiled Google Tensor bytecode instead of compiling. A plain `.tflite` loaded by an unchanged LiteRT app (NPU accelerator) then runs on the NPU through Google's **stock** `libLiteRtDispatch_GoogleTensor.so`. Background: `docs/LITERT_JIT.md`.

## Verified 2026-11-01 on the Pixel 11 Pro XL (G6)

- **Setup:**
  - Ani `ob_mb.tflite` (3 ops, plain fp32, no AOT stamp).
  - Bytecode = the DISPATCH payload of the beta-SDK v2.1 AOT build (356,032 B, entry `subgraph_0_fn`, from `tools/inspect/dgc_params.py` / `split_dgc0.py`).
  - The runtime libs in `G6_NPU_Models` (com.box.gallery's `libLiteRt.so` + Google's dispatch).
- **Log:**
  - `[g6serve] partition: claimed 3/3 ops into partition 0`
  - `served 356032 B of precompiled bytecode (no compile)`
  - LiteRT: `1 compiler plugins were applied successfully`, `JIT compilation changed model`, DispatchDelegate replaced 1 node, `fully_accel=1`.
- **Output:** bit-identical to the AOT build, cos 0.9999965 vs CPU fp32. Speed is the same as AOT: 0.77 ms avg, 0.51 ms best.
- **Control:** Google's own on-device JIT plugin, same harness, partitioned 3/3 ops, then failed with `Failed to connect to the EdgeTPU vendor service` (status 504). Stock JIT depends on that vendor binder service; this plugin doesn't.

## ABI

This targets the **pre-2026-10-20 direct-symbol plugin ABI**: 17 exported `LiteRt*` functions, version 0.1.0, hardware NPU, manufacturer "Google". That's what shipping apps' `libLiteRt.so` builds load.

LiteRT HEAD has since moved to `LiteRtCompilerPluginQueryInterface` + versioned interface tables (commit e4ebf6c5b1). Supporting a HEAD-era runtime means adding that entry point.

Model-API calls (op lists) are resolved from the host's `libLiteRt.so` with `dlsym(RTLD_DEFAULT)`. The compiler-context table isn't used, so it doesn't depend on that table's layout.

## Build and run

```
# NDK r27c
aarch64-linux-android31-clang -O2 -Wall -shared -fPIC -fvisibility=hidden -o libLiteRtCompilerPlugin_g6serve.so g6serve_plugin.c -ldl
aarch64-linux-android31-clang -O2 -std=c11 motion_run_jit.c -o motion_run_jit -L<dir with libLiteRt.so> -lLiteRt -Wl,--allow-shlib-undefined -ldl -lm
```

- `motion_run_jit.c` is Opus's LiteRT C-API runner (`motion_run.c`). `MR_PLUGIN_DIR` adds a compiler-plugin dir, which turns on JIT.
- `run_jit.sh` runs the three cases: AOT control, this plugin, and Google's plugin.
- Plugin env:
  - `G6SERVE_BYTECODE=<file>`
  - `G6SERVE_ENTRY=<entry>` (default `subgraph_0_fn`)
  - `G6SERVE_SOC` (default `Tensor_G6`)

## Next

- Look up the bytecode by model/partition hash in a per-target bundle, instead of one fixed file.
- Return several partitions.
- Exercise the JIT cache dir, so a second load skips Partition/Compile.
- Test inside an app: the plugin has to live in the plugin dir that app passes to LiteRT.

## A program of our own in stock LiteRT (2027-01-01)

RAN on the Pixel 11 Pro XL. The program: one matrix 2048 -> 2048 with one bit per weight, written by `kernels/jit` (the block test's random weights), taken from the engine with `G6_TACHYON_DUMP`.

- **Through this plug-in:** `tests/mk_plain_tflite.py 57344 66560 plain.tflite`, `G6SERVE_BYTECODE=` the program. LiteRT: `1 compiler plugins were applied successfully`, `fully_accel=1`, best 0.67 ms. The result has the same bytes as our engine's, 2048 of 2048 values.
- **Without any plug-in:** `tests/mk_aot_tflite.py PROGRAM 57344 66560 fc_int1_aot.tflite` writes a model in LiteRT's ahead-of-time layout (948 KB). The stock runner with Google's dispatch library: `fully_accel=1`, best 0.55 ms as root and 0.65 ms as a plain app user, the same bytes again.

Limits: one matrix, and its input is the engine's own input block (the list of steps is in it). A whole language model in the form LiteRT-LM expects is not built yet.

## A whole language model as one program: a 1-bit `.litertlm`

Tested on a Pixel 11 Pro XL (Tensor G6) on 2027-01-01 with Bonsai 1.7B (`Q1_0`, 1 bit per weight in the matrices). An unchanged LiteRT-LM loads the file and chats on the NPU, as root and as the shell user without root:

| | |
|---|---|
| File | 360.5 MB, context 2,048 words |
| Load | about 0.5 s |
| Prompt | about 48 words per second |
| Answer | about 43 words per second, whether the chat holds 20 or 700 words |
| Text | the same sentence as llama.cpp with this backend for the tested prompt |

How it is put together:

1. **The program.** `G6_GRAPH_EXPORT=FOLDER` makes the engine write the program it builds for one word (run llama.cpp with `backends/ggml_graph`, a fixed context such as `-c 2048`, and a prompt longer than the context minus 256 words, so that the program covers the whole cache). With `G6_GRAPH_ATTENTION=3` attention runs on the matrix unit and the time per word no longer grows with the chat: the caches are kept in the tiles' order, and a block made for one word gives every tile its own 16th of the cache.
2. **The loop.** `LM=1 kernels/jit/build_p0.sh p0_lm.bin` builds a control-core loop that is a language model by itself (`G6_LM` in `kernels/jit/jit_p0.c`). Its inputs are the word's number, the word's position and one tensor that stays between calls. That tensor holds the list of steps and all attention caches. Cache rows and mask follow from the position, so a position can run again.
3. **The weights file.** `tests/lm_pack.py` puts a header, the list of steps and the packed weights into one file. `tests/desc_io.py` gives the program description its three inputs and their sizes. `tests/lm_run.c` runs the result word by word with our own library.
4. **The bundle.** `tests/mk_lm_bundle.py` writes the three models LiteRT-LM asks for and calls Google's `litert-lm-builder`:
   - the main model: two signatures, `prefill_1` and `decode`, that both point at the same program bytes;
   - an embedder and an aux model that only turn the word's number and the position into a float. The word lookup itself is in the NPU program.

The tensor and signature names come from LiteRT-LM's public source (`runtime/executor/npu`). With only a `kv_cache_v_0` input and `use_hw_cache_update_for_npu: true`, LiteRT-LM keeps that tensor between calls and copies nothing.

Limits today:
- The tools in `tests/` are Python. A maker in C is not written yet.
- A chat longer than the file's context ends the answer (the program gives the end word); it does not continue.
- The context is fixed when the program is exported (2,048 words tested). The kept tile order doubles the memory of the caches.
- The prompt is read one word per call.
