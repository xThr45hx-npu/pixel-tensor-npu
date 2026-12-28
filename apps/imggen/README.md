# imggen: text-to-image on the Tensor G6 and G4 NPUs

Two C runners on `libnpu_g6` (direct DarwinnApi2 runtime, no LiteRT at run time) plus a llama.cpp tool for the text encoder.
`sd_gen` also runs on the Tensor G4 (Pixel 9) through `libnpu_g4`: see [`g4/`](g4/README.md).
Compiled models are on Hugging Face:

| runner | model (Hugging Face) | 512×512 image |
|---|---|---|
| `sd_gen` | [xThr45hx/SD15-Hyper4-Tensor_G6](https://huggingface.co/xThr45hx/SD15-Hyper4-Tensor_G6) — SD 1.5 + Hyper-SD 4-step | ~3.8 s (2.7 s with TAESD) |
| `sd_gen` | [xThr45hx/RealisticVision6-Hyper4-Tensor_G6](https://huggingface.co/xThr45hx/RealisticVision6-Hyper4-Tensor_G6) — photoreal, adult-capable | ~4.5 s |
| `sd_gen` on the Tensor G4: [`g4/`](g4/README.md) | [xThr45hx/SD15-Hyper4-Tensor_G4](https://huggingface.co/xThr45hx/SD15-Hyper4-Tensor_G4) — the same SD 1.5 + Hyper-SD 4-step for the Pixel 9 | ~4.9 s with TAESD |
| `qwen_gen` + `qwen-te` | [xThr45hx/Tensor_G6-ImageGen-int8](https://huggingface.co/xThr45hx/Tensor_G6-ImageGen-int8) — int8 build of Qwen-Image-2.1-Turbo (non-commercial license) | ~40 s |

## Build (on the phone, Termux)
```sh
make            # sd_gen, qwen_gen (clang, links core/src/npu_g6.c; needs zlib)
# qwen-te: copy qwen-te/ into a llama.cpp checkout as tools/qwen-te, add "add_subdirectory(qwen-te)" to tools/CMakeLists.txt,
# then: cmake -B build && cmake --build build --target llama-qwen-te
```

## sd_gen (Stable Diffusion 1.5)
C CLIP BPE tokenizer (matches diffusers), CLIP / UNet / VAE on the NPU, DDIM "trailing" for few-step distilled UNets (batch 1,
no CFG) or k-Euler + CFG for batch-2 UNets, PNG writer. Run as root (tried without root on 2026-12-27: it stops at the text encoder, the no-root loader does not take programs of that kind yet):
```sh
G6_MPS=6 G6_WL_TPU=6 G6_WL_MEM=6 LD_LIBRARY_PATH=/system/lib64:/vendor/lib64 \
  ./sd_gen --models <model dir> --unet <dir>/unet --vae <dir>/vae --clip <dir>/clip -p "a red fox in a snowy forest" -o fox.png
```
`--vae <dir>/taesd` = fast decoder, `--count N` = N seeds per process, `-n "..." --cfg G` = negative prompt (2 UNet calls/step).
`sd_gen` has a prompt guard: it always refuses sexual content involving minors, and for UNets marked `adult_capable` it refuses
any prompt that mentions a minor (`--check` = guard only).

What made the UNet fast (2217 → 638 ms per pass): the litert-torch SD export passes an all-zero fp32 attention mask to every
64×64 self-attention, whose [8, 4096, 4096] scores do not fit on chip; exporting without the mask and with 512-query chunks
cut a transformer block from 340 to 90 ms.

## qwen_gen + qwen-te (Qwen-Image-2.1-Turbo, int8)
- `qwen-te` (llama.cpp tool): runs the Qwen3-VL-8B text encoder on a GGUF, applies the pipeline's prompt template, taps the last
  decoder layer BEFORE the final norm (what the transformer was trained on), drops the 14 system-template tokens and writes
  `[tokens, 4096]` f32. It stops the graph right after that layer (the final norm and LM head are skipped).
  `QWEN_TE_NO_REPACK=1` uses the mmapped weights directly (no 4 GB repacked copy; ~0.14 GB extra RAM).
- `qwen_gen`: txt_in once, then per step img_in → 32 joint blocks (int8, 128 text slots + 1024 image tokens, host-built
  additive mask) → final → Euler; VAE → RGBA PNG. All 32 blocks share one 126 MB scratch buffer (`g6_bind_scratch`), so a block
  costs 215 MB and all 32 fit in ~7 GB; with less free memory it keeps what fits resident and streams the rest. Blocks register
  on a thread while the text encoder runs (`--wait-te`), and step 0 starts each block as soon as it is registered.
```sh
QWEN_TE_NO_REPACK=1 ./llama-qwen-te te_q4_0_nohead.gguf te.f32 14 "a wooden sign that says \"FRESH EGGS\"" 6
G6_MPS=6 G6_WL_TPU=6 G6_WL_MEM=6 G6_MONO_READ=1 G6_DROP_FILE_CACHE=1 LD_LIBRARY_PATH=/system/lib64:/vendor/lib64 \
  ./qwen_gen <prog dir> te.f32 -o out.png --seed 100 [--count N]
```
**Text encoder on the NPU** (the default in our wrapper): build `qwen-te` against a llama.cpp with this repo's G6 NPU backend
(`backends/ggml`, `GGML_G6NPU=ON`) and run it as root with
`G6NPU_KERNELS=<Tensor_G6-NPU-kernels from Hugging Face> G6NPU_TILE_BITS=8 G6NPU_PACK_CACHE=<dir> G6NPU_ONESHOT=1 LLAMA_MMAP_NO_PREFETCH=1`.
Every weight matmul then runs as int8 1024×1024 tiles on the NPU (cosine vs the float encoder 0.949 — same as the CPU Q4_0
path's 0.950). The first run packs the weights into a 6.9 GB tile cache (~31 s); later runs read it (10-16 s, flash-bound; NPU
compute < 1 s) and touch almost nothing of the GGUF. `G6NPU_ONESHOT=1` frees each layer's NPU weights right after use, so the
encoder runs in parallel with `qwen_gen`'s block registration (two NPU clients at once). End to end it is as fast as the CPU
encoder on a warm phone and keeps the 6-thread CPU burst (4-6× slower once the phone is hot) out of the thermal budget.
int4 tiles are 2× smaller but re-quantizing Q4_0 into rotated per-row int4 costs too much here (cosine 0.81).

Runtime switches used here: `G6_MONO_READ=1` reads a program with read() instead of mmap, `G6_DROP_FILE_CACHE=1` drops its page
cache after registration (the driver keeps its own copy), `G6_GUARD=1` makes NPU output buffers read-only for the CPU while
debugging (a CPU write into an NPU output buffer leaves dirty cache lines that later land on NPU results).

Measured on a Pixel 11 Pro XL: blocks 22 s for 8 steps, VAE 1.9 s, text encoder 3.3 s warm; 39-42 s per image end to end.
When the phone is hot (Android thermal status 2) the NPU stages slow ~10 % but the CPU text encoder 4-6×.
