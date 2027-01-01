# pixel-tensor-npu — llama.cpp NPU backend + C runtime for Pixel 11 (Tensor G6) and Pixel 9 (Tensor G4)

> **Security fix, Dec 26 2026: please update if you run `lfm_serve` or `egemma_server`.** Started with `localhost` as the address, they listened on every
> network the phone was on, not just on the phone. `127.0.0.1`, which is also `lfm_serve`'s default, was never affected. `git pull` and build again. The same
> update refuses damaged model files instead of crashing on them, and the llama.cpp backend for the G6 now stops with a reason instead of slipping onto the CPU.

> **Looking for FreeTPU?** [freesilicon/freetpu](https://github.com/freesilicon/freetpu) is a separate, clean-room project for the same family of
> chips (Tensor G5 and G6). It builds NPU programs from scratch and documents how the hardware works. This repo takes the other road: it runs real
> models today (LFM2.5 8B, Bonsai 27B, Gemma 3 and more) with programs made by Google's compiler, and was worked out by reverse engineering on our
> own phones. If you want to understand the chip, start there. If you want to talk to a model on it, start here. The projects are independent, and
> anything we send them follows their clean-room rules.

An independent C runtime for the Google Tensor G6 NPU (Pixel 11, `santafe_a0`) and the Tensor G4 NPU (Pixel 9, `g4/`), plus
a llama.cpp (GGUF) backend on top of it.
It loads NPU programs, packs weights into the NPU's own layouts at load time, and submits work through the NPU
userspace library that ships on the device (`/vendor/lib64/libedgetpu_util.so`, its DarwinnApi2 C API: device, dma-buf
import, graph registration, submit) — no LiteRT, NNAPI or AICore on the inference path. No Google code is included in
this repository; the program formats, weight layouts and driver interface were worked out by reverse engineering on our
own device. (The Tensor G4 runtime in `g4/` goes one step further: raw ioctls, no vendor libraries at all.)

**Ready-to-run models (Tensor_G6) on Hugging Face:**
[`xThr45hx/LFM2.5-8B-A1B-Tensor_G6`](https://huggingface.co/xThr45hx/LFM2.5-8B-A1B-Tensor_G6) (GGUF + NPU program
templates for `backends/ggml` and `models/lfm2_onecall`), [`xThr45hx/Bonsai-27B-Tensor_G6`](https://huggingface.co/xThr45hx/Bonsai-27B-Tensor_G6)
(compiled NPU programs for `models/bonsai27`), [`xThr45hx/LFM2.5-24B-A2B-Tensor_G6`](https://huggingface.co/xThr45hx/LFM2.5-24B-A2B-Tensor_G6) (for `models/lfm2_onecall`)
and [`xThr45hx/Qwen4-35B-A3B-Tensor_G6`](https://huggingface.co/xThr45hx/Qwen4-35B-A3B-Tensor_G6) (with its own engine, [qwen4-tensor-g6](https://github.com/xThr45hx-npu/qwen4-tensor-g6)).
Who ran what on which phone, with and without root: [TESTED.md](TESTED.md).

**New: Gemma 4 E4B for Pixel 8, 9, 10 and 11:** [`litert-community/Gemma4-E4B-IT-Tensor-NPU`](https://huggingface.co/litert-community/Gemma4-E4B-IT-Tensor-NPU).
Text, vision and audio on the NPU, 18 to 22 tok/s on a Pixel 11 Pro XL. These are `.litertlm` files for Google's Edge Gallery and
LiteRT-LM, so they don't need this runtime. All four files have run on their own chip, the Pixel 8 and Pixel 10 ones on phones of users ([TESTED.md](TESTED.md)).

## What works (measured on a Pixel 11 Pro XL)
- **LLM on the NPU through llama.cpp.** `backends/ggml` (`GGML_G6NPU`) runs every weight matmul of LFM2.5-8B-A1B on the
  NPU (MoE experts fused, a token's 4 experts in one NPU call; dense layers grouped; 128k-vocab head included), and all
  attention (`G6NPU_ATTN=1`); norms and the KV cache stay on the CPU. Weights are packed at load by C packers that are byte-identical to the compiler's own layouts.
  - Needle-in-a-haystack, SELinux **enforcing**, inference server **without root**, thermal-gated, same model as stock CPU
    llama.cpp (upstream fd27b20, Q4_0, repack on), every answer correct:

    | prompt | engine | TTFT | prompt t/s | gen t/s |
    |---|---|---|---|---|
    | 628 tok | stock CPU | 17.0 s | 37.4 | 25.4 |
    | 628 tok | **NPU** | **3.1 s** | **211.1** | 17.7 |
    | 4,136 tok | stock CPU | 49.6 s | 83.8 | 0.6 * |
    | 4,136 tok | **NPU** | **19.6 s** | **211.5** | **13.7** |
    | 32,110 tok | stock CPU | 1306.9 s | 24.6 | 0.8 * |
    | 32,110 tok | **NPU** | **793.7 s** | **40.5** | **5.5** |

    \* stock CPU generation after a long prefill is erratic: the phone throttles after 1–2 minutes of 4–7 cores flat out
    (a cool `llama-bench` burst gives tg32 35.1, tg32 @ depth 4096 20.1). The NPU's real wins are prompt speed, CPU load and
    sustained (non-throttling) throughput; short-context generation is still faster on the CPU.
  - `llama-bench` as an unprivileged app uid under enforcing: pp512 259.8, tg32 17.35 t/s.
  - Looped expert program (2026-12-08, `kernels/exprot_m16_loop`): a 152-byte loop patched into the expert program's DIVE
    control code runs several experts per call from one per-layer weight buffer: 88 → 22 expert calls per token, MoE time
    −13 to −16 % in decode and −13 to −36 % in prefill, output bit-identical, greedy text identical.
  - Attention on the NPU (2026-12-09, `backends/ggml/ggml-g6npu-attn.inc`): the backend keeps an int8-K / uint4-V copy of
    llama.cpp's KV cache in NPU buffers (synced by comparing cells, so prompt-cache reuse needs no hooks) and runs chunk
    programs over 4096-cell segments, merged on the CPU. 16k-token prompt vs CPU attention: prefill 87 s vs 232 s (2.65×),
    decode 66 vs 90 ms/token, needle found; against exact attention over the same cache rows the worst row is 0.991.
    Server test: 5k needle (284 t/s prefill), cached follow-up turn, a 16k chat sharing a prefix, new chats — all correct.
  - Google Camera photo + video while our server generated, NNAPI `google-edgetpu` still working during and after,
    0 NPU errors in dmesg.
- **LFM2.5-8B-A1B one-call engine, ~31 tok/s decode, 128k context** (2026-12, `models/lfm2_onecall`; programs on
  [Hugging Face](https://huggingface.co/xThr45hx/LFM2.5-8B-A1B-Tensor_G6), folder `onecall/`): a standalone C engine + OpenAI
  server that runs each token as a chain of 47 NPU calls with no CPU glue between them. Decode 30.8–33.6 tok/s vs 11.5–11.6
  through llama.cpp, 897-token prompt 739 vs 268 tok/s, first 33.9k-token prompt 88.9 vs 232 s, decode at 104k context 13.8 vs
  4.3 tok/s; attention matches float attention to cosine ≥ 0.99986 out to 122k tokens; same behaviour-suite and agent-test
  scores as the llama.cpp path.
- **Any GGUF through int4 tiles** (2026-12-10, manifest `tile4`): weight matmuls with no shape-specific program run as a grid of
  1024×2048 or 1024×3072 int4 tiles in **one NPU call per matmul** — a 212-byte loop in the tile program's DIVE control code
  walks the grid and the NPU accumulates the K slices itself (y = FC + acc). Each row slice is Hadamard-rotated with an MSE-clipped
  int4 scale; the width per weight is picked by estimated NPU time (no compiler per model). Packed tiles are cached on disk
  (`G6NPU_PACK_CACHE`): first load packs + writes (~20 s for a 3B model), later loads ~3 s. Attention on the NPU for 128-dim
  heads and grouped-query layouts (kv heads mapped onto the program's 8 lanes). Programs:
  [`xThr45hx/Tensor_G6-NPU-kernels`](https://huggingface.co/xThr45hx/Tensor_G6-NPU-kernels).
  - Llama-3.2-3B-Instruct (Q8_0 GGUF in, int4 tiles on the NPU, **chained**: one NPU call per layer, see below) vs stock CPU
    llama.cpp Q4_0: 822-token needle prompt + 1,536 generated tokens per run, two runs each in the order NPU, CPU, CPU, NPU, on
    the charger with the phone in normal use (screen on); energy from the phone's own power-rail counters (ODPM):

    | | NPU (chained) | CPU Q4_0 |
    |---|---|---|
    | prompt | **212–229 t/s** | 96–100 t/s |
    | generation, tokens 1–128 | **12.6–13.3 t/s** | 12.1–12.5 t/s |
    | generation, tokens 1,409–1,536 | **8.1–11.6 t/s** | 5.2–5.4 t/s |
    | generation, average | **9.7–12.1 t/s** | 6.7–7.3 t/s |
    | peak SoC temperature | **54–57 °C** | 59–60 °C |
    | CPU busy (average) | **23–31 %** | 62–69 % |
    | energy per generated token, whole phone | **0.54–0.59 J** | 0.78–0.89 J |
    | energy per generated token, CPU cores | **0.04 J** | 0.31–0.32 J |

    The chained NPU is ahead from the first tokens; the CPU throttles to ~5 t/s. The second NPU run (after both CPU runs)
    slowed late in the run (NPU time per token 44 -> 53 ms). ~5k-token needle, attention on the NPU (`-t 1`) vs on the CPU
    (`-t 4`), both chained: prompt 143 vs 75 t/s, generation 7.3 vs 7.0 t/s, 335 vs 533 J for the whole run.

    Before chaining (same test, unchained NPU, on battery at the time):

    | | NPU | CPU Q4_0 |
    |---|---|---|
    | prompt | **165–215 t/s** | 61–106 t/s |
    | generation, tokens 1–128 | 8.3–8.4 t/s | **12.0–13.5 t/s** |
    | generation, tokens 1,409–1,536 | **7.5–7.9 t/s** | 5.0–6.5 t/s |
    | generation, average | 7.8–8.3 t/s | 7.9–9.9 t/s |
    | peak SoC temperature | **48–50 °C** | 59–60 °C |
    | CPU busy (average) | **18–33 %** | 68–72 % |
    | energy per generated token, whole phone | **0.52–0.76 J** | 0.80–0.84 J |
    | energy per generated token, CPU cores | **0.02–0.05 J** | 0.33–0.36 J |

    The CPU is faster for the first 640–1,280 tokens (by run), then throttles; the NPU holds 7.3–8.8 t/s throughout. Earlier
    runs of the same CPU leg averaged 5.3–9.2 t/s depending on when it throttled. NPU decode runs with one CPU thread
    (`-t 1`; the prompt keeps `-tb 4`): with `-t 4` an idle OpenMP worker spins in barrier waits through every NPU call, even
    with `OMP_WAIT_POLICY=passive` (measured: 6.2 W vs 3.9 W for the whole phone, CPU cores 1.9 W vs 0.18 W, for 8 %
    more speed). Cool 64-token bursts: CPU Q4_0 18.0 t/s, NPU 12.5–13.2 t/s (`-t 4`), prompt 184 vs 97 t/s. Needle found in every
    run. ~5k-token needle with attention on the NPU (`-t 1`) vs CPU attention (`-t 4`): prompt 130 vs 61 t/s, generation
    6.4 vs 4.9 t/s, 349 vs 476 J for the whole run. These runs predate the CPU-frequency floor below; with it, `-t 1` decode
    is ~25 % faster (short runs, alternating: 10.0–10.4 vs 7.7–8.4 t/s). Each NPU call has a fixed cost of ~0.3 ms, and
    unchained decode makes 113 matmul calls per token.
  - **Chaining: one NPU call per layer** (2026-12-10, manifest `tile4cmd`, `kernels/tile4_cmd/`): the tile program's control code
    runs a command list, either a tile grid or a glue op in C on the NPU's own control core (RISC-V, single-precision float +
    512-bit vectors; it traps on double precision). Per layer the backend packs o, gate|up, down and the next layer's q|k|v into
    one buffer (prefill uses the same buffer), and generation runs o + residual → RMSNorm → gate|up → SwiGLU → down + residual →
    RMSNorm → q|k|v as one call: 113 → 32 matmul calls per token. Llama-3.2-3B, 822-token prompt + 256 tokens, runs alternating
    unchained / chained / chained / unchained on battery (~30 %): **7.07 / 7.09 → 10.18 / 10.22 t/s (+44 %)**, prompt unchanged;
    with the same 3072-wide tiles in both paths the 256-token greedy text is byte-identical. Glue on the control core vs the CPU:
    cos 1.0000000 (RMSNorm + rotation ~0.014 ms, SwiGLU + rotation of 8192 values ~0.064 ms). `G6NPU_CHAIN=0` turns it off. The last layer, the final norm and the vocab head form one more command list (29 matmul calls
    per token; speed within noise, `G6NPU_CHAIN_TAIL=0` = off). Attention still adds one call per layer.
  - Hidden size 2048 too (2026-12-10, `t4cmd2_m8/m64` = the same patch on the 1024×2048 tiles; the glue ops take the rotation width
    from the record): Llama-3.2-1B Q8_0, chained text byte-identical to unchained on the same tiles; 822-token prompt + 1024 tokens,
    runs alternating chained / unchained / unchained / chained on battery (47 → 44 %): **27.48 / 32.04 vs 21.57 / 22.10 t/s**,
    34,713 vs 83,817 NPU calls for the run (16 command lists per token). Models without a dense layer of a chain width (MoE,
    hybrids such as LFM2.5) keep the glue on the CPU.
  - Attention mirror sync fast path (2026-12-10): the backend writes the K cache itself (claims llama.cpp's `SET_ROWS` for F16/F32
    caches) and records the cells it wrote, so one-token decode re-checks only those, the last 256 cells and every 64th cell instead
    of the whole cache; a mismatch (K-shift, state restore) falls back to the full scan. Same text as the full scan on a fresh run,
    prompt-cache load, partial-prefix reuse, a context shift and a ~5k prompt; 0.63 ms/token less at ~1k context, and the saving
    grows with context (the full scan is O(cells)). `G6NPU_ATTN_SYNC=full` = old scan. Not yet tested: llama-server `--cache-ram` /
    several slots in one process.
  - Lanes attention programs (2026-12-10): one-token attention below the segment size in a program with 6 inputs (q, the four
    head-major KV mirror arrays of a 4096-cell segment, the mask) and batched ops instead of 34 inputs and per-head ops; the KV mirror
    is now one buffer per array per segment and the per-head programs read it through offset windows (`g6_view`). Models with 8 KV
    heads use them (Llama-3.x, LFM2.5); others keep the per-head programs. Per call at 1,024 / 2,048 cells: 0.37 / 0.45 vs 0.62 / 0.71
    ms (head dim 128), 0.33 / 0.37 vs 0.57 / 0.69 ms (head dim 64). Llama-3.2-3B, ~0.8k-token prompt + 300 tokens: same text as the
    per-head programs, NPU attention time 9.3 ms/token lower (12.8 vs 11.0 t/s, on battery). LFM2.5 has 6 attention layers: about
    1.5 ms/token. `G6NPU_ATTN_NOLANES=1` = per-head programs only.
- **Bonsai-27B (1-bit) end to end on the NPU** (`models/bonsai27`; programs:
  [`xThr45hx/Bonsai-27B-Tensor_G6`](https://huggingface.co/xThr45hx/Bonsai-27B-Tensor_G6)): 1-bit weights in the chip's own
  1-bit format since 2026-12-27, Huffman-compressed before (132 per-layer programs on 2026-11-04; the published set uses the later fused layout, 69 programs + 65 T=4
  variants on the same weights), logits match llama.cpp (cos ≥ 0.99997, identical greedy text); decode 4.88 tok/s; 5,462-token needle with
  prefill 13.3 tok/s, ~10 tok/s generation with speculative drafting, 0.49 J per prompt token, 0.13 CPU cores.
  **It has vision too**: ask about a photo on its own chat page (`bonsai-web`) or through an OpenAI-style server.
- **Tensor G4 (Pixel 9) too** (`g4/`): `libnpu_g4` drives the G4 NPU with no vendor libraries at all (raw ioctls + VII
  commands, own descriptors; outputs and descriptors byte-identical to Google's library), plus a llama.cpp backend that
  runs LFM2.5-8B-A1B with every matmul and attention on the NPU: ~11.4 tok/s flat decode, 112–142 tok/s prompts, KLD
  below stock Q4_0, and 2.5× the CPU's throughput over a sustained 4,000-token run without throttling.
- **Gemma 3 1B chat from the Tensor G4 AOT build** (`models/gemma3_g4`): runs the prefill/decode programs of
  `Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G4.litertlm`, the G4 AOT build from
  [litert-community/Gemma3-1B-IT-Tensor-NPU](https://huggingface.co/litert-community/Gemma3-1B-IT-Tensor-NPU) (by xThr45hx), through `libnpu_g4`, with the embedder, RoPE, masks and KV-cache
  update in C and `common/spm_bpe.c` as the tokenizer. 25.7 tok/s decode and 580 tok/s prefill on
  stock Android. With the earlier int4 + Hadamard file it was already faster than Google's own stack on the same phone: 19.4 tok/s decode and
  626 tok/s prefill (21.2–21.6 / 625–640 on mainline Linux) vs 16.35 / 539 for Google's LiteRT-LM
  v0.17 CLI.
- **ONNX Runtime, MNN and ExecuTorch on the Tensor G4** (`g4/backends`): plug-ins that run a finished NPU program inside the runtime your app
  already uses, without LiteRT and without root. The three give the same bytes as `libnpu_g4` alone. Also from Python: see
  [`g4/backends/README.md`](g4/backends/README.md).
- **Qwen3.5 2B chat on the Tensor G4** (`models/qwen35_g4`): the linear-attention model, fully on the NPU, with the scripts that compile it
  with Google's Tensor SDK; 13.9 tok/s on mainline Linux.
- **EmbeddingGemma-300M** straight from its DGC0 program (`models/embeddinggemma`): output bit-identical to LiteRT,
  C OpenAI `/v1/embeddings` server with a C SentencePiece tokenizer (1,680/1,680 lines identical to sentencepiece).
- **PyTorch and JAX on the Tensor G6, no compiler** (2026-12-29, experiment): `torch.compile(model, backend=tensor_g6)` runs whole
  transformer layers as one NPU call ([`backends/pytorch`](backends/pytorch/README.md)). `jax.jit`, torch_tpu's
  `torch.compile(backend="tpu")` (since 2026-12-30 also without FEX) and torch_xla reach the NPU through a plug-in in `libtpu`'s place, with a small set of steps so far
  ([`backends/pjrt`](backends/pjrt/README.md)). The NPU's instructions are written while the model loads (`kernels/jit`).
- **GGUF files as they are, whole graph on the Tensor G6** (2027-01-01, experiment): an unmodified llama.cpp, its server included, with every step on the NPU. Llama 3.2 1B Q4_K_M: 35 ms per word, Bonsai 8B (1 bit): 60 ms
  ([`backends/ggml_graph`](backends/ggml_graph/README.md)).
- **LiteRT compiler plugin** (`backends/litert_plugin`) that serves precompiled programs to unchanged LiteRT apps.
- **LFM3-Omni speech generator** (`apps/lfm3_omni`): depthformer + codec as NPU programs (on-device parity pending).
- **Fleet RAG** (`apps/g6rag`): index/query/MCP server on the NPU embedding service.
- **Text-to-image** (`apps/imggen`): Stable Diffusion 1.5 + Hyper-SD 4-step at ~3.8 s per 512×512 image (~4.9 s on the
  Tensor G4, `apps/imggen/g4`), and an int8 build of
  the 7B Qwen-Image-2.1-Turbo diffusion transformer (32 blocks + VAE on the NPU, text encoder on the NPU by default through
  int8 tiles, CPU fallback) at ~40 s per image (measured with the CPU encoder; the NPU encoder ties it warm, without the CPU heat);
  compiled models on Hugging Face (links in `apps/imggen/README.md`).
- **No root at run time.** Under enforcing, an app gets the NPU fd from Google's `edgetpu_app_service` if it is on the
  EdgeTPU allowlist; the entry format is documented in `docs/RESULTS.md` and `tools/edgetpu_allowlist_entry.sh` generates
  one. A ROM (or a one-time privileged setup) sets the entry; the inference process itself is unprivileged.
- **No root and no allowlist: the Tachyon transport** (2026-12-11, `core/src/npu_g6_tachyon.inc`). libnpu_g6 can run every
  program through Google's Tachyon compute service instead, via the SouthBound API of the public vendor library
  `libedgetpu_litert.so`, as a plain app uid with SELinux enforcing. Program dirs are unchanged: the runtime wraps desc + p0/p1/p2
  into the compiled-model container the service loads (all programs bound to one weight buffer go into one container, one
  signature each, so the service keeps a single copy of the weights). `G6_TRANSPORT=tachyon|direct`; unset = direct first,
  Tachyon when the device cannot be opened. Termux app uid, SELinux enforcing, same binary, chained, greedy text identical to the
  direct path: Llama-3.2-1B Q8_0 **17.0 / 17.7 t/s** (direct with root ~23–24 t/s), Llama-3.2-3B **8.4 t/s** (direct 14.6).
  Each call costs ~0.9 ms more than on the direct path (the service round trip; NPU hardware time per chain call 1.64 ms), so
  fewer calls per token pay off more here. Needs `/system/lib64` ahead of `/vendor/lib64` in `LD_LIBRARY_PATH`. LFM2.5-8B-A1B
  (`G6NPU_EXPERTS=rot`) needs the looped expert program (one container per layer holds its 32 experts; the loop picks the
  token's experts from the input): 7.6 t/s enforcing vs 17.2 t/s direct, text identical. It makes ~90 NPU calls per token (its
  dense matmuls are one call each), so the round trip dominates there.

Full numbers and methods: [`docs/RESULTS.md`](docs/RESULTS.md).

## Timeline
| date | milestone | where |
|---|---|---|
| 2026-05-02 | DGC compiled-program container reverse engineered (Tensor G4 era) | `docs/re/DGC_FORMAT_FINDINGS_2026-05-02.md` |
| 2026-10-15 | G6 `santafe_a0` DGC0 walked on-device; DIVE VM op enum and tensor type codes decoded | `docs/re/g6-dgc0-walker-structure.md` |
| 2026-10-31 | `libnpu_g6`; LFM2.5-8B-A1B with every weight matmul on the G6 NPU (greedy text = llama.cpp for 27 tokens); llama.cpp backend working; EmbeddingGemma via DGC0 direct | `core/`, `backends/ggml/`, `models/` |
| 2026-11-01 | LiteRT drop-in compiler plugin verified on G6; cross-generation notes G3–G6 | `backends/litert_plugin/`, `docs/CROSSGEN.md` |
| 2026-11-03 | real Bonsai-27B tensor at 1.177 bits/weight on the NPU (1-bit + fp16 scales, Huffman-compressed parameters; output bit-identical to the uncompressed program) | `models/bonsai27/` |
| 2026-11-04 | Bonsai-27B end to end on the NPU, matches llama.cpp, 4.88 tok/s | `models/bonsai27/` |
| 2026-11-07 | No-root, SELinux-enforcing runs; EdgeTPU allowlist format; needle tests; camera/NNAPI coexistence; shared privately for review | `docs/RESULTS.md` |
| 2026-11-19 | `libnpu_g4`: fully raw Tensor G4 runtime, outputs 12/12 and descriptors 30/30 byte-identical to the vendor library | `g4/` |
| 2026-11-20 | LFM2.5-8B-A1B all-NPU on the G4 incl. attention; sustained 4,000 tokens 2.5× CPU-only (2026-11-21) | `g4/` |
| 2026-12-05 | public release (G6 runtime, LFM backend, Bonsai-27B engine, G4 runtime) | |
| 2026-12-09 | LFM2.5 attention on the NPU from 2048 tokens (int8-K/uint4-V KV copy, 4096-cell chunk programs): 16k prefill 2.65× | `backends/ggml/ggml-g6npu-attn.inc` |
| 2026-12-10 | any GGUF through int4 tiles (1024×2048 / 1024×3072, one NPU call per matmul, packed-tile cache); NPU attention for 128-dim heads + GQA; Llama-3.2-3B vs CPU Q4_0 over 1,536 tokens: 2× prompt, steady generation (the CPU starts faster, then throttles), ~10 °C cooler, less energy per token | `backends/ggml/`, `kernels/tile4_loop/`, [Hugging Face](https://huggingface.co/xThr45hx/Tensor_G6-NPU-kernels) |
| 2026-12-10 | decode on one CPU thread with a CPU-frequency floor set by the backend (`G6NPU_UCLAMP_MIN`, uclamp.min 850, root): LFM2.5 15.3–18.2 t/s at a median 0.45 W of CPU vs 14–15 t/s at 1.4–2.1 W with `-t 4` (warm phone); Llama-3.2-3B `-t 1` 10.0–10.4 vs 7.7–8.4 t/s without the floor; NPU attention from 1,024 tokens by default | `backends/ggml/ggml-g6npu.cpp`, `ggml-g6npu-attn.inc` |
| 2026-12-10 | chaining: one NPU call per Llama layer, the RMSNorm / SwiGLU glue on the NPU control core (command list in the tile program): 113 → 32 matmul calls/token, Llama-3.2-3B decode +44 % (7.1 → 10.2 t/s alternating runs), identical text | `kernels/tile4_cmd/`, `backends/ggml/ggml-g6npu.cpp` |
| 2026-12-10 | lanes attention programs (6 inputs, batched ops; KV mirror one buffer per array per segment, per-head programs read offset windows): 9.3 ms/token less NPU attention on Llama-3.2-3B at ~1k context | `backends/ggml/ggml-g6npu-attn.inc`, `core/src/npu_g6.c` (`g6_view`) |
| 2026-12-10 | chaining for hidden size 2048 (Llama-3.2-1B: 1024×2048 command-list tiles, 2048-point rotation in the glue ops): decode 27.5 / 32.0 vs 21.6 / 22.1 t/s unchained (alternating runs, on battery), identical text | `kernels/tile4_cmd/ops_v.c`, `backends/ggml/ggml-g6npu.cpp`, [Hugging Face](https://huggingface.co/xThr45hx/Tensor_G6-NPU-kernels) |
| 2026-12-11 | Tachyon transport: the same programs through Google's Tachyon compute service, no root, no allowlist, SELinux enforcing (containers built from desc + p0/p1/p2, weights shared per container, automatic fallback from the direct path); Llama-3.2-1B 17–18 t/s, Llama-3.2-3B 8.4 t/s, LFM2.5-8B-A1B 7.6 t/s as a plain app uid, text identical to the direct path | `core/src/npu_g6_tachyon.inc` |
| 2026-12-10 | tail chain (last layer + final norm + vocab head in one call: 29 matmul calls/token) and the attention mirror sync fast path (KV writes recorded by the backend, sentinel fallback to the full scan; 0.63 ms/token less at ~1k context, more at long context) | `backends/ggml/ggml-g6npu.cpp`, `ggml-g6npu-attn.inc` |
| 2026-12-08 | LFM2.5 MoE: a token's 4 experts in one NPU call (looped expert program, 88 → 22 expert calls per token); compiled models published on Hugging Face | `kernels/exprot_m16_loop/`, [Hugging Face](https://huggingface.co/xThr45hx/LFM2.5-8B-A1B-Tensor_G6) |
| 2026-12-12 | LFM2.5 one-call engine: the whole token as one chain of 47 NPU calls (decode ~31 tok/s), batched prefill, segmented attention to 131,072 cells; OpenAI server `lfm_serve` | `models/lfm2_onecall/`, [Hugging Face](https://huggingface.co/xThr45hx/LFM2.5-8B-A1B-Tensor_G6) `onecall/` |
| 2026-12-26 | LFM2.5 attention on the NPU at every length, short chats included (`G6NPU_ATTN_MIN` default 1024 → 0): same score as CPU attention on 48 short questions, 6 calls of 0.35 ms per token, writing 4–9 % slower than with CPU attention while the phone is cool (not solved yet: fewer calls), but faster once it is warm. 12 minutes of non-stop short chats on battery, one run each: with NPU attention steady at 14.3 tok/s in the first 3 minutes and 14.2 in the last 3 (battery 37.6 °C), with CPU attention 15.1 → 11.1 tok/s (battery 40.0 °C; that run started 0.6 °C warmer) | `backends/ggml/ggml-g6npu-attn.inc` |
| 2026-12-29 | PyTorch and JAX without a compiler: `torch.compile` for whole layers, and `jax.jit`, torch_tpu and torch_xla through a PJRT plug-in | `backends/pytorch/`, `backends/pjrt/`, `kernels/jit/` |
| 2026-12-30 | torch_tpu runs as a native ARM package, no FEX: start script and helper; adding two arrays is exact, larger models not tried yet | `backends/pjrt/torch_tpu.sh`, `backends/pjrt/export/g6tpu.py` |
| 2027-01-01 | a real chat model in plain JAX: all 32 layers of SmolLM2-360M, caches and the choice of the next word in one NPU call; programs share their packed weights | `backends/pjrt/tests/jax_chat.py` |
| 2027-01-01 | GGUF files run as they are: an unmodified llama.cpp hands its whole graph to the NPU, nothing on the CPU; six models, `llama-server`; attention over the cache as one step (the JAX chat model 50 -> 27 ms per word) | `backends/ggml_graph/`, `kernels/graph/` |
| 2027-01-01 | GGUF block scales on the matrix unit: Q1_0, Q2_0 and Q4_0 without rounding again, a scale per 128, 64 or 32 weights; Bonsai 1.7B 51 -> 24 ms per word in 0.8 instead of 2.0 GB, Bonsai 8B fits (60 ms per word) | `kernels/jit/`, `backends/ggml_graph/` |
| 2027-01-01 | Ternary Bonsai 2 9B (Qwen3.5 layout, linear attention) as it is, every step on the NPU: 111 ms per word; word tables in 2 bits; results can be written with gaps (joining along the last dimension was wrong for one value) | `backends/ggml_graph/`, `kernels/graph/` |
| 2027-01-01 | attention for many words on the matrix part: 680 words read in 3.5 instead of 9.2 s; pictures (`--mmproj`) and a drafter inside the model (MTP) through llama.cpp, all on the NPU; one copy of the weights for all graphs of a model (before, each kind of graph had its own: the 9B took 7 GB with a picture) | `kernels/jit/attention.hpp`, `backends/ggml_graph/` |


## Layout
| dir | what | language |
|---|---|---|
| `core/` | `libnpu_g6.so`: device open, memory power state + wake lock, cross-process NPU lock, dma-buf buffers, program load/bind, weight swap, submit/wait ring, weight packers. Stable C header `include/npu_g6.h`, functions `g6_*`. | C |
| `kernels/` | manifest + layout maps for the NPU program templates (per op × shape × batch bucket; weights are packed at load). The compiled templates are in [`xThr45hx/LFM2.5-8B-A1B-Tensor_G6`](https://huggingface.co/xThr45hx/LFM2.5-8B-A1B-Tensor_G6) (`Tensor_G6_kernels/`) and, for any other model, [`xThr45hx/Tensor_G6-NPU-kernels`](https://huggingface.co/xThr45hx/Tensor_G6-NPU-kernels) | data |
| `backends/ggml/` | llama.cpp backend (`GGML_G6NPU`): claims the weight matmuls, fuses known patterns into single programs | C++ |
| `backends/ggml_graph/` | GGUF models through an unmodified llama.cpp, the whole graph as one NPU call per word, loaded from outside (`GGML_BACKEND_PATH`) | C++ |
| `backends/litert_plugin/` | LiteRT compiler plugin serving precompiled programs to unchanged LiteRT apps | C |
| `backends/pytorch/`, `backends/pjrt/` | `torch.compile` for the Tensor G6, and a PJRT plug-in for JAX, torch_tpu and torch_xla; both on `kernels/jit`, which writes the NPU's instructions at load time | C / C++, Python for the export |
| `llama/` | llama.cpp build/wiring scripts (CPU + Vulkan PowerVR + OpenCL + G6NPU), turbo3 KV CPU fast path patch | scripts |
| `models/` | `bonsai27/` Bonsai-27B 1-bit engine (own NPU programs; chat page, server, vision); `lfm2/` decode runner + chat template; `lfm2_onecall/` LFM2.5 one-call engine + OpenAI server (`lfm_serve`); `embeddinggemma/` embeddings server | C / C++ |
| `apps/` | `agentc` (terminal agent harness over the local NPU model: shell/file/memory tools with a risk-checked approval gate), `g6rag` (RAG index/query/MCP), `lfm3_omni` (speech generator NPU port), `imggen` (text-to-image: `sd_gen`, `qwen_gen`, `qwen-te`) | C, C++ (qwen-te) |
| `g4/` | Tensor G4 (Pixel 9): `libnpu_g4` raw runtime, `ggml-g4npu` llama.cpp backend, layout tools, scripts — see `g4/README.md` | C / C++ |
| `common/` | shared C: SentencePiece BPE tokenizer, JSON | C |
| `tools/` | offline: template builders, `split_dgc0.py` (compiled tflite → program parts), program/tflite inspectors, generic runner, DGC0 walker + sub-byte packer, recipe GGUF builder, quantization/KLD harness, allowlist entry generator | Python / C |
| `docs/` | `RESULTS.md`, `PIPELINE.md` (any model → NPU step by step), `CROSSGEN.md`, `LITERT_JIT.md`, backend design, `re/` (DGC0 container, ioctl protocol, schema notes) | |

Production code is C/C++; Python is only used offline (a Python prototype spent 35 of 135 ms per token in host code).

## Running
NPU programs are compiled per model shape (see `docs/PIPELINE.md`); weights come from the GGUF at load time. Ready-made
programs and weights for the two models above are on Hugging Face:

| model | Hugging Face | runs with |
|---|---|---|
| LFM2.5-8B-A1B (Tensor_G6) | [`xThr45hx/LFM2.5-8B-A1B-Tensor_G6`](https://huggingface.co/xThr45hx/LFM2.5-8B-A1B-Tensor_G6): `LFM2.5-8B-A1B-Tensor_G6.gguf` + `Tensor_G6_kernels/` | llama.cpp + `backends/ggml` |
| Bonsai-27B 1-bit (Tensor_G6) | [`xThr45hx/Bonsai-27B-Tensor_G6`](https://huggingface.co/xThr45hx/Bonsai-27B-Tensor_G6): `Bonsai-27B-Tensor_G6/` (+ PrismML's `Bonsai-27B-Q1_0.gguf`, drafter and vision model) | `models/bonsai27` (`bonsai_npu`) |

- Library path first: `LD_LIBRARY_PATH=/system/lib64:/vendor/lib64:$PREFIX/lib`.
- Memory speed: full memory power is the default since 2026-12-23 (`G6_MPS`, `G6_WL_TPU`, `G6_WL_MEM` = 6). On a Pixel 11 Pro XL weights stream at
  ~60 GB/s, with direct access and through Tachyon alike. Before, programs with direct access got only ~11 GB/s unless they set these variables.
  Tachyon (no root) was not affected: it follows the level given to `g6_open`, and every program here uses 6.
- **Queued runs without root:** the Tachyon service does not keep queued runs in order when one reads what an earlier one writes. Since 2026-12-23
  libnpu_g6 waits for the earlier run itself (`tests/order_test.c`). Direct access keeps the order. Independent runs
  still overlap.
- **A chain of programs without root:** put it between `g6_chain_begin` and `g6_chain_end`. The whole chain then goes to the service as one graph, one
  round trip instead of one per program. 12 dependent programs: 3.2 ms instead of 11.6 (about 2 with root), 0 of 5,100 chains wrong. The LFM2 one-call engine
  (`models/lfm2_onecall`) sends the 47 programs of a token this way: **LFM2.5-8B decodes at 25-30 tok/s without root**, 28-32 with.
  A program that waits for work should call `g6_wake(dev, 0)` when idle and `g6_wake(dev, 1)` before the next request.
  **No silent CPU runs:** when the NPU cannot be opened, or a weight matrix, the MoE experts or attention would land on the CPU, the llama.cpp backend stops at start and
  says which and why. `G6NPU_ALLOW_CPU=1` allows the CPU for those (off by default), `G6NPU_DISABLE=1` leaves the NPU out. `G6NPU_ATTN` has to be set, 1 or 0.
  What llama.cpp still calculates on the CPU besides (norms and activations outside a chain, RoPE, ...) is named once per kind in the log. `G6NPU_STRICT=1` stops at the first one instead; with today's programs that stops every model.
  With root, `g6_open` takes `/data/local/tmp/.npu_lock` (flock), so that test runs and benchmarks wait for each other. `G6_NOLOCK=1` leaves it out; the llama.cpp
  backend and the embedding server do that on purpose, so they can run next to another model.
- LLM: `G6NPU_EXPERTS=rot G6NPU_ATTN=1 G6NPU_KERNELS=<dir>/Tensor_G6_kernels llama-server -m LFM2.5-8B-A1B-Tensor_G6.gguf
  -t 1 -tb 4 -C 0x3c --cpu-strict 1 -fa on -ctk turbo3 -ctv turbo3 --no-repack` (the GGUF is the recipe built by
  `tools/g6gguf_recipe`; `G6NPU_EXLOOP=0` = one NPU call per expert; `G6NPU_ATTN=0` = CPU attention; NPU attention needs
  `llama/patches/sched-fa-offload.patch`, which `llama/wire_g6npu.sh` applies). Full launcher: `llama/openclaw-llm.example`.
- Decode threads: `-t 1`. Run as root, the backend sets a CPU-frequency floor (uclamp.min 850) on the decoding thread
  (`G6NPU_UCLAMP_MIN`, `0` = off; skipped without root). The thread sleeps in NPU waits for most of each token, and without
  the floor the mid cores drop to ~0.5 GHz, so the CPU work between NPU calls runs ~3× slower; with `-t 4` an idle OpenMP
  worker spins through the waits instead (~2 W; llama.cpp sets `KMP_BLOCKTIME=200`, so `OMP_WAIT_POLICY=passive` does not
  stop it). LFM2.5 on a warm phone, alternating runs: `-t 1` + floor 15.3–18.2 t/s at 0.35–1.7 W of CPU (median 0.45 W), `-t 4` 14–15 t/s at
  1.4–2.1 W (from cold, `-t 4` starts near 19 t/s and throttles); `-t 1` without the floor 12.4 t/s.
- Any other GGUF (int4 tiles, [`xThr45hx/Tensor_G6-NPU-kernels`](https://huggingface.co/xThr45hx/Tensor_G6-NPU-kernels)):
  `OMP_WAIT_POLICY=passive GGML_CPU_TASKS_SMALL=2 G6NPU_ATTN=1 G6NPU_KERNELS=<dir>/Tensor_G6-NPU-kernels llama-server -m <model>.gguf
  -t 1 -tb 4 -C 0x3c --cpu-strict 1 -fa on --no-repack`. The source GGUF can be any type with a dequantizer (Q8_0/F16 give
  the best int4). Decode with `-t 1`: with more threads an idle OpenMP worker spins through every NPU call (~2 W) and the phone
  heats as if the CPU did the work; `OMP_WAIT_POLICY=passive` still matters for the 4 prompt threads. With the kernel set's
  `tile4cmd` lines, hidden-2048 and hidden-3072 models are chained automatically (one NPU call per layer; `G6NPU_CHAIN=0` = off). Packed tiles go to `$HOME/.cache/g6npu` (`G6NPU_PACK_CACHE=<dir>`, `=0` off).
- Several models in one process (apps): `llama_model_free` and `llama_free` give the NPU copies back, and the next model can be loaded in the same process
  (since 2026-12-31, [#7](https://github.com/xThr45hx-npu/pixel-tensor-npu/issues/7); before, the memory stayed in use and a second model could get the first
  one's weights). Without root, the memory of a big model comes back a moment later. Test: `tests/ggml_switch_test.cpp`.
- Bonsai-27B: `bonsai_npu <dir>/Bonsai-27B-Q1_0.gguf <dir>/Bonsai-27B-Tensor_G6 --chat -p "..."` (root), or `bonsai-web <dir>` for the chat page with vision.
- Device access: root or an app uid on the EdgeTPU allowlist (direct path), or any app uid through the Tachyon service
  (automatic when the device cannot be opened; `G6_TRANSPORT=tachyon` forces it). Keep `/system/lib64` before `/vendor/lib64`.
  The G3/G4 library (`g4/`) does the same since 2026-12-23: see "Without root" in [`g4/README.md`](g4/README.md).

Status: research-grade. Not solved yet: fewer NPU calls per token (each call costs ~0.3 ms of fixed host + firmware + driver time),
prefill attention chunks looped inside one NPU call, other framework adapters (ONNX Runtime, ExecuTorch, MNN) on the same C ABI.

## License
MIT (see `LICENSE`), Copyright (c) 2026 xThr45hx. `NOTICE` lists what the license does not cover (compiled NPU
programs, Google vendor libraries, the LiquidAI-derived chat template, llama.cpp). The models on Hugging Face keep their
own licenses (LFM Open License v1.0 for LFM2.5, Apache-2.0 for Bonsai-27B).
