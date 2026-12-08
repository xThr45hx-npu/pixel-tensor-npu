# bonsai_npu — Bonsai-27B (1-bit) on the Tensor G6 NPU

A C engine that runs PrismML's Bonsai-27B (qwen35 hybrid: 48 DeltaNet + 16 attention layers, `Q1_0_g128` weights) with every
weight matmul on the G6 NPU. llama.cpp is used only for the vocabulary (tokenizer / detokenizer).

## Results (Pixel 11 Pro XL)
- **132 NPU programs** (64 × input projections + 64 × MLP, 4 LM-head parts), **3.76 GB of weights at ~1.17 bits/weight**
  (1-bit weights + fp16 scales, Huffman-compressed parameters), all resident in dma-buf. Load 5.7 s.
- **Matches llama.cpp** (2026-11-04): "The capital of France is" + 12 greedy tokens (17 positions) vs llama.cpp CPU
  (`ref_logits.c`): same top-1 and top-5 at every position, logit cos ≥ 0.99997, KL ≤ 0.0002, identical greedy text.
- **Decode 4.88 tok/s** (2026-11-04, plain decode): per token NPU 187 ms over 132 calls (~20 GB/s weight streaming), DeltaNet
  13 ms, attention 2 ms.
- **Prefill / long context** (by 2026-11-07): prompts in 4-token chunks through T=4 programs that share the decode weight
  buffers; DeltaNet alpha/beta on the NPU; int4 Hadamard-rotated KV attention on the NPU, KV in segments (0.27 GB per 16k,
  up to 262k). 5,462-token needle: correct answer, **prefill 13.3 tok/s, ~10 tok/s generation with speculative drafting,
  0.49 J per prompt token, 0.13 CPU cores** for the process, TPU max 76 °C.
- **Speculative decoding:** prompt-lookup drafts or PrismML's DSpark drafter (`dspark.c`, CPU trunk, LM head shared with the
  target on the NPU), verified in one T=4 pass.

## Files
| file | what |
|---|---|
| `bonsai_npu.c` | the engine: DarwinnApi2 device/buffers/graphs, per-layer program chaining, DeltaNet + attention host side, KV segments, chat/sampling, speculative decode |
| `dspark.c/.h` | DSpark drafter (follows PrismML-Eng/llama.cpp `src/models/dspark.cpp`, MIT) |
| `gpu_att.c/.h`, `gatt_test.c` | attention prep/post on the PowerVR GPU via OpenCL on the NPU's dma-bufs (exact vs CPU; not wired in: ~0.3 ms per-call sync floor) |
| `bn_vision.cpp`, `bnv_test.c` | vision front end (llama.cpp mtmd Qwen3-VL clip on the GPU via Vulkan), built as `libbn_vision.so` |
| `gemm_bench.c` | Q8_0 GEMM on the PowerVR GPU at the vision-encoder shapes |
| `ref_logits.c`, `tok_test.c` | llama.cpp CPU reference logits; tokenizer check |
| `santafe_stub.c`, `build.sh` | build: `LLAMA_DIR=<built llama.cpp turboquant tree> ./build.sh` |

## Not included
The compiled NPU programs (`desc`/`p0`/`p1`/`p2` parts under `<model_dir>`) are published on Hugging Face:
[`xThr45hx/Bonsai-27B-Tensor_G6`](https://huggingface.co/xThr45hx/Bonsai-27B-Tensor_G6) (`Bonsai-27B-Tensor_G6/` = the
`<model_dir>`; fused layout, 4.4 GB incl. the DSpark drafter programs). The offline tooling that builds them is not part of
this repository (see `NOTICE`). The engine runs as root today (`/dev/edgetpu-soc`); the no-root app
path documented for the LFM backend has not been tried with it yet.

Usage: `bonsai_npu <gguf> <model_dir> [-p prompt] [-n n] [-c ctx] [--chat] [--spec N] [--dspark f] ...` (full option list
at the top of `bonsai_npu.c`).
