# bonsai_npu — Bonsai-27B (1-bit) on the Tensor G6 NPU

A C engine that runs PrismML's Bonsai-27B (qwen35 hybrid: 48 DeltaNet + 16 attention layers, `Q1_0_g128` weights) with every
weight matmul on the G6 NPU. It chats in the terminal, as an OpenAI-style server, or on its own chat page, and it has
**vision**. llama.cpp is used for the vocabulary (tokenizer / detokenizer) and for the vision encoder.

## Results (Pixel 11 Pro XL)
- **69 NPU programs**, plus 65 for four tokens at a time that share their weights. **1-bit weights in the chip's own 1-bit format,
  plus fp16 scales** (until 2026-12-26: Huffman-compressed), all resident in dma-buf. Load about 5 s.
- **Matches llama.cpp** (2026-11-04): "The capital of France is" + 12 greedy tokens (17 positions) vs llama.cpp CPU
  (`ref_logits.c`): same top-1 and top-5 at every position, logit cos ≥ 0.99997, KL ≤ 0.0002, identical greedy text.
- **Decode 4.88 tok/s** (2026-11-04, plain decode, then still 132 programs): per token NPU 187 ms over 132 calls (~20 GB/s weight streaming), DeltaNet
  13 ms, attention 2 ms.
- **Prefill / long context** (by 2026-11-07): prompts in 4-token chunks through T=4 programs that share the decode weight
  buffers; DeltaNet alpha/beta on the NPU; int4 Hadamard-rotated KV attention on the NPU, KV in segments (0.27 GB per 16k,
  up to 262k). 5,462-token needle: correct answer, **prefill 13.3 tok/s, ~10 tok/s generation with speculative drafting,
  0.49 J per prompt token, 0.13 CPU cores** for the process, TPU max 76 °C.
- **Speculative decoding:** prompt-lookup drafts or PrismML's DSpark drafter (`dspark.c`, CPU trunk, LM head shared with the
  target on the NPU), verified in one T=4 pass.

- **With the drafter** (greedy, same text every run): a story 6.2 tok/s, code 11.8 tok/s (2026-12-24, Huffman-compressed weights); 6.4 and 11.7 with the 1-bit weights (2026-12-27).

## Chat page and vision
```sh
git clone https://github.com/AtomicBot-ai/atomic-llama-cpp-turboquant llama.cpp && cd llama.cpp
git checkout 8d93507        # the version we built and tested with
git apply /path/to/pixel-tensor-npu/llama/patches/turbo3-cpu-fast.patch    # vision encoder about 2x faster
cmake -B build -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4 --target llama mtmd
# here:
LLAMA_DIR=/path/to/llama.cpp ./build.sh
./bonsai-web /path/to/models       # opens http://127.0.0.1:8127/ in the browser, Ctrl-C stops it
```
`/path/to/models` holds `Bonsai-27B-Q1_0.gguf`, `Bonsai-27B-dspark-Q4_1.gguf` and `Bonsai-27B-mmproj-Q8_0.gguf` from
[prism-ml/Bonsai-27B-gguf](https://huggingface.co/prism-ml/Bonsai-27B-gguf), and the folder `Bonsai-27B-Tensor_G6/` (see below).
The server needs root (`su`) and listens on the phone only (127.0.0.1).

- PNG and JPEG, several per chat. Programs send them as `data:` URLs in `image_url`, like with OpenAI's API.
- The first word takes about 35 s with 256 rows per image (`"detail": "low"`) and about 75 s with 576. Most of that is the
  27B reading the rows on the NPU. The encoder itself runs on the CPU, in its own process without root rights.
- In our tests it read a receipt, told left from right, and kept two images apart. It misread small, odd lettering, and
  llama.cpp misread the same image.
- Memory: about 6.5 GB free for text, about 8 GB with vision. If there is not enough, the page says so.
- Don't switch the encoder to the GPU: this graph hung our phone's GPU until a reboot.

## Files
| file | what |
|---|---|
| `bonsai_npu.c` | the engine: DarwinnApi2 device/buffers/graphs, per-layer program chaining, DeltaNet + attention host side, KV segments, chat/sampling, speculative decode |
| `bonsai_serve.inc`, `webui.html` | the server (`--serve PORT`: `/v1/chat/completions` with streaming, tools, vision) and the chat page it contains |
| `vision.inc`, `pics.inc`, `bnv_enc.cpp`, `bnv_proto.h`, `img_head.h` | vision: checks, positions, and the encoder process (llama.cpp's Qwen3-VL graph on the CPU) |
| `att_frozen.inc`, `att_prep.inc` | KV cache as live NPU weights; attention prep on the CPU |
| `draft_pick.inc` | which drafts to check next |
| `bonsai_state_w.inc` | save and load a whole chat (`BN_STATE` = folder, default `~/.bonsai27`) |
| `guard.c`, `bonsai-web` | start script; `guard` makes sure the server never stays behind |
| `dspark.c/.h` | DSpark drafter (follows PrismML-Eng/llama.cpp `src/models/dspark.cpp`, MIT) |
| `gpu_att.c/.h`, `gatt_test.c` | attention prep/post on the PowerVR GPU via OpenCL on the NPU's dma-bufs (exact vs CPU; not wired in: ~0.3 ms per-call sync floor) |
| `gemm_bench.c` | Q8_0 GEMM on the PowerVR GPU at the vision-encoder shapes |
| `ref_logits.c`, `tok_test.c` | llama.cpp CPU reference logits; tokenizer check |
| `santafe_stub.c`, `build.sh` | build: `LLAMA_DIR=<built llama.cpp turboquant tree> ./build.sh` (the cmake line is in the script) |

## Not included
The compiled NPU programs (`desc`/`p0`/`p1`/`p2` parts under `<model_dir>`) are published on Hugging Face:
[`xThr45hx/Bonsai-27B-Tensor_G6`](https://huggingface.co/xThr45hx/Bonsai-27B-Tensor_G6) (`Bonsai-27B-Tensor_G6/` = the
`<model_dir>`; fused layout, 4.7 GB incl. the DSpark drafter programs; since 2026-12-27 with the chip's own 1-bit weights, checked with this engine). `attn_w/`, `dn/t4d` and `dn/cm4` were added for this version. The offline tooling that builds them is not part of
this repository (see `NOTICE`). The engine runs as root today (`/dev/edgetpu-soc`); the no-root app
path documented for the LFM backend has not been tried with it yet.

Usage: `bonsai_npu <gguf> <model_dir> [-p prompt] [-n n] [-c ctx] [--chat] [--spec N] [--dspark f] ...` (full option list
at the top of `bonsai_npu.c`).
