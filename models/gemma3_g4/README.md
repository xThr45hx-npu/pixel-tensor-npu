# gemma3_g4 — Gemma 3 1B chat on the Tensor G4 NPU, no vendor libraries

Runs the NPU-compiled Gemma 3 1B (`Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G4.litertlm`, the G4 AOT build from
[litert-community/Gemma3-1B-IT-Tensor-NPU](https://huggingface.co/litert-community/Gemma3-1B-IT-Tensor-NPU) by xThr45hx; the earlier `int4hadamard` file, now in `past_releases/` there, runs too)
on a Pixel 9 (Tensor G4) through `libnpu_g4`: the same binary runs on the vendor driver and on the mainline Linux one.

It asks for the top power levels (`G4_WL_TPU`, `G4_WL_MEM` and `G4_PSTATE` at 6, as Google's Gemma runtime does) unless
they are set already: at `libnpu_g4`'s defaults it decodes at 4.75 instead of 19.4 tok/s.

The bundle holds three tflites:

- the NPU one: `prefill_128` and `decode`, each a single edgetpu op (a DGC0 program) whose constant inputs are its weights;
- the embedder: an int8 or int4 `[262144, 1152]` table with a scale per row (times sqrt(1152));
- the helpers: RoPE (base 1e6 global, 1e4 local), the attention masks (-100 where blocked, 512-token local window) and the
  KV-cache update. These are a few lines of arithmetic and are done on the CPU here.

It also runs the G4 (and G3) `w4a16` builds: int4 embedder, float or int8 KV cache (told by the tensor sizes; an int8 layer's new rows
and its cache share one scale, so rows are copied as they are), and bundles compiled per signature, where each program carries its own weights.

The tokenizer is `common/spm_bpe.c`; `hf2spm.py` makes its model from the Hugging Face tokenizer the bundle carries
(identical ids to the `tokenizers` library on every string tested).

## Build and run

    make                 # stock Android (Termux clang or the NDK) or mainline Linux; the driver is found at run time (Android: run it as root)
    python3 hf2spm.py Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G4.litertlm gemma3.spm
    ./gemma3 Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G4.litertlm gemma3.spm -v -p "What is the capital of France?"
    ./gemma3 Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G4.litertlm gemma3.spm      # chat: one turn per line

Options: `-n` max new tokens, `-t` temperature (0 = greedy, the default), `-k` top-k, `-s` seed, `-v` timings.

## Speed (Pixel 9 Pro XL)

The first table was measured with the earlier `int4hadamard` file.

| | stock Android 17 | mainline Linux 7.4 | Google's LiteRT-LM v0.17.0 CLI, stock Android |
|---|---|---|---|
| decode | 19.2–19.5 tok/s | 21.2–21.6 tok/s | 16.35 tok/s |
| prefill (1239-token prompt) | 626 tok/s | 625–640 tok/s | 539 tok/s |
| first token, short prompt | ~235 ms | ~240 ms | |

G4 builds compared on stock Android 17 (3 alternating rounds on an idle phone; 128 tokens of decode, 1,114-token prompt). With the
phone in use the last one gave 22.1 to 25.8 tok/s:

| build | decode | prefill |
|---|---|---|
| int4 + Hadamard (the earlier G4 file) | 19.4 tok/s | 636 tok/s |
| w4a16 (GPTQ-OCTAV int4, float activations) | 19.9 tok/s | 569 tok/s |
| w4a16 + int8 KV cache | 25.7 tok/s | 580 tok/s |

One decode step of the earlier file is ~46 ms of NPU time, a 128-token prefill block ~176 ms. Greedy output is identical run to run.
