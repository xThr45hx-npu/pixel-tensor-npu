# gemma3_g4 — Gemma 3 1B chat on the Tensor G4 NPU, no vendor libraries

Runs the NPU-compiled Gemma 3 1B (`Gemma3-1B-IT_int4hadamard_aot_ekv4096_G4.litertlm`, the G4 AOT build from
[litert-community/Gemma3-1B-IT-Tensor-NPU](https://huggingface.co/litert-community/Gemma3-1B-IT-Tensor-NPU) by xThr45hx)
on a Pixel 9 (Tensor G4) through `libnpu_g4`, on either of its transports.

It asks for the top power levels (`G4_WL_TPU`, `G4_WL_MEM` and `G4_PSTATE` at 6, as Google's Gemma runtime does) unless
they are set already: at `libnpu_g4`'s defaults it decodes at 4.75 instead of 19.4 tok/s.

The bundle holds three tflites:

- the NPU one: `prefill_128` and `decode`, each a single edgetpu op (a DGC0 program) whose constant inputs are its weights;
- the embedder: an int8 `[262144, 1152]` table with a scale per row (times sqrt(1152));
- the helpers: RoPE (base 1e6 global, 1e4 local), the attention masks (-100 where blocked, 512-token local window) and the
  KV-cache update. These are a few lines of arithmetic and are done on the CPU here.

The tokenizer is `common/spm_bpe.c`; `hf2spm.py` makes its model from the Hugging Face tokenizer the bundle carries
(identical ids to the `tokenizers` library on every string tested).

## Build and run

    make                 # vendor driver (/dev/edgetpu), stock Android (Termux clang or the NDK)
    make ACCEL=1         # mainline Linux DRM accel driver (/dev/accel/accel0)
    python3 hf2spm.py Gemma3-1B-IT_int4hadamard_aot_ekv4096_G4.litertlm gemma3.spm
    ./gemma3 Gemma3-1B-IT_int4hadamard_aot_ekv4096_G4.litertlm gemma3.spm -v -p "What is the capital of France?"
    ./gemma3 Gemma3-1B-IT_int4hadamard_aot_ekv4096_G4.litertlm gemma3.spm      # chat: one turn per line

Options: `-n` max new tokens, `-t` temperature (0 = greedy, the default), `-k` top-k, `-s` seed, `-v` timings.

## Speed (Pixel 9 Pro XL)

| | stock Android 17 (`make`) | mainline Linux 7.4 (`make ACCEL=1`) | Google's LiteRT-LM v0.17.0 CLI, stock Android |
|---|---|---|---|
| decode | 19.2–19.5 tok/s | 21.2–21.6 tok/s | 16.35 tok/s |
| prefill (1239-token prompt) | 626 tok/s | 625–640 tok/s | 539 tok/s |
| first token, short prompt | ~235 ms | ~240 ms | |

One decode step is ~46 ms of NPU time, a 128-token prefill block ~176 ms. Greedy output is identical run to run.
