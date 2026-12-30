# gemma3_g4 — Gemma 3 1B chat on the Tensor G4 NPU, no vendor libraries

Runs the NPU-compiled Gemma 3 1B (`Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G4.litertlm`, the G4 AOT build from
[litert-community/Gemma3-1B-IT-Tensor-NPU](https://huggingface.co/litert-community/Gemma3-1B-IT-Tensor-NPU) by xThr45hx; the earlier `int4hadamard` file, now in `past_releases/` there, runs too)
on a Pixel 9 (Tensor G4) through `libnpu_g4`: the same binary runs on the vendor driver (root), without root through Google's Tachyon
service, and on the mainline Linux driver.

It runs at the top NPU and memory clock, and `-v` prints the clock it got. At the vendor library's low level (`G4_PSTATE=3`) it decodes at
4.75 instead of 19.4 tok/s.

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

    make                 # stock Android (Termux clang or the NDK) or mainline Linux; the driver is found at run time (Android: with or without root)
    python3 hf2spm.py Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G4.litertlm gemma3.spm
    ./gemma3 Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G4.litertlm gemma3.spm -v -p "What is the capital of France?"
    ./gemma3 Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G4.litertlm gemma3.spm      # chat: one turn per line

Options: `-n` max new tokens, `-t` temperature, `-k` top-k, `-P` top-p, `-s` seed, `-v` timings. Without `-t`, `-k` and `-P` it uses the settings in the bundle's
metadata, and if there are none 1.0 / 64 / 0.95, as in Google's Gemma files and Edge Gallery. `-t 0` always takes the likeliest word (this was the default before).

**Long chats can get stuck** replaying earlier answers, from about the eighth question on. It comes from how the file was converted, not from the phone or this program: a Pixel 8 and a
Pixel 9 do it at the same places, and Google's LiteRT-LM does it with the G4 file too. Sampling makes the copies less exact but does not cure it. Starting a new chat helps. We are working on it.

## Pixel 8 (Tensor G3), without root

The G3 build of the same model goes through the same program. **It runs on a Pixel 8:** [a user](https://github.com/xThr45hx-npu/pixel-tensor-npu/issues/4#issuecomment-8034805361) built it in Termux and got 21.7 tok/s, without root and with SELinux enforcing,
multi-turn chat included. On a Pixel 9 it gives the same text as the G4 build.

**Older Pixel 8 client libraries:** Google's NPU client library on the phone has a version of its own, printed at the start (`southbound 0.14` on a Pixel 8a). Below 0.15 it cannot take buffers the usual
way, so this program then uses AHardwareBuffers. **That should work now, but nobody has confirmed it on such a phone yet**: it was tested by forcing the old path on a Pixel 9 (`G4_SB_VERSION=0.14`), with the same
text and speed. If it fails, LiteRT-LM is known to work there: see "LiteRT-LM from an adb shell" on the [model card](https://huggingface.co/litert-community/Gemma3-1B-IT-Tensor-NPU).

In [Termux](https://github.com/termux/termux-app/releases) on the phone, with about 2 GB of free storage:

    pkg install git clang make python curl
    git clone https://github.com/xThr45hx-npu/pixel-tensor-npu
    cd pixel-tensor-npu/models/gemma3_g4
    curl -LO https://huggingface.co/litert-community/Gemma3-1B-IT-Tensor-NPU/resolve/main/Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G3.litertlm
    make
    python3 hf2spm.py Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G3.litertlm gemma3.spm
    ./gemma3 Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G3.litertlm gemma3.spm -v -p "What is the capital of France?"

It should print `using Google's Tachyon service (no root needed), southbound <version>`, then the answer and the timings (`-v`). If it stops with an error, that message and the
output of `adb logcat -d | grep -i -E "tachyon|edgetpu"` say the most.

**From a computer over adb,** with the Android NDK (tested as the adb shell user on a Pixel 9, G3 and G4 file):

    make CC=$NDK/toolchains/llvm/prebuilt/<host>/bin/aarch64-linux-android35-clang
    python3 hf2spm.py Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G3.litertlm gemma3.spm
    adb push gemma3 gemma3.spm Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G3.litertlm /data/local/tmp/
    adb shell "cd /data/local/tmp && chmod 755 gemma3 && ./gemma3 Gemma3-1B-IT_w4a16_int8kv_aot_ekv4096_G3.litertlm gemma3.spm -v -p 'What is the capital of France?'"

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

Without root the last build decodes at 24.0-24.6 tok/s (26.1-26.9 with root, same text) and reads a 1,058-token prompt at 519-532 tok/s
(529-543). Edge Gallery 1.0.25 decodes the same file at 21.5 tok/s. The G3 file, run on the same phone, gives the same text. See "Without root" in [`g4/README.md`](../../g4/README.md).

One decode step of the earlier file is ~46 ms of NPU time, a 128-token prefill block ~176 ms. Greedy output is identical run to run.
