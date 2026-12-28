# lfm2_onecall — LFM2.5-8B-A1B one-call engine + OpenAI-compatible server

A standalone C engine for [LFM2.5-8B-A1B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B) on the Tensor G6 NPU. Each token is a
**chain of NPU calls with no CPU glue between them** (47 calls per decode token: per-layer mixers for attention / short conv +
MoE routing, the experts as looped programs, dense layers, head); the host only embeds the token, applies RoPE and samples.
Prompts are prefilled in batched chunks. Context past 4,096 tokens runs as 4,096-cell segments whose attention partials are
merged on the NPU, up to 131,072 cells. `lfm_serve` is an OpenAI-compatible HTTP server (`/v1/chat/completions` with streaming
and tool calls, `/v1/models`) with the same chat template and thinking controls as llama-server, and with a [chat page](#chat-page) for the browser.

The NPU programs, tokenizer and offsets are on Hugging Face:
[xThr45hx/LFM2.5-8B-A1B-Tensor_G6](https://huggingface.co/xThr45hx/LFM2.5-8B-A1B-Tensor_G6), folder `onecall/`, plus
`Tensor_G6_kernels/` (looped expert program + layout map) and the GGUF (token embedding + experts, packed at load).

## Results (Pixel 11 Pro XL, 2026-12-12 .. 12-17, same GGUF)

| | lfm_serve | llama.cpp + ggml-g6npu |
|---|---|---|
| decode, short context | **30.8–33.6 tok/s** (26–31 in real agent tasks) | 11.5–11.6 tok/s (11–12 in the same tasks) |
| prompt, 897 tokens | **739 tok/s** (808 with `--pf-fused`) | 268 tok/s |
| prompt, 3,000 / 16,384 tokens | **748 / 449 tok/s** | — |
| first 33.9k-token prompt | **88.9 s** | 232 s |
| decode at 34k / 66k / 104k tokens of context | **21.8 / 17.3 / 13.8 tok/s** | 7–9 / 6.2 / 4.3 tok/s |
| 22-prompt behaviour suite / agent tool tests | 15–16 of 22 / 14 of 18 | 15 of 22 / 14 of 18 |

Attention vs float attention over the same int8 cache: cosine ≥ 0.99986 at 8k–122k tokens, no drift with segment count.
Needles found at 17k and 65k; in a 122k prompt a needle ~12k back is found, ones ~61k / ~91k back are missed by both paths
(the model, not the numerics). Prompt reuse is canonical: prefill chunks are cut at absolute positions, so a resumed prompt
gives the same numbers as a fresh one.

## Build and run (on the phone, in Termux)
No root? Use the blocks under [Without root](#without-root) instead. With root, build and download once (7.7 GB, use Wi-Fi; if the download breaks off, run the last line again):
```sh
pkg install -y git clang make zstd curl jq &&
git clone https://github.com/xThr45hx-npu/pixel-tensor-npu ~/pixel-tensor-npu &&
cd ~/pixel-tensor-npu/models/lfm2_onecall && make &&
bash get_model.sh ~/lfm25
```
Then start it, every time:
```sh
cd ~/lfm25 && cat model_complete &&
su -c "cd $PWD && LFM_KERNELS=Tensor_G6_kernels G6_MPS=6 G6_WL_TPU=6 G6_WL_MEM=6 \
  LD_LIBRARY_PATH=/system/lib64:/vendor/lib64:$PREFIX/lib \
  $HOME/pixel-tensor-npu/models/lfm2_onecall/lfm_serve --port 8102 --ctx 128000 \
  --progs onecall/progs --pf onecall/pf --assets onecall/assets \
  --long-progs onecall/progsL --long-pf onecall/pfL"
```
When it says `listening on`, open `http://127.0.0.1:8102/` in the browser ([chat page](#chat-page)). Ctrl-C stops it.

Options: `--host`, `--port`, `--alias NAME`, `--ctx N` (default 4096; larger contexts need `--long-progs` / `--long-pf`),
`--pf none` (token-by-token prompts), `--pf-fused` (fused prefill attention programs: +~1.1 GB, a little faster below 4k
tokens), `--reuse canonical|max`. Without `--progs` / `--pf` / `--assets` the defaults are `progsV`, `pf`, `assets`,
`progsL`, `pfL` under `$LFM_ONECALL_DIR` (default: the current directory). `LFM_KERNELS` defaults to `./kernels`.
Device access: root, an app uid on the EdgeTPU allowlist, or **no root at all** (next section). Memory: ~6.3 GB of NPU buffers
(dma-buf) at 131,072 cells.

## Without root
For a Pixel 11 Pro XL with about 7 GB of free memory. In [Termux](https://github.com/termux/termux-app), once (7.7 GB, use Wi-Fi; if the download breaks off,
run the last line again):
```sh
pkg install -y git clang make zstd curl jq &&
git clone https://github.com/xThr45hx-npu/pixel-tensor-npu ~/pixel-tensor-npu &&
cd ~/pixel-tensor-npu/models/lfm2_onecall && make &&
bash get_model.sh ~/lfm25
```
Then, every time:
```sh
cd ~/lfm25 && cat model_complete &&
LFM_KERNELS=Tensor_G6_kernels LD_LIBRARY_PATH=/system/lib64:/vendor/lib64:$PREFIX/lib \
  ~/pixel-tensor-npu/models/lfm2_onecall/lfm_serve --port 8102 --ctx 32768 \
  --progs onecall/progs --pf onecall/pf --assets onecall/assets \
  --long-progs onecall/progsL --long-pf onecall/pfL
```
The first lines look like a crash (`INTERNAL: Failed to open device fd from EdgeTPU service`, a stack trace). **That is normal without root:** Google's library reports that the direct way is closed,
and the next lines should say `using the Tachyon service (no root)` and `transport: Tachyon` (`direct` = it is using root access). It loads for up to a minute, then says `listening on`. Open `http://127.0.0.1:8102/` in the browser
([chat page](#chat-page)). Ctrl-C stops it. If it does not work, please open an issue with everything it printed and your phone model.

**How it works:** when the NPU device cannot be opened, the engine uses Google's Tachyon service, which stock Android lets every app use, and sends the 47 programs
of each token as one graph. Measured on 2026-12-23, same binary, `--ctx 32768`; larger contexts have not been tried without root:

| | without root | with root |
|---|---|---|
| decode, short prompts | 25-30 tok/s | 28-32 tok/s |
| decode after a 5,012-token prompt | 24-27 tok/s | 28 tok/s |
| 5,012-token prompt | 474-517 tok/s | 666-726 tok/s |
| peak memory | 6.1-6.8 GB | 5.7 GB |

- **Same text:** greedy answers identical in 14 of 14 cases (12 prompts, the 5,012-token prompt, a 1,673-word story).
- **Tested without root on a rooted phone:** a Pixel 11 Pro XL (16 GB), as a normal app user with SELinux enforcing. Not yet on a phone that was never rooted. Reports are welcome.
- It needs about 7 GB of free memory, so a 12 GB phone is probably too small. Not tested.
- A hot phone (battery at 42 °C) slowed down to about 20 tok/s in a 2,200-token answer; at 40 °C it stayed at 28-29. The same happens with root.
- Loading takes 45-66 s, against about 40 s with root.

## Chat page
Open `http://127.0.0.1:8102/` in the phone's browser while the server runs. The page (`webui.html`) is compiled into the server: nothing to install, nothing loaded from the internet, it works in airplane mode.

- Answers appear while they are written, with Stop, Retry, Copy and tokens per second. `/clear` starts a new chat.
- Thinking off / short / medium / long, folded away when done. Known gap: on some questions the model skips the thinking block and answers directly, or thinks inside the answer.
- Chats, instructions, temperature and length limit are kept in the browser, not on the server.
- With `LFM_TOKEN`, enter the token in the page's settings.

`LFM_QUIT_MS=600000` stops the server 10 minutes after the last request and frees its memory. An open, visible page asks every 15 s, so it keeps the server alive. From Termux, `termux-open-url http://127.0.0.1:8102/` opens it.

## Access and power
Access: the server listens on 127.0.0.1. Programs can use it; web pages only when they are served from this phone (`http://localhost`), so a web
site open in the browser cannot. `LFM_CORS=https://my.site` (comma list, `*` = every site) lets a web front end in, `LFM_HOSTS=name` adds host
names, `LFM_TOKEN=secret` asks for `Authorization: Bearer secret`. Control tokens written inside user or tool text (`<|im_end|>` ...) reach the
model as plain text. A small model may still obey what such text says: let the program that runs tools ask first.
After 3 s without a request (`LFM_IDLE_MS`) the server releases the NPU and memory power lock and takes it again for the next one: about 1.5 W less
for the whole phone, same time to the next answer (0.24 against 0.23 s).

## Files
| file | what |
|---|---|
| `engine.c`, `engine.h` | engine library: program loading, expert packing from the GGUF, decode chain, batched prefill, segmented long context, conv-state snapshots for multi-turn reuse |
| `lfm_serve.c` | HTTP server, sampling, streaming, prompt reuse |
| `webui.html` | the chat page, built into the server |
| `get_model.sh` | downloads the model files from Hugging Face, resumes, checks them |
| `chat.c`, `chat.h` | chat template in C (byte-identical to llama-server's rendering on 12 agent-style prompts) and the tool-call parser |
| `tok.c`, `tok.h`, `unicode_flags.h` | byte-level BPE tokenizer (`tok.bin` from the HF assets) |
| `pack24.c`, `pack24.h` | expert packing for LFM2.5-24B-A2B (programs and how to start it: [LFM2.5-24B-A2B-Tensor_G6](https://huggingface.co/xThr45hx/LFM2.5-24B-A2B-Tensor_G6)) |

cJSON comes from `apps/agentc/`.
