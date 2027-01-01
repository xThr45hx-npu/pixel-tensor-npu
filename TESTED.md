# Who ran what, on which phone

One line per real run. A new report goes in here in the same commit that uses it. **Look here before writing "not tested" anywhere.**

| What | Phone | Root | SELinux | Result | When, who |
|---|---|---|---|---|---|
| Gemma 3 1B (G3 file), this library | Pixel 8, Tensor G3, LineageOS 24 (Android 17), Termux | no | enforcing | 21.7 tok/s, multi-turn chat | 2026-12-24, [a user](https://github.com/xThr45hx-npu/pixel-tensor-npu/issues/4#issuecomment-8034805361) |
| Gemma 3 1B (G3 file), this library, direct access | Pixel 8, Tensor G3, LineageOS 24 (Android 17) | yes (`adb root`) | enforcing | 24.3 tok/s, steady to the end of a 4,095-token chat; 20 tok/s through Google's service | 2026-12-28, [George Goose](https://github.com/xThr45hx-npu/pixel-tensor-npu/issues/4#issuecomment-8180512364) |
| Gemma 4 E4B (G3 file), Edge Gallery 1.0.25 | Pixel 8, Tensor G3, 8 GB | no | enforcing | loads and chats, 4.6 tok/s in the app's benchmark | 2026-12-25, [George Goose](https://github.com/xThr45hx-npu/pixel-tensor-npu/issues/4) |
| Gemma 4 E4B (G3 file), Edge Gallery 1.0.25, all four options on at import (image, audio, thinking, speculative decoding) | Pixel 8, Tensor G3, 8 GB | no | enforcing | 4.5 tok/s; with speculative decoding 7.2 (thinking off); with thinking on 4.6 and 7.0; one run each | 2026-12-31, [George Goose](https://github.com/xThr45hx-npu/pixel-tensor-npu/issues/4#issuecomment-8244695648) |
| Gemma 4 E4B (G5 file), Edge Gallery 1.0.25 | Pixel 10 Pro Fold, Tensor G5 | not said | not said | loads and answers, tool calls and longer prompts too, no speed given | 2026-12-29, [Fatman88](https://huggingface.co/litert-community/Gemma4-E4B-IT-Tensor-NPU/discussions/1) |
| Gemma 3 1B (G3 file), Google's LiteRT-LM 0.20.1 | Pixel 8a, Tensor G3 | never rooted | stock | runs on the NPU, coherent text | 2026-12-23, another user |
| Gemma 3 1B (G4 and G3 file), Stable Diffusion 1.5, this library | Pixel 9 Pro XL, Tensor G4 | no (phone is rooted) | enforcing | same output as with root | 2026-12-23, us |
| LFM2.5-8B-A1B, llama.cpp backend | Pixel 9 Pro XL, Tensor G4 | no (phone is rooted) | enforcing | 6.3-8.4 tok/s, needs about 6.5 GB of free memory | 2026-12-23, us |
| LFM2.5-8B-A1B, `lfm_serve` | Pixel 11 Pro XL, Tensor G6 | no (phone is rooted) | enforcing | 25-30 tok/s | 2026-12-23, us |
| Llama 3.2 1B and 3B, llama.cpp backend | Pixel 11 Pro XL, Tensor G6 | no (phone is rooted) | enforcing | same text as with root | 2026-12-11, us |
| Our no-root code inside [FreeTPU](https://github.com/freesilicon/freetpu/pull/89) | another Pixel 11 Pro XL | no (adb shell user) | enforcing | everything passed | 2026-12-27, FreeTPU's author |
| LFM Studio (app), LFM2.5-8B-A1B | Pixel 11 Pro XL, Tensor G6 | no (phone is rooted) | permissive | download, loading, multi-turn chat | 2026-12-27, us, [PR #6](https://github.com/xThr45hx-npu/pixel-tensor-npu/pull/6) |
| `jax.jit` through `backends/pjrt` (10 simple steps, 4-bit matrix) | Pixel 11 Pro XL, Tensor G6 | yes | permissive | off by 3.5e-4 at most | 2026-12-29, us |
| `torch.compile(backend="tpu")` with torch_tpu, and torch_xla 2.9.0, through `backends/pjrt`, x86 under FEX | Pixel 11 Pro XL, Tensor G6 | yes | permissive | adding two arrays, exact | 2026-12-29, us |
| torch_tpu 0.3.0 built for ARM, PyTorch 2.15.0, through `backends/pjrt`, native, no FEX (`tests/torch_tpu_arm.py`) | Pixel 11 Pro XL, Tensor G6 | yes | permissive | adding two arrays, exact; an unknown step stops with its name | 2026-12-30, us |
| SmolLM2-360M-Instruct, 32 layers, in plain JAX through `backends/pjrt` (`tests/jax_chat.py`): everything in one NPU call per word | Pixel 11 Pro XL, Tensor G6 | yes | permissive | 69 of 69 next words as in float32, two questions in one conversation, about 27 ms per word | 2027-01-01, us |
| GGUF files as they are, through an unmodified llama.cpp (b12608) and `backends/ggml_graph`, whole graph on the NPU: SmolLM2 360M, Gemma 3 270M, Qwen3 0.6B, Llama 3.2 1B and 3B, Bonsai 1.7B (1 bit); also `llama-server` with two chats and a chat of 1,100 words | Pixel 11 Pro XL, Tensor G6 | yes | permissive | every clear next word as on the CPU or in float32; 17 to 81 ms per word | 2027-01-01, us |
| `torch.compile` with `backends/pytorch`, native in Termux | Pixel 11 Pro XL, Tensor G6 | yes | permissive | whole transformer layer (width 2,048, 32 / 8 heads, 16 words), off by 1.2e-4 | 2026-12-29, us |

**Needs root today:** Stable Diffusion on the Tensor G6 (tried without on 2026-12-27: the text encoder does not load), Bonsai 27B, Qwen4 35B. LFM2.5-24B-A2B (without root it loads, but then 16 GB of RAM are not enough, 2026-12-27).
