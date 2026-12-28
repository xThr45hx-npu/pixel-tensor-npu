# Who ran what, on which phone

One line per real run. A new report goes in here in the same commit that uses it. **Look here before writing "not tested" anywhere.**

| What | Phone | Root | SELinux | Result | When, who |
|---|---|---|---|---|---|
| Gemma 3 1B (G3 file), this library | Pixel 8, Tensor G3, LineageOS 24 (Android 17), Termux | no | enforcing | 21.7 tok/s, multi-turn chat | 2026-12-24, [a user](https://github.com/xThr45hx-npu/pixel-tensor-npu/issues/4#issuecomment-8034805361) |
| Gemma 3 1B (G3 file), Google's LiteRT-LM 0.20.1 | Pixel 8a, Tensor G3 | never rooted | stock | runs on the NPU, coherent text | 2026-12-23, another user |
| Gemma 3 1B (G4 and G3 file), Stable Diffusion 1.5, this library | Pixel 9 Pro XL, Tensor G4 | no (phone is rooted) | enforcing | same output as with root | 2026-12-23, us |
| LFM2.5-8B-A1B, llama.cpp backend | Pixel 9 Pro XL, Tensor G4 | no (phone is rooted) | enforcing | 6.3-8.4 tok/s, needs about 6.5 GB of free memory | 2026-12-23, us |
| LFM2.5-8B-A1B, `lfm_serve` | Pixel 11 Pro XL, Tensor G6 | no (phone is rooted) | enforcing | 25-30 tok/s | 2026-12-23, us |
| Llama 3.2 1B and 3B, llama.cpp backend | Pixel 11 Pro XL, Tensor G6 | no (phone is rooted) | enforcing | same text as with root | 2026-12-11, us |
| Our no-root code inside [FreeTPU](https://github.com/freesilicon/freetpu/pull/89) | another Pixel 11 Pro XL | no (adb shell user) | enforcing | everything passed | 2026-12-27, FreeTPU's author |
| LFM Studio (app), LFM2.5-8B-A1B | Pixel 11 Pro XL, Tensor G6 | no (phone is rooted) | permissive | download, loading, multi-turn chat | 2026-12-27, us, [PR #6](https://github.com/xThr45hx-npu/pixel-tensor-npu/pull/6) |

**Needs root today:** Stable Diffusion on the Tensor G6 (tried without on 2026-12-27: the text encoder does not load), Bonsai 27B, Qwen4 35B. LFM2.5-24B-A2B (without root it loads, but then 16 GB of RAM are not enough, 2026-12-27).
