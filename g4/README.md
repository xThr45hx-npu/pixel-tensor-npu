# libnpu_g4 — raw Tensor G4 (Pixel 9) NPU runtime + llama.cpp backend

`libnpu_g4` runs DGC0 v5 (G3/G4 DarwiNN) programs on the Pixel 9 / Tensor G4 NPU ("rio") with **no vendor libraries at all**:
only kernel driver ioctls and firmware VII commands, with every descriptor built by our own code. The binaries link libc
and libdl only. `backends/ggml` puts it under llama.cpp.

## Results (Pixel 9 Pro XL, komodo)
- **Runtime vs Google's library** (2026-11-19): outputs 12/12 byte-identical to `libedgetpu_util.so` across 10 models (1–6
  inputs, 1 or 3 outputs, clusters 0 and 2, embedded and external parameter segments, runtime scratch, a 79 MB MLP);
  descriptors 30/30 byte-identical to the vendor capture; 10 models resident in one process.
- **Queued VII submission** (2026-11-20): firmware queue ~14 deep, 64-descriptor ring; per call 0.294 → 0.086 ms
  (512×2048 FC), outputs byte-identical.
- **LFM2.5-8B-A1B with every matmul and attention on the NPU** (2026-11-20/21): dense layers int4 + block Hadamard,
  rotated per-channel int4 experts fused per (token, expert), LM head in slices, attention from an fp16 KV mirror in NPU
  memory (log-sum-exp merge over segments); norms, conv and router run on one CPU thread inside the backend.
  - Quality (wikitext-2, KLD vs a BF16-dense CPU reference): NPU int4 + Hadamard **0.271** mean / **3.53** max vs stock Q4_0
    on the CPU 0.285 / 9.77. NPU attention vs CPU attention: per-head cos min 0.998; 3,062-token needle answered the same,
    64 greedy tokens byte-identical.
  - Speed: decode **88 ms/token (~11.4 tok/s)**, flat to the end of long streams (server 11.1–11.6 tok/s); prompts
    **112 tok/s** (3,062 tokens) to **142 tok/s** (781 tokens). A cool CPU-only burst is faster at generation
    (llama-bench tg32 22.7, pp64 80.3) — the NPU's win is sustained work:
  - **Sustained 4,000 tokens, cool start, same server settings:** NPU 360 s (11.16 tok/s, flat, big cores 28 → 40 °C,
    skin +6.5 °C); CPU-only 899 s, big cores 75–91 °C, throttled at ~11 min, last 100 tokens at 0.5 tok/s.
    **2.5× faster over the run, ~45 °C cooler.**
- **Faster LFM2.5-8B-A1B: expert views stay loaded, prompt chunks overlap** (2026-12-22, Pixel 9 Pro XL, `-c 8192`; tokens and
  log-probabilities identical to the version before):

  | tok/s | stock Android, before | stock Android | mainline Linux 7.4 |
  |---|---|---|---|
  | prompt, 806 tokens | 140 | 196-199 | 200 |
  | prompt, 3,116 tokens | 135 | 194 | 195 |
  | decode, 128 tokens | 10.3-10.4 | 11.1-11.2 | 13.9 |

  It takes ~0.3 GB more memory (5.1 -> 5.4 GB, measured on mainline). `G4NPU_EXPERT_CLIENTS` sets the extra NPU clients the
  experts run in (default 4).

## Layout
| path | what |
|---|---|
| `src/npu_g4.c`, `include/npu_g4.h` | the library: `g4_open`, `g4_alloc`, `g4_load[_file]`, `g4_run`, queued `g4_submit_*` / `g4_wait`, views, `g4_unload`, `g4_close` |
| `tools/` | `g4run` (run programs), `g4desc` (DGC0 parse, no device), `g4pipe` (sync vs queued), `g4limit`, `g4viewbench`, `g4tfl` (load + time every program of a compiled tflite or `.litertlm`, in place); DGC0/FlatBuffer inspectors; `split_dgc0.py` (compiled tflite → program) |
| `src/g4_tflite.c`, `include/g4_tflite.h` | compiled-tflite reader: the programs and their external weight segments without splitting the file, constant tensors (used by `models/gemma3_g4` and `models/qwen35_g4`) |
| `include/drm/edgetpu_accel.h` | uAPI of the mainline Linux DRM accel driver for this NPU (the driver is not upstream yet) |
| `tools/layout/` | measure where each weight lands in a compiled FC program's params by running probe programs on the NPU (`fmap.py` bf16, `i4map.py` int4, `colmap.py`) |
| `tools/gguf/` | build the recipe GGUF (dense tensors swapped from a BF16 donor) |
| `tests/check_desc.py` | byte-exact descriptor test vs vendor captures (bring your own models + captures from `re/vii_capture.c`) |
| `re/` | `vii_capture.c` (LD_PRELOAD capture of the vendor flow), `g4probe*.c` (oracle through `libedgetpu_util.so`), `g4raw.c` (first fully raw dispatch) |
| `backends/ggml/` | `ggml-g4npu` llama.cpp backend + `wire_g4npu.sh` + `llama-kv-restore-hook.patch` (re-syncs the NPU KV mirror after a prompt-cache restore) |
| `scripts/` | on-device server launcher (`lfm-server.sh`), sustained/thermal bench, eval + KLD scripts |

## Transports
`g4_open` picks the kernel driver at run time, so one build runs on both and everything on top of `libnpu_g4` gets both:
1. the mainline Linux DRM accel driver, if a node in `/dev/accel` belongs to it (its DRM driver name is `edgetpu`; other
   accelerators have nodes there too). GEM buffers and SUBMIT/WAIT ioctls, the kernel owns sequence numbers and client IDs;
   [kernel tree](https://github.com/Trijal08/kernel-mainline), `drivers/accel/edgetpu`. `G4_ACCEL_NODE=<path>` forces a node.
2. else the vendor driver (`/dev/edgetpu`) of stock Android, which needs root;
3. else, on Android **without root**, Google's Tachyon compute service (`src/npu_g4_tachyon.inc`), next section.
   `G4_TRANSPORT=tachyon` forces it (also as root), `=direct` forbids it.

**Speed.** Programs run at the top NPU and memory clock (1119 and 3744 MHz on a Pixel 9), and both go down again after half a second
without work (`G4_IDLE_MS`, 500). Nothing to set. Before 2026-12-25 the default was the vendor library's low level: 226 MHz, 5x
slower. EmbeddingGemma, 256 tokens, Pixel 9 Pro XL on the charger:

| | one run | NPU power while running | waiting, device open |
|---|---|---|---|
| default | 35 ms | 2.4 W | 226 MHz, 0.003 W |
| `G4_PSTATE=3` (slower, cooler) | 168 ms | 0.3 W | 226 MHz, 0.001 W |

`G4_WL_TPU` / `G4_WL_MEM` set a fixed wake lock instead, held until `g4_close`, also while nothing runs (memory stays at 3744 MHz, about
0.3 W more). Never {6, 6} together with `G4_PSTATE=3`: that has stalled the firmware. On mainline Linux the lock is not raised by itself,
set all three to 6 there, as the programs in `models/` do. `g4_clock_start()` / `g4_clock_stop()` give the average NPU clock: print it with every benchmark.
On the vendor driver buffers are CPU-cached: `g4_flush` / `g4_flush_range` after writing, `g4_invalidate` before reading.

## Without root (Android, Tensor G3 and G4)
Any app and the adb shell may use the service: stock Android's own SELinux rules allow it, there is no allowlist, and the device node is
never opened. The library loads the programs through the public vendor library `libedgetpu_litert.so`; the API is the same. Tested 2026-12-23 on a Pixel 9 Pro XL (Android 17), same binary as the direct path run as root:

| | without root | with root | output |
|---|---|---|---|
| Gemma 3 1B, decode | 24.0-24.6 tok/s | 26.1-26.9 tok/s | same text (6-turn chat, 1,058-token prompt) |
| Gemma 3 1B, prompt of 1,058 tokens | 519-532 tok/s | 529-543 tok/s | |
| Stable Diffusion 1.5 UNet, 4 steps, 22 programs | 5.0-5.3 s | 4.7 s | same PNG, byte for byte |
| LFM2.5-8B-A1B in `llama-server` (`backends/ggml`, 6 helper processes), decode | 6.3-8.4 tok/s | 14.0-15.5 tok/s | same text (4 questions, greedy) |
| LFM2.5-8B-A1B, prompt of 880 tokens | 117-119 tok/s | 177-229 tok/s | |
| Gemma 3 1B and Stable Diffusion at the same time, two processes | 16.1 tok/s and 6.9 s | one process at a time | same text, same PNG |

- **SELinux enforcing:** Gemma 3 (the G4 file and the G3 file) and Stable Diffusion as a plain app user, and one program as the adb shell user, with
  enforcing on and the phone's EdgeTPU `allow_unlisted_app` switches off: same outputs as before, no denial logged. In the same run `/dev/edgetpu-soc` was refused.
  LFM2.5-8B-A1B the same way as the adb shell user (server and helpers), and the helper test also as a plain app user.
- **Against Google's app:** Edge Gallery 1.0.25 with the same Gemma 3 G4 file on the NPU, same 17-token prompt, 491 tokens, on battery, three alternating rounds:
  **24.1-24.2 tok/s** here, 21.5 there. First token 323-344 ms here, 320-344 ms there.
- **Confirmed on a Pixel 8 (Tensor G3)** by [a user](https://github.com/xThr45hx-npu/pixel-tensor-npu/issues/4#issuecomment-8034805361): Gemma 3 1B through this library in Termux, no root, SELinux enforcing, 21.7 tok/s. All reports: [TESTED.md](../TESTED.md).

Notes:
- `g4_open` prints `using Google's Tachyon service (no root needed)` when it goes this way.
- Call `g4_main_env(argv)` first in `main()`: Google's client library is only visible to a process started with
  `LD_LIBRARY_PATH=/system/lib64:/vendor/lib64` (in that order), so it restarts the program with it.
- Use `g4_alloc_uncached` for big buffers the CPU only writes, such as KV caches. The service cleans cached ones from the CPU cache at every run:
  Gemma 3 decoded at 21.3 instead of 24.4 tok/s.
- The service does not keep queued runs in order when one reads what the one before wrote (20-26 of 60 chains of 12 came out wrong), so `g4_submit_run` waits for
  a run it depends on. Independent runs do overlap.
- One process can hold about 150 programs. That is the firmware's limit, and more clients in the same process do not raise it, but it is counted per process:
  the first `g4_open` works in the program itself, **every further one starts a helper process** (the same executable, turned into a helper by `g4_main_env`).
  Buffers are handed over as file descriptors and never copied. `g4_load_view` works on those clients, not on the first one.
- **LFM2.5-8B-A1B without root is experimental** (6.3-8.4 tok/s, 14.0-15.5 with root). It keeps all its 704 expert programs loaded in 6 helpers. Google's service holds its own copy of their weights, so it needs **about 6.5 GB of free
  memory** (tested on a 16 GB phone) and refuses to start with less: started right after another server had closed, with that one's memory not yet free, a run once hung for
  seconds. For one word at a time it is half as fast as with root: each of the ~170 NPU calls per token is a message to the service.
  Keep the default prompt batch (`-ub 512`): a helper takes a limited number of waiting runs (~250 answers + ~420 requests on Android), and a much larger batch could, by the code,
  leave program and helper waiting for each other. It has not been seen; tested with an 880-token prompt.
  With the screen off (phone dozing, on battery) both get slower: 4.2-4.7 tok/s without root, 10.1-11.4 with.
- Google's client library ends the process if two threads call it at once: call `libnpu_g4` from one thread at a time.
- The power levels are set per program here (default 6, the fastest; `G4_PSTATE`, `G4_WL_MEM`; 7 and 8 are much slower), and the service lets go of them after each run.
- An app with targetSdk 37 or higher has to declare its NPU use in the manifest, or the service refuses it (from the service's own messages, not tested).

## Build / run
```
./build.sh                                  # out/libnpu_g4.a, .so, g4run, g4desc
out/g4run -n 10 model.dgc0                  # without root; as root: su 0 -c 'out/g4run -n 10 -o /tmp model.dgc0'
out/g4desc parse model.dgc0                 # no device needed
backends/ggml/wire_g4npu.sh <llama.cpp>     # then cmake -DGGML_G4NPU=ON; patch -p1 < backends/ggml/llama-kv-restore-hook.patch
```
Backend env: `G4NPU_KERNELS=<dir with manifest.txt>` (kernels: see "Not included"), `G4NPU_EXPERTS=rot`, `-fa on`,
`--cache-ram` works with the hook patch (full list at the top of `ggml-g4npu.cpp`). On stock Android it runs with or without root (see "Without root").

**No silent CPU runs:** when the NPU cannot be opened, or a weight matrix, the MoE experts or attention would land on the CPU, llama.cpp stops at start and says
which and why. `G4NPU_ALLOW_CPU=1` allows the CPU for those (off by default; experts rotated for the NPU give nonsense there), `G4NPU_DISABLE=1` leaves the NPU out. Norms, RoPE, the router, the short convolutions
and the KV cache still run on the CPU between the NPU programs.

## Programs written without a compiler
23 small programs (256 outputs, 8, 4, 2 and 1 bit weights, one row per call), the generator that writes them and a tool to pour in your own weights:
[`no_compiler/`](https://huggingface.co/xThr45hx/Tensor_G4-NPU-kernels/tree/main/no_compiler) on Hugging Face. `g4run` checks them on the phone. Thanks to
[FreeTPU](https://github.com/freesilicon/freetpu), whose open documentation of the newer Tensor NPUs helped us read the G4's instructions.

## Not included
Compiled NPU programs. The LFM2.5-8B-A1B set for `G4NPU_KERNELS` (FC / expert / attention templates) is on Hugging Face:
[`xThr45hx/Tensor_G4-NPU-kernels`](https://huggingface.co/xThr45hx/Tensor_G4-NPU-kernels), folder `g4npu_kernels16/`. Also not
here: test `.dgc0` models, vendor descriptor captures, and the offline tooling that builds the programs (see `../NOTICE`).

## Protocol (recovered with `re/vii_capture.c`, an LD_PRELOAD on the vendor flow)

**Device and group setup**
1. Open `/dev/edgetpu`.
2. `CREATE_GROUP` `_IOW(0xED,0x06,20)` with {12, 6, 48, 24, 0x58}.
3. `SET_EVENTFD` {0, efd}, then `_IO 0x08` (finalize), then `SET_EVENTFD` {1, efd2}.
4. Map two 512 KB scratch buffers with `MAP_DMABUF` `_IOWR(0xED,0x11,40)` (flags 4, die 0).
5. `_IO 0x1a` (wake lock), then `_IOR(0x1b,16)` (firmware version).

**VII commands**
- Each command is `_IOWR(0xED,0x23,80)` with code 0x0000.
- Each descriptor is a FlatBuffer in its own dma-buf (MAP flags 0, die 0xffffffff). The dma size is the next power
  of two.
- The response comes back through the eventfd plus `_IOWR(0xED,0x24,24)` {seq, code, cluster, client, retval}.
  ENOENT means no response is queued yet.

| type | when | prio / qos / cluster bits | descriptor |
|---|---|---|---|
| 5 | open, ×2 | 11 / 0 / 1<<i | scratch {va, size} for cluster i |
| 6 | open | 10 / 2 / 0x01 | {3, 1} (TPU + memory wake) |
| 3 | load | 11 / 0 / 1<<cluster | {exec {va, size}, nested FlatBuffer: segments [{value index, {va, size}}]} → retval = graph token |
| 1 | run | 11 / qos / 0x80\|1<<cluster | {token, 2, inputs [{va, size64}], outputs [{va, size64}], 3, 1, -1, nested empty} |

Notes on the run command:
- The command header byte 12 is 0x40.
- qos is 1 for cluster 0 and 0 for cluster 2. This is observed behaviour; the rule behind it is unknown.

**DGC0 → load arguments** (`g4_parse`)
- Strip the cache wrapper by finding "DGC0".
- The outer root field 0 gives the DWS0 executable (va = dgc_va + offset).
- The graph's tpu op (kind 2) holds the inner Executable:
  - field 3 / field 4 = input / output layers {placeholder, size, name};
  - field 24 = cluster.
- Graph values of kind 2 can have two storage types:
  - **storage 5:** a file segment, packed after the FlatBuffer in value order with 64-byte alignment;
  - **storage 3:** runtime scratch, allocated and mapped with MAP flags 8.
- I/O buffers are mapped with flags 0xc and die 0x101.

**FlatBuffers.** The builder follows `flatbuffers::FlatBufferBuilder` (back to front, PreAlign, vtable dedup) and
flatc's `Create*()` field order: grouped by size, reverse field id. The nested FlatBuffer vector is force-aligned
to 16.

## Not solved yet
- Graphs with more than one tpu op or executable (the parser rejects them with a message).
- A firmware unload command (`g4_unload` unmaps our buffers; the graph token presumably lives until the fd closes).
- The real rule for qos; the meaning of 0x08 / 0x1a / 0x1b (names inferred from upstream edgetpu naming, unverified).
- Context shift with the NPU KV mirror (K rewritten in place; llama-server has it off by default).
