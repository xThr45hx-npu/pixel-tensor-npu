# GGUF models through llama.cpp, whole graphs on the Tensor G6 (experiment)
An **unmodified** llama.cpp loads this backend from outside and gives it the whole graph: word lookup, every layer, attention over llama.cpp's own cache, and the scores. All of it is one NPU call per word. The NPU's instructions are written while the model runs for the first time, by the same engine as for JAX and PyTorch (`backends/pytorch/g6_graph.h`, `kernels/jit`). No compiler, no converted model files, no Python.

**Nothing is calculated on the CPU.** An operation that is not built stops llama.cpp with its name. (`G6NPU_ALLOW_CPU=1` lets llama.cpp's CPU code do it, with a message.) What the CPU still does: tokens, picking the next word from the scores, and handing over.

## What works (2027-01-01, Pixel 11 Pro XL, root, llama.cpp b12608)
The NPU reads an answer that llama.cpp's own CPU code gave (SmolLM2: that float32 gave) and has to choose the same next word each time. "Clear" means that the best word was at least 0.5 ahead.

| Model, as it comes from Hugging Face | Clear words | All words | Per word |
|---|---|---|---|
| SmolLM2 360M Instruct, Q8_0 | 59 of 59 | 69 of 69 | 20 ms |
| Gemma 3 270M, Q8_0 | 45 of 45 | 46 of 48 | 17 ms |
| Qwen3 0.6B, Q8_0 | 40 of 40 | 45 of 48 | 29 ms |
| Llama 3.2 1B Instruct, Q4_K_M | 47 of 47 | 48 of 48 | 35 ms |
| Bonsai 1.7B, 1 bit (Q1_0) | 45 of 45 | 47 of 48 | 21 ms |
| Ternary Bonsai 1.7B (Q2_0, blocks of 64) | 44 of 44 | 48 of 48 | 22 ms |
| SmolLM2 360M Instruct, Q4_0 | 42 of 42 | 46 of 48 | 14 ms |
| **Bonsai 8B, 1 bit (Q1_0)** | 38 of 38 | 40 of 40 | 60 ms |
| **Ternary Bonsai 2 9B (Q2_0)**, 24 linear attention layers and 8 full ones | 36 of 36 | 40 of 40 | 111 ms |
| Llama 3.2 3B Instruct, Q4_K_M | 48 of 48 | 48 of 48 | 81 ms |
| SmolLM2 360M again, 680 words to read and 420 to write | 415 of 415 | 420 of 420 | 53 ms, the 680 words read in 3.5 s |

- **Pictures** (`--mmproj`, tried with Ternary Bonsai 2 9B): a picture of 512 x 512 is described rightly. Slow so far: about 10 s for looking at it and 15 s for reading the result into the model.
- **Drafter (MTP)**: `--spec-type draft-mtp --spec-draft-n-max 2`, 58 to 80 % of the guesses kept. Not faster yet with this model, because its linear attention is calculated word by word on the control core. Its file comes in a packing that this llama.cpp does not know: `gguf_add` puts the MTP layer into the Q2_0 file (first lines of `gguf_add.c`).
- **Long work is done in several NPU calls** of about 2.5 s: the NPU's watchdog ends a call that takes about 20 s (a chat of 400 words with the 9B did).
- **All graphs of a model share one copy of its weights**, for reading, writing, the drafter and pictures.
- `llama-completion` and `llama-server` with their default settings: several chats at once, chats with several turns.
- **The first start packs the weights** (1 to 8 s for these models, 17 s for the 3B one) and keeps them in `OUT_DIR/cache` (`G6_GRAPH_CACHE=` another folder; at most `G6_GRAPH_CACHE_MB`, 4096, the longest unused files go first). Each new graph size takes 50 to 90 ms, once per start.
- **A model that does not fit in memory is refused** before anything is reserved, with the numbers in the terminal (the server then answers "Compute error"). 1,500 MB have to stay free for Android; `G6_GRAPH_SPARE_MB=` another number.
- **A large context costs nothing until it is used.** Only the part of the cache that a chat has reached is NPU memory. It grows with the chat: 512 words, 1,024, 2,048 and so on.
- **Q1_0, Q2_0 and Q4_0 go to the NPU as they are**, whole numbers in 2 or 4 bits and the file's own scale for every block of 128, 64 or 32 weights. Nothing is rounded again. The matrix unit writes a partial sum per block, and each one is multiplied by its scale (`kernels/jit/g6_gemm_gen.hpp`). Bonsai 1.7B: 0.8 GB instead of 2.0 GB, 24 instead of 51 ms per word, first start 5 times faster. `G6_GRAPH_BLOCKS=0` turns it off.
- All other types (Q8_0, Q4_K, ..) are stored in 8 bits with one step per row (two 4-bit digits). For Q4_K that is larger and slower than it has to be. Word tables in Q1_0 and Q2_0 stay as they are too (2 bits and the scales), others are stored in 8 or 16 bits.

## Use
Needs root, Termux with `clang`, `lld`, `cmake`, `ninja`, and a clone of [FreeTPU](https://github.com/freesilicon/freetpu) (packet encoders).
```sh
git clone --depth 1 --branch b12608 https://github.com/ggml-org/llama.cpp ~/llama.cpp && cd ~/llama.cpp
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF && ninja -C build llama-completion llama-server
# the start-up code of the NPU program, once: see "Use" in backends/pjrt/README.md (kernels/exprot_m16)
cd backends/ggml_graph && bash build.sh ~/llama.cpp ~/freetpu ~/g6gg
bash run.sh ~/g6gg ~/llama.cpp/build/bin llama-server -m ~/Llama-3.2-1B-Instruct-Q4_K_M.gguf --port 8080
```
`chat.c` is a small chat for the terminal that talks to `llama-server` (`clang -O2 -o chat chat.c && ./chat 8080`): several questions in a row, `/pic FILE` for pictures, arrow keys and earlier questions. Models that think (Qwen3, Qwen3.5) drop the empty thinking part of earlier answers from the chat, so a model with linear attention reads the whole chat again for every question; with thinking off, a chat template that leaves it in (`--chat-template-file`) avoids that. `llama-completion -cnv` of this llama.cpp version stops at the second question with models that drop their thinking from earlier turns.

The backend has to be built against the same llama.cpp version that runs it. `-dev G6GRAPH` (`run.sh` adds it) makes llama.cpp look for it. Without that option llama.cpp quietly uses the CPU.

`G6NPU_TIMES=5` prints for the first five calls how long each part took, and the control core's cycles per kind of step (`kernels/graph/graph.h`). `G6NPU_CHECK=1` keeps every value of a graph and names the first one that is not a number. With `G6NPU_VALUES=FILE` it writes them down with llama.cpp's names, and `tests/values.py` compares them with a run without the NPU (`VALUES=FILE gguf_test ..`): it names the first step that differs.

## Limits
- Operations: word lookup, RMS and layer norm, rotary positions (normal and NeoX, YaRN), attention with a mask, SwiGLU / GEGLU / ReGLU, SiLU, GELU, ReLU, tanh, sigmoid, exp, log, sin, cos, sqrt, add, subtract, multiply, divide, scale, clamp, softmax, views, copies, writing rows, gated delta net (linear attention, in place in llama.cpp's own state), its short convolution, the Hadamard transform of Bonsai 2 (fast, without the matrix), positions with several numbers per word (MRoPE), softplus, fill. cutting a picture into patches, resizing, top k. Not yet: mixture of experts, state space models, ALiBi.
- Caches in fp16 (llama.cpp's default), bf16 and f32. One unified cache.
- Attention over the cache runs on the matrix part for 12 and more words at once (`kernels/jit/attention.hpp`), for single words on the control core: there its time grows with the length of the chat.
- Two models at once were not tried. Without root it was not tried.

`tests/gguf_test.cpp` is the test of the table. `tests/cache_steps_test.c` and `tests/delta_steps_test.c` (main folder) check the single steps against plain C.
