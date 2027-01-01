# JAX, torch.compile and torch_xla on the Pixel 11's NPU (experiment)
JAX and PyTorch reach a TPU through one C library, `libtpu.so`, over the public [PJRT](https://github.com/openxla/xla/tree/main/xla/pjrt/c) interface. `libtpu_g6` takes that place:

```python
import jax                                    # JAX_PLATFORMS=g6
y = jax.jit(lambda x: x @ w + 1)(x)           # runs on the Tensor G6

fast = torch.compile(f, backend="tpu")        # torch_tpu, native ARM since 2026-12-30
```

`src/pjrt_g6.c` (the plug-in, glibc) passes the program and the values to `src/g6_worker.c` (Android, root). The worker turns StableHLO into steps (`shlo2g.c`), writes the NPU's instructions itself (`backends/pytorch/g6_graph.c`, `kernels/jit`) and runs everything as one NPU call. Google's `libtpu`, LiteRT converter and phone compiler are not used. A step that is not built is an error with its name. Nothing falls back to the CPU.

Whole transformer layers work in the usual way of writing them, `jax.jit(layer)(weights, x)` and `torch.compile(model, backend="tpu")`, as one NPU call. `backends/pytorch` is the way for PyTorch in Termux itself, without a glibc Python.

**A real chat model in plain JAX** (2027-01-01): [`tests/jax_chat.py`](tests/jax_chat.py) runs SmolLM2-360M-Instruct, 32 layers, from Hugging Face's own files. One NPU call per word holds everything: word lookup, all layers, the attention caches and the choice of the next word. About 27 ms per word with room for 512 words. It reads the answer that float32 gave and has to choose the same next word each time: 69 of 69.
```sh
hf download HuggingFaceTB/SmolLM2-360M-Instruct config.json tokenizer.json model.safetensors --local-dir ~/smol   # and the Python package tokenizers
JAX_PLATFORMS=g6 G6_PJRT_PLATFORM=g6 bash run.sh ~/pjrt 90 env -u LD_PRELOAD PYTHONPATH=$G6_PJRT_PYTHONPATH $G6_PJRT_PYTHON tests/jax_chat.py ~/smol "What is 12 plus 30?" "And which planet is the largest?"
```

## What works (2026-12-29, Pixel 11 Pro XL, root)
| | Result |
|---|---|
| `jax.jit` (JAX 0.11.2, native): add, subtract, multiply, divide, negate, 1/sqrt, constants, broadcast, reshape, transpose | off by 3e-4 (multiply) or less than 1e-7 (the others) |
| since 2026-12-31: sine, cosine, exp, log, tanh, exact GELU, `where` with a computed condition | see `tests/jax_jit.py` (limit 1e-3) |
| `jax.jit`: 16 x 256 times a fixed 256 x 512 matrix in 4 bits, alone and with steps around it | off by 3.5e-4 |
| `torch.compile(backend="tpu")` (PyTorch 2.14.1, torch_tpu 0.3.0, under FEX): add | exact |
| torch_xla 2.9.0 (under FEX): add | exact |
| **torch_tpu without FEX** (2026-12-30: PyTorch 2.15.0 for ARM, torch_tpu 0.3.0 built from source): add | exact |

Since 2026-12-31 (same phone, root; ordinary random weights, not made for the NPU; the key is float64):
| | Difference | One call |
|---|---|---|
| `jax.jit`, Llama-style layer: RMS norm, rotary positions, 32 / 8 heads, SwiGLU, width 2,048, 16 words (`tests/jax_layer.py`) | 1.2 % | 2.0 to 2.4 ms |
| `jax.jit`, GPT-style layer: LayerNorm, einsum, mask with `where`, GELU, same size | 1.0 % | 6.2 to 6.6 ms |
| `torch.compile(backend="tpu")`, ARM: two linear layers with norm and SiLU; a whole Llama-style layer (`tests/torch_tpu_layer.py`) | 0.6 %; 0.1 % | not measured |
| torch_xla 2.9.0, ARM, without `torch.compile`: the same two models (`tests/torch_xla_layer.py`) | 0.7 %; 0.1 % | 0.6 to 1.0 ms; about 4 ms |

Nearly all of this is the storage of the weights in 8 bits. The Llama-style layer with two kinds of random weights, the same ones through both doors, against float64 with the weights as given and with the weights as they are stored:
| Weights | Door | Against the given weights | Against the stored weights (the engine alone) |
|---|---|---|---|
| normal distribution (few large values, so coarse steps) | JAX / torch_tpu | 1.16 % / 1.16 % | 0.070 % / 0.065 % |
| even distribution (`nn.Linear`'s start values) | JAX / torch_tpu | 0.13 % / 0.13 % | 0.016 % / 0.015 % |

With `G6_GRAPH_BITS=4` the two JAX layers of the table above are 12 to 13 % off and a little faster.

**Attention caches stay on the NPU** (2026-12-31). An input that is only read until a piece of it is replaced (`lax.dynamic_update_slice(cache, new, (0, 0, pos, 0))` or `cache.at[:, :, pos].set(new)`) is written in place, in memory that keeps its values between calls. Nothing of it is copied as long as the same cache comes back. Programs whose caches have the same number, order and sizes share that memory, so one can read the prompt and another one can write. The CPU gets the values when somebody looks at them.
- Use `donate_argnums` for the caches, and `import g6jax` (`export/g6jax.py`) first: JAX lets only platforms it knows by name give buffers away. Without it the answers are the same, but the cache is copied out before every call.
- `tests/jax_cache.py`: a small decoder, 16 words at once and then 24 one by one, against the same calculation over the whole text in float64: 0.9 % off (the weights in 8 bits), the next word picked on the NPU, two texts taking turns. `tests/jax_stress.py`: about 7,900 calls of programs that are made and thrown away, every answer checked.
- Attention over a cache, written as `softmax(where(seen, q @ k.T * scale, -1e9)) @ v`, becomes one step on the control core (since 2027-01-01, `G_ATTENTION`). Rows that nobody may see are not touched, so its time follows the words that are there, not the size of the cache. It made the chat model go from 50 to 27 ms per word, and reading 64 words about ten times faster.
- Norms and small sums run on the control core in f32, and the matrix block keeps its raw sums 64 times smaller than before: values beyond fp16's 65,504 no longer turn into infinity. Real models have them (Qwen3, Gemma 3).

**JIT, and what stays on disk.** Everything is compiled on the phone at the first call. Most of that time is packing the weights, so the packed weights are kept in `OUT_DIR/cache` (`G6_PJRT_CACHE=` another folder, empty = off; at most `G6_PJRT_CACHE_MB`, 4096, the longest unused go first). The file name is a hash of the weights and their order. First call of the Llama-style layer: 1.2 s, in a later process 0.3 s, same bytes. A damaged file is noticed by its length and packed again. Weights that change with every call (training) are not written.

**Weights exist once.** Programs that use the same weights in the same order, such as one for the prompt and one for single words, share one packed copy on the NPU and one file. Arrays of 64 KB and more lie in memory that the plug-in and the worker both see, so they are not copied on the way either. The chat model (1.4 GB in float32, 483 MB packed): 1.5 s for the first packing on a few CPU threads.

`tests/jax_jit.py` checks all of the first two lines of the first table, that the same input gives the same bytes, that another input gives another answer, and that an unknown step stops. The driver's own run counter went up by exactly the number of calls.

`tests/torch_tpu_arm.py` checks the last line: the sum, the run counter (+1), and that a step that is not built (arc tangent) stops with its name. Whole layers with the ARM package: `tests/torch_tpu_layer.py`.

## Limits
- float32, fixed shapes, at most 512 inputs and 512 results. Whole numbers and true / false work too; on the NPU they are floats, so whole numbers are exact up to 16 million.
- Not built yet, each one an error with its name: loops (`while`, `scan`), division of whole numbers, bf16, convolutions, sorting, `gather` and `scatter` beyond looking up rows and writing one piece. Of constants all simple steps are worked out while compiling.
- Weights may be constants or inputs. Inputs that are used as a matrix are packed when they arrive (1 to 2 s for a layer of width 2,048) and again only when another buffer is passed. A training loop would pack with every step.
- Matrices that lie on the NPU's 4-bit grid are stored in 4 bits. All others are stored as two 4-bit digits, together 8 bits with one step size per row (`G6_GRAPH_BITS=4`: rounded to 4 bits instead).
- Attention without rotary positions still has its products on the control core: right, but slower.
- The CPU copies inputs and outputs twice per call.
- The start-up code and the description file of the NPU program still come from a compiled program (`exprot_m16`, below).
- `export/read.py` reads JAX's bytecode with JAX's own reader, so the worker needs a Python with JAX, also for PyTorch. A reader in C is not written yet.
- 88 of the 138 PJRT functions (version 0.123) are built, among them every one that OpenXLA's own test of the interface (`xla/pjrt/c/pjrt_c_api_test.cc`) calls. The others answer with an error that names them. That test itself has not been run; its program is written in the older MHLO, which the reader does not take yet.

## Use
Needs root, Termux with `clang`, `lld` and `glibc`, a glibc Python with `jax` and `jaxlib`, and a clone of [FreeTPU](https://github.com/freesilicon/freetpu) (packet encoders).
```sh
for f in desc.bin p0.bin p2.bin; do curl -L --create-dirs -o kernels/exprot_m16/$f https://huggingface.co/xThr45hx/LFM2.5-8B-A1B-Tensor_G6/resolve/main/Tensor_G6_kernels/exprot_m16/$f; done
cd backends/pjrt && bash build.sh ~/freetpu ~/pjrt                         # the path of ~/pjrt must be shorter than about 90 characters
export G6_PJRT_PYTHON=$PREFIX/glibc/bin/python3.12 G6_PJRT_PYTHONPATH=...  # the Python with JAX, and where its packages are
JAX_PLATFORMS=g6 G6_PJRT_PLATFORM=g6 bash run.sh ~/pjrt 60 env -u LD_PRELOAD OPENBLAS_CORETYPE=ARMV8 PYTHONPATH=$G6_PJRT_PYTHONPATH $G6_PJRT_PYTHON tests/jax_jit.py
```
`run.sh` starts the worker as root for at most the given number of seconds, runs your command and stops it. The worker's messages are in `~/pjrt/run/worker.log`. Without `OPENBLAS_CORETYPE=ARMV8` numpy's float64 matrix product stops with "Illegal instruction" on this chip.

**torch_tpu without FEX:** Google publishes torch_tpu for x86 only, but its source supports ARM. [torch_tpu-aarch64](https://github.com/Thr45hx/torch_tpu-aarch64) builds it on GitHub's ARM machine and has the package as a [release](https://github.com/Thr45hx/torch_tpu-aarch64/releases) (unofficial). The package leaves the place of `libtpu` empty, and our library goes there. `PK` is a new, empty folder:
```sh
PK=~/torch_arm; PY=$PREFIX/glibc/bin/python3.12; ON="--target $PK --python $PY --python-platform aarch64-manylinux_2_31"
curl -LO https://github.com/Thr45hx/torch_tpu-aarch64/releases/download/v0.3.0.dev20261230051616-aarch64/torch_tpu-0.3.0.dev20261230051616-cp312-cp312-manylinux_2_31_aarch64.whl   # sha256 ac97c2bf1179378d21e014635bcf1cbbaab5161226b341b6ed4241c318a776dd
uv pip install $ON --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
uv pip install $ON --no-deps torch_tpu-*.whl
uv pip install $ON --only-binary :all: numpy absl-py frozendict immutabledict typing_extensions sympy networkx jinja2 fsspec filelock setuptools portpicker pyzmq
bash torch_tpu.sh ~/pjrt $PK 60 tests/torch_tpu_arm.py                     # with G6_PJRT_PYTHONPATH set as above
```
Start your own scripts with `import g6tpu` (`export/g6tpu.py`): torch_tpu looks for a TPU on the PCI bus, a phone has none there, and this registers it.

**torch_xla without FEX** (2026-12-31): an unofficial ARM build of 2.9.0 is in [torch_xla-aarch64](https://github.com/Thr45hx/torch_xla-aarch64/releases). Its makers have given it up in favour of torch_tpu, but it works. It needs PyTorch 2.9, so give it a folder of its own:
```sh
PK=~/torch_xla_arm; PY=$PREFIX/glibc/bin/python3.12; ON="--target $PK --python $PY --python-platform aarch64-manylinux_2_28"
curl -LO https://github.com/Thr45hx/torch_xla-aarch64/releases/download/v2.9.0-aarch64/torch_xla-2.9.0-cp312-cp312-linux_aarch64.whl   # SHA256SUMS lies beside it
uv pip install $ON --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==2.9.0+cpu"
uv pip install $ON --no-deps ./torch_xla-2.9.0-cp312-cp312-linux_aarch64.whl
uv pip install $ON --only-binary :all: numpy absl-py typing_extensions sympy networkx jinja2 fsspec filelock setuptools pyyaml requests urllib3 idna certifi charset_normalizer
bash torch_xla.sh ~/pjrt $PK 80 tests/torch_xla_layer.py
```

**PyTorch (x86 packages under FEX):** build with `X86_LIBC=<x86 rootfs>/lib/x86_64-linux-gnu/libc.so.6`, then
- torch_tpu: put `export/` first in `PYTHONPATH` (its `libtpu` folder stands in for Google's package) and set `G6_PJRT_LIB=~/pjrt/libtpu_g6_x86.so PJRT_DEVICE=TPU TPU_SKIP_MDS_QUERY=1 TPU_WORKER_HOSTNAMES=localhost TPU_WORKER_ID=0 TPU_CHIPS_PER_HOST_BOUNDS=1,1,1 TPU_HOST_BOUNDS=1,1,1`.
- torch_xla (under FEX only an addition was tried): `PJRT_DEVICE=LIBRARY PJRT_LIBRARY_PATH=~/pjrt/libtpu_g6_x86.so XLA_STABLEHLO_COMPILE=1 TPU_SKIP_MDS_QUERY=1 TPU_ACCELERATOR_TYPE=v6e-1 ACCELERATOR_TYPE=v6e-1`.

`G6_PJRT_LOG=1` prints every call, `G6_PJRT_TIMES=10` the control core's cycles per kind of step for the first 10 runs (in `worker.log`). After a change of the PJRT header or a new function, `export/gen_table.py` writes `src/table.inc` again (developers only).
