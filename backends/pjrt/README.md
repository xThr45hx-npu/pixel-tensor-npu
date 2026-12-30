# JAX, torch.compile and torch_xla on the Pixel 11's NPU (experiment)
JAX and PyTorch reach a TPU through one C library, `libtpu.so`, over the public [PJRT](https://github.com/openxla/xla/tree/main/xla/pjrt/c) interface. `libtpu_g6` takes that place:

```python
import jax                                    # JAX_PLATFORMS=g6
y = jax.jit(lambda x: x @ w + 1)(x)           # runs on the Tensor G6

fast = torch.compile(f, backend="tpu")        # torch_tpu, native ARM since 2026-12-30
```

`src/pjrt_g6.c` (the plug-in, glibc) passes the program and the values to `src/g6_worker.c` (Android, root). The worker turns StableHLO into steps (`shlo2g.c`), writes the NPU's instructions itself (`backends/pytorch/g6_graph.c`, `kernels/jit`) and runs everything as one NPU call. Google's `libtpu`, LiteRT converter and phone compiler are not used. A step that is not built is an error with its name. Nothing falls back to the CPU.

**For PyTorch models the native way is better today:** `backends/pytorch` does whole transformer layers, in Termux itself, without FEX. This plug-in knows far fewer steps.

## What works (2026-12-29, Pixel 11 Pro XL, root)
| | Result |
|---|---|
| `jax.jit` (JAX 0.11.2, native): add, subtract, multiply, divide, negate, 1/sqrt, constants, broadcast, reshape, transpose | off by 3e-4 (multiply) or less than 1e-7 (the others) |
| `jax.jit`: 16 x 256 times a fixed 256 x 512 matrix in 4 bits, alone and with steps around it | off by 3.5e-4 |
| `torch.compile(backend="tpu")` (PyTorch 2.14.1, torch_tpu 0.3.0, under FEX): add | exact |
| torch_xla 2.9.0 (under FEX): add | exact |
| **torch_tpu without FEX** (2026-12-30: PyTorch 2.15.0 for ARM, torch_tpu 0.3.0 built from source): add | exact |

`tests/jax_jit.py` checks all of the first two lines, that the same input gives the same bytes, that another input gives another answer, and that an unknown step stops. The driver's own run counter went up by exactly the number of calls.

`tests/torch_tpu_arm.py` checks the last line: the sum, the run counter (+1), and that a step that is not built (sine) stops with its name. More than this one addition has not been tried with the ARM package yet.

## Limits
- float32, fixed shapes, one result. Matrices only as [rows, in] x [in, out] with the matrix as a constant in the program. They are stored in 4 bits: weights that are not made for that get rounded.
- torch_tpu hands weights over as inputs, so matrices do not work there yet.
- The CPU copies inputs and outputs twice per call.
- The start-up code and the description file of the NPU program still come from a compiled program (`exprot_m16`, below).
- `export/read.py` reads JAX's bytecode with JAX's own reader, so the worker needs a Python with JAX, also for PyTorch. A reader in C is not written yet.
- 87 of the 138 PJRT functions are built. The others answer with an error that names them.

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

**PyTorch (x86 packages under FEX; torch_xla still needs this):** build with `X86_LIBC=<x86 rootfs>/lib/x86_64-linux-gnu/libc.so.6`, then
- torch_tpu: put `export/` first in `PYTHONPATH` (its `libtpu` folder stands in for Google's package) and set `G6_PJRT_LIB=~/pjrt/libtpu_g6_x86.so PJRT_DEVICE=TPU TPU_SKIP_MDS_QUERY=1 TPU_WORKER_HOSTNAMES=localhost TPU_WORKER_ID=0 TPU_CHIPS_PER_HOST_BOUNDS=1,1,1 TPU_HOST_BOUNDS=1,1,1`.
- torch_xla: `PJRT_DEVICE=LIBRARY PJRT_LIBRARY_PATH=~/pjrt/libtpu_g6_x86.so XLA_STABLEHLO_COMPILE=1 TPU_SKIP_MDS_QUERY=1 TPU_ACCELERATOR_TYPE=v6e-1 ACCELERATOR_TYPE=v6e-1`.

`G6_PJRT_LOG=1` prints every call. After a change of the PJRT header or a new function, `export/gen_table.py` writes `src/table.inc` again (developers only).
