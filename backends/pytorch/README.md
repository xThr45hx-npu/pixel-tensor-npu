# PyTorch on the Pixel 11's NPU

```python
from tensor_g6 import tensor_g6
fast = torch.compile(model, backend=tensor_g6, fullgraph=True)
y = fast(x)
```

PyTorch takes the model apart into its basic steps. `g6_graph.c` turns them into one list, writes the NPU's instructions for it while the model loads (`kernels/jit`, no compiler), and the NPU works through the list in one call. The CPU copies the input in and the output out.

- Steps that belong together are found and done as one: normalizing, position rotation, SiLU(g) x u, and the whole attention from the q, k, v matrices to the output matrix (for 8 key / value heads, up to 32 heads).
- Permute, view, expand, slice and unsqueeze move nothing, they only change how the same memory is read.
- Matrices, attention and the big simple steps run on the matrix part, small ones on the control core (`kernels/graph`).
- A step that is not built yet is an error with its name. Nothing falls back to the CPU.

**Built so far:** matrix with fixed weights (with and without bias), product of two computed matrices, add, subtract, multiply, divide, x^2, negate, 1/sqrt, sqrt, exp, tanh, maximum, minimum, sigmoid (and with it SiLU), softmax, mean and largest value over the last dimension, cat, clone and the views above. At most 16 outputs in C (`g6_graph_result`), one from Python; float values, fixed shapes.

**Matrices are stored in 4 bits**, one step size per row and 2,048 inputs. Weights that are not made for that get rounded, and the results change accordingly. `G6_GRAPH_BITS=8` stores such matrices as two 4-bit digits (q = 15 x high + low, 225 steps per row), added up on the matrix part: twice the reading, about a tenth of the error.

## Use
`build.sh FREETPU_DIR OUT` makes `p0.bin` (the loop on the NPU's control core) and `libg6graph.so`. FREETPU_DIR is a clone of github.com/freesilicon/freetpu (packet encoders, Apache-2.0). `kernels/exprot_m16` (three files, 0.3 MB) comes from Hugging Face, see [`backends/pjrt/README.md`](../pjrt/README.md). No Python is needed for that. Then set `G6_GRAPH_LIB`, `G6_GRAPH_P0` and `G6_GRAPH_SHELL` (`kernels/exprot_m16`).
Without root: `G6_TRANSPORT=tachyon`, and `/system/lib64:/vendor/lib64` must come first in `LD_LIBRARY_PATH`.
In Termux, `torch.compile` needs Android's address marks switched off (`mallopt(-204, 0)` in a small library loaded with `LD_PRELOAD`), otherwise PyTorch stops with "Unable to cast Python instance".
From C, without Python: `g6_graph.h`, with a folder written once by `write_model` in `export/tensor_g6.py`. The packed weights are kept there (`w.packed`), so only the first start packs them.

## Checked (2026-12-28, Pixel 11 Pro XL)
Layers like those of LFM's drafter (norm, attention with rotary positions, SwiGLU), 16 words, 4-bit weights, compared with PyTorch using the same weights (`tests/graph_test.c`). 200 runs with the same bytes, 0 crashes:

| | PyTorch steps | Difference of the output | One NPU call, root | no root |
|---|---|---|---|---|
| 1 layer, width 256 (2 key heads: attention products still on the control core) | 92 | 0.014 % | 0.60 ms | - |
| 1 layer, width 2,048, 32 / 8 heads | 92 | 0.014 % | 1.14 ms | 1.76 ms |
| 5 layers, width 2,048 | 460 | 0.032 % | 4.39 ms | 5.22 ms (SELinux enforcing) |

For comparison: the same layer at width 2,048 through the phone's own compiler (weights in 16 bit) needs 2.03 ms with root.
Ready to run: 5 layers (120 MB of packed weights) 1.1 s the first time, 40 to 46 ms after that.
`tests/test_backend.py`: `torch.compile` itself, three inputs, and an unknown step.
`tests/two_modules.py` (2026-12-31): modules of the same shape in one process each use their own weights, also after a change in place. Before that day's fix the second one was calculated with the weights of the first, without an error. Changes through `.data` are not noticed: call `torch.compiler.reset()` after them.
The table was measured with a newer state of `core/` that is not public yet. With the state in this repository, `tests/test_backend.py`, `tests/test_layer.py` (the layer of width 2,048 through `torch.compile`: off by 0.012 %), `tests/jit_test.cpp` and `tests/jit_rows_test.cpp` were run on 2026-12-29 with root, all right; the version without root was not run again.
Limits: attention on the matrix part needs 8 key / value heads and at most 64 words x heads / 32; no attention cache yet.
