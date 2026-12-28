# Your own NPU programs in ONNX Runtime, MNN and ExecuTorch (Tensor G3 / G4)

You have a model that Google's compiler turned into one NPU program for the Tensor G4 (or G3). These plug-ins run it inside the runtime your app
already uses. Underneath is `libnpu_g4`: no LiteRT, no root needed.

| folder | runtime | how the model file holds the program | tested with |
|---|---|---|---|
| `onnxruntime/` | ONNX Runtime | an `EPContext` node, ONNX Runtime's own kind for finished programs | 1.29.0 |
| `mnn/` | MNN | a `Plugin` step of type `TensorNpuG4` | 3.6.2, built with `-DMNN_WITH_PLUGIN=ON` |
| `executorch/` | ExecuTorch | a delegate named `TensorNpuG4` | 1.6.0 |
| `common/` | - | `g4_program.h`: the same thing as a small C library, without any runtime | |
| `ggml/` | llama.cpp | something else: it runs GGUF models piece by piece, see [`g4/README.md`](../README.md) | |

**Two ways in.** A whole model as one NPU program is the fast way, and that needs Google's compiler, see below. ONNX Runtime can also put the matrices of an
ordinary, uncompiled model on the NPU: see "Without a compiler".

**A whole model in one program:** a model that is not compiled for the NPU yet has to go through Google's compiler first
(`ai_edge_litert.aot` in the public package `ai-edge-litert`, target Tensor G4). The result has to be a `.tflite` with exactly **one** compiled
step. That step may hold several NPU programs, but then it only runs through Google's service (without root, or `G4_TRANSPORT=tachyon`) and is
slower. The usual reasons for a split are a lookup in a big table (word embeddings) and whole-number math (counting positions): do those outside
the model and pass the result in.

## Use it (Termux on a Pixel 9)
```sh
pkg install clang python flatbuffers onnxruntime && pip install flatbuffers
cd g4/backends
python3 common/wrap.py program.tflite --onnx model.onnx --mnn model.mnn --pte model.pte    # any of the three
export LD_LIBRARY_PATH=/system/lib64:/vendor/lib64; unset LD_PRELOAD                        # only without root, see below

sh onnxruntime/build.sh
onnxruntime/run_onnx onnxruntime/libort_npu_g4.so model.onnx . in0.bin in1.bin              # raw input files, writes out0.bin

sh mnn/build.sh <MNN source> <folder with libMNN.so>                                          # MNN 3.6.2 puts it into build/OFF/ if MNN_SEP_BUILD is OFF
mnn/run_mnn mnn/libmnn_npu_g4.so model.mnn . mask=in0.bin words=in1.bin                     # inputs by name

sh executorch/build.sh <ExecuTorch source>
executorch/run_pte model.pte . in0.bin in1.bin
```
`RUNS=50` in front repeats the run and prints the time. The `.onnx` and `.mnn` files are tiny and look for the program in their own folder. The `.pte` holds it.

**ONNX Runtime from Python** (`pkg install python-onnxruntime`):
```python
import onnxruntime as ort
ort.register_execution_provider_library("TensorNpuG4", "/full/path/libort_npu_g4.so")
so = ort.SessionOptions()
so.add_provider_for_devices([d for d in ort.get_ep_devices() if d.ep_name == "TensorNpuG4"], {})
session = ort.InferenceSession("model.onnx", so, enable_fallback=0)
```
`enable_fallback=0` matters: without it the Python package answers any problem with the NPU by quietly running everything on the CPU.
**In your own app:** ONNX Runtime loads the library as above. MNN: load the library before the model and call
`setExternalPath(folder, MNN::Interpreter::EXTERNAL_NPU_FILE_DIR)`. ExecuTorch: compile `et_npu_g4.cpp`, `common/g4_program.c` and
`../src/npu_g4.c` into it.

## Without a compiler (ONNX Runtime)
The plug-in can take the `MatMul` steps of any ordinary `.onnx` file whose matrix is fixed. It pours the numbers into ready programs of standard sizes, the
same way the llama.cpp backend does. Download the folder `g4npu_kernels16` from
[Tensor_G4-NPU-kernels](https://huggingface.co/xThr45hx/Tensor_G4-NPU-kernels) (49 MB) and pass it as an option:
```python
so.add_provider_for_devices(npu, {"kernels": "/path/g4npu_kernels16", "bits": "8"})   # "4": half the NPU time, less exact
```
Everything else in the model stays on ONNX Runtime's CPU provider, and the plug-in prints how many matrices went to the NPU. Matrices that read the same input
(query, key, value) go as one, and a matrix much smaller than the ready program is poured in several times, so that one call does more rows.

One matrix, Pixel 9 Pro XL with root, short tests, against ONNX Runtime's CPU provider with 4 threads:

| | CPU, f32 | NPU, 8 bit | NPU, 4 bit |
|---|---|---|---|
| 2048 x 7168, 1 row | 3.1 ms | 1.1 ms | 0.7 ms |
| 2048 x 7168, 128 rows | 49 ms | 7.6 ms | 4.8 ms |
| 2048 x 2048, 128 rows | 24 ms | 2.7 ms | 1.9 ms |

A whole small model, all-MiniLM-L6-v2 (matrices 384 wide, 36 of 36 on the NPU), CPU and NPU in turns, median of 20 runs on battery:

| | CPU | with the NPU, 8 bit |
|---|---|---|
| 20 tokens | **25 ms** | 30 ms |
| 120 tokens | 113 ms | **81 ms** |
| 320 tokens | 265 ms | **198 ms** |

Its sentence vectors are 0.9997 the same as on the CPU, 8 of 8 sentences right. With 4 bit it is faster but only 0.95 the same: 4 bit is meant for models
trained for it. Error of one random matrix against plain math: about 1 % with 8 bit, 9 to 11 % with 4 bit. One process holds about 150 programs. A matrix up
to 2048 x 7168 takes two of them with 8 bit and one with 4; what does not fit stays on the CPU. `common/test_matmul.c` checks the math on your phone.

**Without root** the programs run through Google's NPU service, whose client library only loads if `/system/lib64` comes before `/vendor/lib64` in
`LD_LIBRARY_PATH`. With root none of that is needed.

## Checked (2026-12-25, Pixel 9 Pro XL, Android 17)
`common/check.py` runs a program through `libnpu_g4` alone and through every plug-in, and compares the results byte for byte:

| | EmbeddingGemma 300M, 256 tokens (one program, 84 MB), 8 sentences | an int4 matmul from [Tensor_G4-NPU-kernels](https://huggingface.co/xThr45hx/Tensor_G4-NPU-kernels) (`i4_512x2048_m16.dgc0`), 3 inputs | one EmbeddingGemma run, no root |
|---|---|---|---|
| ONNX Runtime | 8 of 8 the same | 3 of 3 the same | 36 ms |
| MNN | 8 of 8 the same | 3 of 3 the same | 36 ms |
| ExecuTorch | 8 of 8 the same | 3 of 3 the same | 36 ms |

"No root" was tested as Android's plain adb user with SELinux enforcing and the NPU's developer switches off, on a phone that is otherwise rooted.

The EmbeddingGemma answers were also compared with Google's uncompiled model on the CPU: cosine 0.9991 to 0.9994, each of the 8 sentences closest to its
own answer. ONNX Runtime's own CPU provider was switched off for the test (`session.disable_cpu_ep_fallback`).

[EmbeddingGemma-300M-Tensor-G4-A17](https://huggingface.co/xThr45hx/EmbeddingGemma-300M-Tensor-G4-A17) is a model to try it with: two NPU programs in one
file, word IDs in, 2 of 2 sentences the same in all three (without root).

**Not tested with these plug-ins:** a Pixel 8 (Tensor G3; the library under them [runs there](../../TESTED.md)), an unrooted phone, a normal Android app, other versions of the runtimes. If you try one of
these, please tell us in an issue.
