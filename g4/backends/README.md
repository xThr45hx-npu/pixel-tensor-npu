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

**They do not compile models.** A model that is not compiled for the NPU yet has to go through Google's compiler first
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
session = ort.InferenceSession("model.onnx", so)
```
**In your own app:** ONNX Runtime loads the library as above. MNN: load the library before the model and call
`setExternalPath(folder, MNN::Interpreter::EXTERNAL_NPU_FILE_DIR)`. ExecuTorch: compile `et_npu_g4.cpp`, `common/g4_program.c` and
`../src/npu_g4.c` into it.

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

**Not tested:** a Pixel 8 (Tensor G3), an unrooted phone, a normal Android app, other versions of the runtimes. If you try one of
these, please tell us in an issue.
