# qwen35_g4 — Qwen3.5 2B chat on the Tensor G4 NPU, no vendor libraries

Runs [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) on a Pixel 9 (Tensor G4) through `libnpu_g4`. Every layer runs on the NPU.
There is no ready-made NPU build of this model, so it has to be compiled first, with the compiler of Google's Tensor SDK.

## On a PC: make the three files

Both steps were run with a limit of 48 GB of RAM. They need `litert-torch` 0.12.0, and an environment with `ai-edge-litert` and `ai-edge-litert-sdk-google-tensor` 2.5.0
whose compiler plugin is the beta one from Google.

    python3 export_qwen35.py export_hf --model=Qwen3.5-2B --output_dir=out --task=text_generation --target=npu:google_tensor \
      --use_fused_gdn=False --use_fused_gdn_block=False --prefill_lengths=8 --cache_length=2048 \
      --quantization_recipe=dynamic_wi4c_hr_afp32 --keep_temporary_files
    python3 compile_g4.py out/model_quantized.tflite g4                     # about 3 minutes
    python3 hf2emb.py Qwen3.5-2B/model.safetensors-00001-of-00001.safetensors qwen35.emb
    python3 hf2tok.py Qwen3.5-2B/tokenizer.json qwen35.tok

The export ends with an error about a helper model for the cache update. That is expected: the main model has been written before it.

`export_qwen35.py` is the exporter of `litert-torch` with what this model needs on top (the package itself is not changed):

- the linear-attention layers in the split KV cache. Without that the graph writes the cache itself, on which Google's compiler aborts;
- cos/sin for the rotary quarter of a head only;
- the position inputs reach the model. The stock exporter counts from 0 in every call for Qwen3.5.

## On the phone: build and run

    make                 # mainline Linux, or stock Android (Termux clang or the NDK; run it as root)
    ./qwen35 model.tflite qwen35.emb qwen35.tok -v -p "What is the capital of France?"
    ./qwen35 model.tflite qwen35.emb qwen35.tok          # chat: one turn per line

Options: `-T` let the model think first, `-n` max new tokens, `-t` temperature (0 = greedy, the default), `-k` top-k, `-s` seed, `-v` timings.

## How it works

The compiled file has two programs, `prefill_8` and `decode`, each with its own weights. A quarter of the 24 layers are attention with a KV
cache of 2048 positions; the new rows are written into it by the CPU. The others are gated linear attention with a state of fixed size, which
each call replaces. Such a state can't be masked or rewound, so only full blocks of 8 tokens go through prefill, and the rest of a prompt
goes through decode.

The tokenizer is `../lfm2_onecall/tok.c` with Qwen's splitting rules. It gives the ids of the `tokenizers` library on all of 2,020 texts tested
(prose, code, random Unicode), if they are in NFC, which it does not normalize to.

The exporter's int4 embedding table is not used. With it a German prompt ended in a loop, on the CPU and on the NPU alike; with the int8 table
of `hf2emb.py` it does not.

## Speed (Pixel 9 Pro XL, mainline Linux 7.4)

| | |
|---|---|
| decode | 13.9 tok/s |
| prefill (1,839-token prompt) | 102 tok/s |
| first token, 24-token prompt | 0.8 s |
| loading | 0.9 s |

The int4 weights keep 15 of 16 greedy choices of the original model on a short text (on the CPU, with the original embeddings). Not tested on
stock Android.
