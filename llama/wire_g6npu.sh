#!/bin/sh
# Wire the ggml-g6npu backend into a llama.cpp tree (idempotent): wire_g6npu.sh <llama.cpp dir>
set -e; L=${1:?llama.cpp dir}; B=$(cd "$(dirname "$0")/../backends/ggml" && pwd)
ln -sfn "$B" "$L/ggml/src/ggml-g6npu"; ln -sf "$B/ggml-g6npu.h" "$L/ggml/include/ggml-g6npu.h"
grep -q 'GGML_G6NPU' "$L/ggml/CMakeLists.txt" || sed -i 's|^option(GGML_WEBGPU  |option(GGML_G6NPU                           "ggml: use the Tensor G6 NPU (libnpu_g6)"         OFF)\noption(GGML_WEBGPU  |' "$L/ggml/CMakeLists.txt"
grep -q 'ggml_add_backend(G6NPU)' "$L/ggml/src/CMakeLists.txt" || sed -i 's|^ggml_add_backend(WebGPU)|ggml_add_backend(G6NPU)\nggml_add_backend(WebGPU)|' "$L/ggml/src/CMakeLists.txt"
if ! grep -q 'GGML_USE_G6NPU' "$L/ggml/src/ggml-backend-reg.cpp"; then
  awk '/^#ifdef GGML_USE_WEBGPU$/ { n++; if (n == 1) print "#ifdef GGML_USE_G6NPU\n#include \"ggml-g6npu.h\"\n#endif\n";
        if (n == 2) print "#ifdef GGML_USE_G6NPU\n        if (getenv(\"GGML_DISABLE_G6NPU\") == nullptr) register_backend(ggml_backend_g6npu_reg());\n#endif" } { print }' \
      "$L/ggml/src/ggml-backend-reg.cpp" > "$L/ggml/src/ggml-backend-reg.cpp.g6" && mv "$L/ggml/src/ggml-backend-reg.cpp.g6" "$L/ggml/src/ggml-backend-reg.cpp"
fi
grep -n "G6NPU" "$L/ggml/CMakeLists.txt" "$L/ggml/src/CMakeLists.txt" "$L/ggml/src/ggml-backend-reg.cpp"
# llama-cli: /think [on|off] command (sends chat_template_kwargs.enable_thinking; -rea on|off sets the start state)
grep -q '"/think"' "$L/tools/cli/cli-ui.h" || patch -d "$L" -p1 < "$(dirname "$0")/patches/cli-think-toggle.patch"
# ggml-cpu: fast turbo3 KV attention (NEON decode/dot, tiled + GQA small-batch FA paths, NEON simd_gemm on SVE builds)
grep -q 'turbo3_0_dot_f32_rows' "$L/ggml/src/ggml-turbo-quant.c" || patch -d "$L" -p1 < "$(dirname "$0")/patches/turbo3-cpu-fast.patch"
# llama mmap: LLAMA_MMAP_NO_PREFETCH=1 skips MAP_POPULATE (load-time peak: 5.8 GB file cache + 4.9 GB NPU buffers)
grep -q 'LLAMA_MMAP_NO_PREFETCH' "$L/src/llama-mmap.cpp" || patch -d "$L" -p1 < "$(dirname "$0")/patches/mmap-no-prefetch.patch"
# server: reasoning_effort levels -> thinking on + reasoning budget (minimal 64/low 256/medium 1024/high unlimited);
# thinking off bans the <think> token. common/chat: LFM2 parser treats a prefilled closed think block as fixed prefix.
grep -q 'ban_reasoning_start_tag' "$L/tools/server/server-schema.cpp" || patch -d "$L" -p1 < "$(dirname "$0")/patches/server-reasoning-levels.patch"
grep -q 'no_think_prefill' "$L/common/chat.cpp" || patch -d "$L" -p1 < "$(dirname "$0")/patches/chat-lfm2-nothink-parser.patch"
# ggml-cpu: per-split thread cap (GGML_CPU_TASKS_SMALL / GGML_CPU_FA_STEPS): CPU pieces between NPU calls of only small
# one-token ops run on fewer threads than the pool (decode with -t 4 back at the -t 2 speed); off when the env is unset
grep -q 'ggml_g6_cap_tasks' "$L/ggml/src/ggml-cpu/ggml-cpu.c" || patch -d "$L" -p1 < "$(dirname "$0")/patches/cpu-split-thread-cap.patch"
# scheduler: FLASH_ATTN_EXT has no weights, so nothing placed it on an accelerator; a backend can claim it via offload_op
# (ggml-g6npu: attention on the NPU, G6NPU_ATTN=1)
grep -q 'FLASH_ATTN_EXT has no weights' "$L/ggml/src/ggml-backend.cpp" || patch -d "$L" -p1 < "$(dirname "$0")/patches/sched-fa-offload.patch"
