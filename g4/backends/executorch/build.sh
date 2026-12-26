#!/bin/sh
# build.sh EXECUTORCH_SOURCE : run_pte with the parts of ExecuTorch's runtime it needs, the backend and libnpu_g4. No CMake, no Python packages.
# Needs flatc and the FlatBuffers headers of the same version (Termux: pkg install flatbuffers). Tested with ExecuTorch 1.6.0.
# In your own app build ExecuTorch as usual and add et_npu_g4.cpp, ../common/g4_program.c and ../../src/npu_g4.c.
set -e; E=$(cd "${1:?folder of the ExecuTorch source}" && pwd); cd "$(dirname "$0")"; mkdir -p build/inc build/gen/executorch/schema; ln -sfn "$E" build/inc/executorch
FC="flatc --cpp --cpp-std c++11 --gen-mutable --scoped-enums"; T=build/gen/executorch/extension/flat_tensor/serialize; mkdir -p $T
$FC -o build/gen/executorch/schema $E/schema/program.fbs $E/schema/scalar_type.fbs; $FC -o $T $E/extension/flat_tensor/serialize/flat_tensor.fbs $E/extension/flat_tensor/serialize/scalar_type.fbs
S=$(cd $E && ls runtime/backend/*.cpp runtime/core/*.cpp runtime/core/portable_type/*.cpp runtime/core/exec_aten/util/*.cpp runtime/executor/*.cpp runtime/kernel/operator_registry.cpp runtime/platform/*.cpp runtime/platform/default/posix.cpp \
  schema/extended_header.cpp extension/module/module.cpp extension/module/ptn_module.cpp extension/data_loader/file_data_loader.cpp extension/data_loader/mmap_data_loader.cpp extension/flat_tensor/flat_tensor_data_map.cpp extension/flat_tensor/serialize/flat_tensor_header.cpp \
  extension/named_data_map/merged_data_map.cpp extension/tensor/*.cpp 2>/dev/null | grep -vE "/(tensor_parser|tensor_util)_aten\.cpp$")
cd build
F="-std=c++17 -O2 -w -DC10_USING_CUSTOM_GENERATED_MACROS -Igen -Iinc -I$E/runtime/core/portable_type/c10 -I../../common"
for f in $S; do echo "$E/$f"; done > list; echo "$(cd .. && pwd)/et_npu_g4.cpp" >> list; echo "$(cd .. && pwd)/run_pte.cpp" >> list
xargs -P ${JOBS:-4} -I{} sh -c 'o=$(echo "{}" | tr / _).o; [ "$o" -nt "{}" ] || '"${CXX:-clang++} $F"' -c -o "$o" "{}"' < list
${CC:-clang} -O2 -c -I../../common -I../../../include ../../common/g4_program.c ../../../src/npu_g4.c; ${CXX:-clang++} -o ../run_pte *.o -ldl -lm $([ -d /system/lib64 ] && echo -llog)
