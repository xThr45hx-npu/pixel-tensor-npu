#!/usr/bin/env python3
"""compile_g4.py IN.tflite OUT_DIR: compile a .tflite for the Tensor G4 NPU with the compiler plugin of the Tensor SDK."""
import sys

from ai_edge_litert.aot import aot_compile
from ai_edge_litert.aot.vendors.google_tensor import target

res = aot_compile.aot_compile(sys.argv[1], output_dir=sys.argv[2], target=[target.Target(target.SocModel.TENSOR_G4)],
                              keep_going=True)
print(res.compilation_report())
for backend, err in res.failed_backends:
  print("FAILED", backend, err)
