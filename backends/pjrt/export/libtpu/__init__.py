# stands in for Google's libtpu package, for torch_tpu: names our plug-in. G6_PJRT_LIB = path of libtpu_g6_*.so
import os
__version__ = "0.0.55"
def get_library_path(): return os.environ["G6_PJRT_LIB"]
def configure_library_path(): os.environ["TPU_LIBRARY_PATH"] = get_library_path()
