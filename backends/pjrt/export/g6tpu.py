"""import g6tpu: makes the phone's TPU PyTorch's device "tpu". torch_tpu registers it only when it finds a TPU on the PCI bus, and a phone has none there. The rest of torch_tpu is used unchanged."""
import torch, torch_tpu  # noqa: F401
from torch_tpu import _loader
if not _loader._LOADED: _loader._init_device("tpu"); _loader._LOADED = True
