#!/usr/bin/env python3
"""litert-torch export_hf, with split-cache support for Qwen3.5's linear-attention layers.

litert-torch 0.12.0 only knows attention layers in its split KV cache, so --split_cache fails on Qwen3.5's hybrid layers.
Without it the KV cache is written inside the graph (DYNAMIC_UPDATE_SLICE), which Google's Tensor compiler aborts on.
This patches the package in memory, not on disk. In the exported model:
  inputs   embeddings, mask, pos_emb cos/sin (rotary part of a head only), k_/v_ of the attention layers,
           c_/r_ (convolution and recurrent state) of the linear layers
  outputs  kv_slice_k/v: the new K/V rows, which the caller writes into its cache; state_c/r: the whole new states; logits
A prefill call must be full: there is no mask for padding tokens.
"""
import sys
import torch
from litert_torch.generative.export_hf.core import cache as cache_lib
from litert_torch.generative.export_hf.core.split_cache import cache as split
from litert_torch.generative.export_hf.core.split_cache import exportable_module as split_module
from litert_torch.generative.export_hf.model_ext.qwen3_5 import exportable_module as qwen_module

split.LAYER_TYPE_TO_CLASS["linear_attention"] = cache_lib.LiteRTLMConvCacheLayer


# The pytree registry holds the original function objects, so these two replace their code. They run in split's namespace.
def _flatten(kvc):
  att = [l for l in kvc.layers if isinstance(l, LiteRTLMSplitCacheLayer)]
  ref = att[0] if att else kvc.layers[0]
  types = [getattr(l, "layer_type", "full_attention") for l in kvc.layers]
  out, names = [], []
  for i, l in enumerate(kvc.layers):
    if isinstance(l, LiteRTLMSplitCacheLayer):
      items = [(f"k_{i}", l.keys[0]), (f"v_{i}", l.values[0]), (f"k_{i}_slice", l.keys[1]), (f"v_{i}_slice", l.values[1])]
    else:
      items = [(f"c_{i}", l.conv_states), (f"r_{i}", l.recurrent_states)]
    for n, t in items:
      if t is not None:
        names.append(n)
        out.append(t)
  return out, (names, (ref.get_batch_size(), len(kvc.layers), ref.get_k_ts_idx(), ref.get_v_ts_idx(), types))


def _unflatten(values, context):
  t = dict(zip(context[0], values))
  batch_size, num_layers, k_ts_idx, v_ts_idx, types = context[1]
  layers = []
  for i in range(num_layers):
    if f"c_{i}" in t:
      layers.append(cache_lib.LiteRTLMConvCacheLayer(conv_states=t[f"c_{i}"], recurrent_states=t.get(f"r_{i}"), batch_size=batch_size, layer_type=types[i]))
    else:
      layers.append(LiteRTLMSplitCacheLayer(key_cache=(t[f"k_{i}"], t.get(f"k_{i}_slice")), value_cache=(t[f"v_{i}"], t.get(f"v_{i}_slice")), batch_size=batch_size, k_ts_idx=k_ts_idx, v_ts_idx=v_ts_idx, layer_type=types[i]))
  return LiteRTLMSplitCache(layers)


split._flatten_kvc_t.__code__ = _flatten.__code__
split._unflatten_kvc_t.__code__ = _unflatten.__code__


def _post_process(self, output_cache):
  ret = {"kv_slice_k": {}, "kv_slice_v": {}, "state_c": {}, "state_r": {}}
  for i, l in enumerate(output_cache.layers):
    if isinstance(l, split.LiteRTLMSplitCacheLayer):
      assert l.keys[1] is not None and l.values[1] is not None
      ret["kv_slice_k"][str(i)], ret["kv_slice_v"][str(i)] = l.keys[1], l.values[1]
    else:
      ret["state_c"][str(i)], ret["state_r"][str(i)] = l.conv_states, l.recurrent_states
  return {k: v for k, v in ret.items() if v}


_get_input = split_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLM._get_input


def _get_input_partial_rope(self, *args):
  """cos/sin for the rotated part of a head only; HF pairs dimension i with i + n/2 of what it is given."""
  inputs = _get_input(self, *args)
  config = self.model.model.config
  config = getattr(config, "text_config", config)
  factor = (getattr(config, "rope_parameters", None) or {}).get("partial_rotary_factor", 1.0)
  inputs["pos_emb"] = {k: v[..., :int(v.shape[-1] * factor)] for k, v in inputs["pos_emb"].items()}
  return inputs


split_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLM.post_process_kv_cache = _post_process
split_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLM._get_input = _get_input_partial_rope


_mixin_init = qwen_module.Qwen3_5ExportableMixin.__init__


def _init_with_external_rope(self, *args, **kwargs):
  """The exporter feeds cos/sin to the original model's rotary module; have the static copy it traces use that one too.

  Otherwise the inputs are ignored and every call counts its positions from 0.
  """
  _mixin_init(self, *args, **kwargs)
  original = self.model.original_hf_model.model
  original = getattr(original, "language_model", original)
  assert hasattr(original, "original_rotary_emb"), "RoPE is not external"
  self.model.static_model.model.rotary_emb = original.rotary_emb


qwen_module.Qwen3_5ExportableMixin.__init__ = _init_with_external_rope

if __name__ == "__main__":
  from litert_torch.cli import main
  sys.exit(main())
