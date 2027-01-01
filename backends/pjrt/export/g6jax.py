# import g6jax, before jax.jit(..., donate_argnums=...): JAX lets only platforms it knows by name give buffers away. Without it everything works too, but an attention cache is copied to the CPU and back with every call.
from jax._src.interpreters import mlir as _m
if 'g6' not in _m._platforms_with_donation: _m._platforms_with_donation.append('g6')
