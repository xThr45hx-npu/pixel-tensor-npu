// wire.h: what the plug-in (any libc, arm64 or x86-64) and the worker (Android) say to each other. Fixed sizes, little endian, same machine.
#pragma once
#include <stdint.h>
#define G6_MAGIC 0x36475450u
enum { G6_COMPILE = 1, G6_RUN = 2, G6_FETCH = 3, G6_DROP = 4 };
enum { G6_MAXIO = 512, G6_MAXRANK = 8, G6_MAPPED = 65536, G6_FDS = 200 };   // MAPPED: weights of this many bytes and more are never copied: the plug-in keeps them in memory that both sides see and hands it over as a file descriptor, at most FDS per message
typedef struct { uint32_t magic; int32_t op; int64_t id; uint64_t bytes; } g6_req;          // COMPILE: followed by the StableHLO bytes. RUN: followed by one byte per input (bytes = how many): 1 = its values are new and lie in the shared file, 0 = the NPU has them, 2 = handed over: then follow the serial numbers of all those buffers (uint64_t each), then their file descriptors (SCM_RIGHTS, one byte of data per message). FETCH: state of input number `bytes` -> shared file. DROP: nobody uses program id any more; no answer
typedef struct { int32_t code, id; double ms; char msg[1800]; } g6_rep;                      // code 0 = fine
typedef struct { int32_t type, rank; int64_t dims[G6_MAXRANK]; uint64_t bytes, off; int32_t weight, state, donate; } g6_io;   // type: PJRT_Buffer_Type; off: place in the shared file; weight: 1 = packed when it arrives, sent again only when it is another buffer; 2 = the same, handed over as a file descriptor; state: number + 1 of a memory that stays on the NPU (an attention cache). A result with the same number IS that memory; donate: JAX gives the input away (donate_argnums)
typedef struct { int32_t nin, nout, group, pad; uint64_t hash, prog_bytes, shm_size; char shm[256]; g6_io in[G6_MAXIO], out[G6_MAXIO]; } g6_meta;   // follows a good COMPILE answer. group: programs with the same number here share their states; 0 = no states
