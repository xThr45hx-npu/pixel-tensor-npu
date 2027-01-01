// wire.h: what the plug-in (any libc, arm64 or x86-64) and the worker (Android) say to each other. Fixed sizes, little endian, same machine.
#pragma once
#include <stdint.h>
#define G6_MAGIC 0x36475450u
enum { G6_COMPILE = 1, G6_RUN = 2 };
enum { G6_MAXIO = 512, G6_MAXRANK = 8 };
typedef struct { uint32_t magic; int32_t op; int64_t id; uint64_t bytes; } g6_req;          // COMPILE: followed by the StableHLO bytes. RUN: inputs are already in the shared file, bytes = 1: there are new weights among them
typedef struct { int32_t code, id; double ms; char msg[1800]; } g6_rep;                      // code 0 = fine
typedef struct { int32_t type, rank; int64_t dims[G6_MAXRANK]; uint64_t bytes, off; int32_t weight, pad; } g6_io;   // type: PJRT_Buffer_Type; off: place in the shared file; weight: 1 = packed when it arrives, sent again only when it is another buffer
typedef struct { int32_t nin, nout; uint64_t hash, prog_bytes, shm_size; char shm[256]; g6_io in[G6_MAXIO], out[G6_MAXIO]; } g6_meta;   // follows a good COMPILE answer
