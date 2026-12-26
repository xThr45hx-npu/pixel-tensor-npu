// g4_program — load a finished Tensor G3/G4 NPU program and run it, with names, shapes and types. The ONNX Runtime, MNN and
// ExecuTorch plug-ins next to this folder are thin layers on top of it.
// "Finished" is a .tflite that Google's compiler turned into one NPU step (one DISPATCH_OP), or a bare .dgc0. Nothing is compiled here.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { G4P_F32, G4P_F16, G4P_I8, G4P_U8, G4P_I32, G4P_I16 } g4p_type;
typedef struct { char name[96]; int64_t shape[8]; int rank; g4p_type type; size_t size; } g4p_io;   // size in bytes
typedef struct g4p g4p;

// All programs of a process share one NPU connection, opened with the first and closed with the last. NULL: see g4p_error().
g4p *g4p_load(const void *data, size_t n);      // data is copied to NPU memory, it can go afterwards
g4p *g4p_load_file(const char *path);
void g4p_free(g4p *p);
int g4p_nin(const g4p *p);
int g4p_nout(const g4p *p);
const g4p_io *g4p_in(const g4p *p, int i);      // in the .tflite's order; a bare .dgc0 knows sizes only (one row of f32)
const g4p_io *g4p_out(const g4p *p, int i);
int g4p_run(g4p *p, const void *const *in, void *const *out);   // plain memory of the sizes above. 0 ok. Calls from several threads wait for each other
const char *g4p_error(void);                    // of this thread
#ifdef __cplusplus
}
#endif
