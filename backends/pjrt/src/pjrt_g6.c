// pjrt_g6.c: a PJRT plug-in ("libtpu" for the Pixel's NPU). JAX and torch_tpu load it like Google's libtpu.so.
// It keeps the buffers and passes programs on to a worker process (g6_worker, Android's libc), which compiles them for the G6 and runs them there.
// Nothing is computed here. A function that is not built yet returns UNIMPLEMENTED with its name; G6_PJRT_LOG=1 prints every call.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include "pjrt_c_api.h"
#include "wire.h"

typedef struct { struct PJRT_Error base; PJRT_Error_Code code; char msg[2048]; } g6_error;       // starts with the table callers read directly
struct PJRT_Event { int unused; };
struct PJRT_DeviceDescription { int id; };
struct PJRT_Device { struct PJRT_DeviceDescription d; };
struct PJRT_TopologyDescription { int unused; };
struct PJRT_Client { int fd[1]; pthread_mutex_t mu; };                                            // connection to the worker
struct PJRT_Buffer { PJRT_Buffer_Type type; int64_t dims[G6_MAXRANK]; int64_t m2m[G6_MAXRANK]; size_t rank, bytes; void *data; int fd, deleted, dev; uint64_t serial; void *home; int home_in; };   // serial: no two buffers have the same, and a buffer never changes. home: the program (g6_exe) on whose NPU memory the values lie (an attention cache), home_in: its input; data is NULL then until somebody looks. fd: large values lie in memory that can be handed to the worker, else -1
typedef struct { const void *key; void *val; void (*dtor)(void *); } g6_note;                     // things the caller attaches to an object
typedef struct { struct PJRT_Executable base; g6_note note[16]; int notes; int refs, id, dev; g6_meta m; char name[64], print[40]; PJRT_Buffer_Type otype[G6_MAXIO]; int64_t odims[G6_MAXIO * G6_MAXRANK]; size_t orank[G6_MAXIO]; const char *kinds[G6_MAXIO]; size_t kindn[G6_MAXIO]; const char *pkinds[G6_MAXIO]; size_t pkindn[G6_MAXIO]; char *map; size_t mapn; char *code, *opts; size_t coden, optn; uint64_t last[G6_MAXIO]; } g6_exe;   // last: the weights the worker has
struct PJRT_LoadedExecutable { g6_exe *x; int deleted; };
static PJRT_Buffer *holder[65][G6_MAXIO];                                                         // whose values lie in state s of group g right now. Under client0.mu
static void exe_drop(g6_exe *x);

static struct PJRT_Device dev[1] = { { { 0 } } }; static PJRT_Device *devs[1] = { &dev[0] }; static PJRT_DeviceDescription *descs[1] = { &dev[0].d }; static const size_t ndev = 1;
static int seen(int id) { for (size_t i = 0; i < ndev; ++i) if (devs[i]->d.id == id) return 1; return 0; }
static pthread_mutex_t notes_mu = PTHREAD_MUTEX_INITIALIZER; static g6_note mem_note[1][16]; static int mem_notes[1];
static void *note_get(g6_note *n, int c, const void *k) { for (int i = 0; i < c; ++i) if (n[i].key == k) return n[i].val; return NULL; }
static int mem_no(const PJRT_Memory *m) { (void)m; return 0; }
static void *mem_get(PJRT_Memory *m, const void *k) { const int d = mem_no(m); pthread_mutex_lock(&notes_mu); void *v = note_get(mem_note[d], mem_notes[d], k); pthread_mutex_unlock(&notes_mu); return v; }
static void mem_set(PJRT_Memory *m, const void *k, void *v, void (*f)(void *)) { const int d = mem_no(m); g6_note *n = mem_note[d]; pthread_mutex_lock(&notes_mu); int i = 0; while (i < mem_notes[d] && n[i].key != k) ++i; if (i < 16) { if (i < mem_notes[d] && n[i].dtor) n[i].dtor(n[i].val); n[i] = (g6_note){ k, v, f }; if (i == mem_notes[d]) ++mem_notes[d]; } pthread_mutex_unlock(&notes_mu); }
static const PJRT_Memory_FunctionTable MEMT = { PJRT_Memory_FunctionTable_STRUCT_SIZE, NULL, PJRT_Memory_STRUCT_SIZE, mem_get, mem_set };
static struct PJRT_Memory mem[1] = { { &MEMT, 0, 0 } }; static PJRT_Memory *mems[1] = { &mem[0] }; static struct PJRT_TopologyDescription topo0; static struct PJRT_Client client0 = { { -1 }, PTHREAD_MUTEX_INITIALIZER };
static const char *const DEVNAME[1] = { "Tensor G6 NPU" }; static const char KIND[] = "device", VERSION[] = "pjrt_g6 0.1";

static int logging(void) { static int v = -1; if (v < 0) { const char *e = getenv("G6_PJRT_LOG"); v = e && *e && *e != '0'; } return v; }
#define LOG(...) do { if (logging()) { fprintf(stderr, "[pjrt_g6] " __VA_ARGS__); fputc('\n', stderr); } } while (0)
static void e_free(PJRT_Error *e) { free(e); }
static void e_msg(const PJRT_Error *e, const char **m, size_t *n) { *m = ((const g6_error *)e)->msg; *n = strlen(*m); }
static PJRT_Error_Code e_code(const PJRT_Error *e) { return ((const g6_error *)e)->code; }
static void e_pay(const PJRT_Error *e, PJRT_Error_PayloadVisitor v, void *u) { (void)e; (void)v; (void)u; }
static const PJRT_Error_FunctionTable ERRT = { PJRT_Error_FunctionTable_STRUCT_SIZE, PJRT_Error_STRUCT_SIZE, NULL, e_free, e_msg, e_code, e_pay };
__attribute__((format(printf, 2, 3))) static PJRT_Error *err(PJRT_Error_Code c, const char *f, ...) { g6_error *e = calloc(1, sizeof *e); e->base.vtable = &ERRT; va_list a; va_start(a, f); vsnprintf(e->msg, sizeof e->msg, f, a); va_end(a); e->code = c; LOG("error %d: %s", c, e->msg); return &e->base; }
static PJRT_Event *done(void) { return calloc(1, sizeof(PJRT_Event)); }
static const char *platform(void) { const char *e = getenv("G6_PJRT_PLATFORM"); return e && *e ? e : "tpu"; }
#define F(n) static PJRT_Error *n(PJRT_##n##_Args *a)
#define OK do { LOG("%s", __func__); return NULL; } while (0)

static int type_bits(PJRT_Buffer_Type t) { switch (t) {
  case PJRT_Buffer_Type_PRED: case PJRT_Buffer_Type_S8: case PJRT_Buffer_Type_U8: return 8;
  case PJRT_Buffer_Type_S16: case PJRT_Buffer_Type_U16: case PJRT_Buffer_Type_F16: case PJRT_Buffer_Type_BF16: return 16;
  case PJRT_Buffer_Type_S32: case PJRT_Buffer_Type_U32: case PJRT_Buffer_Type_F32: return 32;
  case PJRT_Buffer_Type_S64: case PJRT_Buffer_Type_U64: case PJRT_Buffer_Type_F64: return 64; default: return 0; } }

// ---- errors, events
static void Error_Destroy(PJRT_Error_Destroy_Args *a) { free((void *)a->error); }
static void Error_Message(PJRT_Error_Message_Args *a) { e_msg(a->error, &a->message, &a->message_size); }
F(Error_GetCode) { a->code = e_code(a->error); return NULL; }
F(Error_ForEachPayload) { (void)a; return NULL; }
F(Event_Destroy) { free(a->event); return NULL; }
F(Event_IsReady) { a->is_ready = true; return NULL; }
F(Event_Error) { (void)a; return NULL; }
F(Event_Await) { (void)a; return NULL; }
F(Event_OnReady) { a->callback(NULL, a->user_arg); return NULL; }     // every call here is finished before it returns

// ---- plug-in, client, device
F(Plugin_Initialize) { (void)a; OK; }
F(Plugin_Attributes) { a->attributes = NULL; a->num_attributes = 0; OK; }
static int full(int fd, void *p, size_t n, int wr) { char *c = p; while (n) { ssize_t r = wr ? write(fd, c, n) : read(fd, c, n); if (r < 0 && errno == EINTR) continue; if (r <= 0) return -1; c += r; n -= (size_t)r; } return 0; }
static int dial(const char *path) { struct sockaddr_un u = { .sun_family = AF_UNIX }; snprintf(u.sun_path, sizeof u.sun_path, "%s", path); int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0); if (fd >= 0 && connect(fd, (struct sockaddr *)&u, sizeof u)) { const int e = errno; close(fd); errno = e; fd = -1; } return fd; }
F(Client_Create) { const char *s = getenv("G6_PJRT_SOCKET"), *vis = getenv("TPU_VISIBLE_DEVICES"); if (!s || !*s) return err(PJRT_Error_Code_FAILED_PRECONDITION, "G6_PJRT_SOCKET is not set: start your program with run.sh, which starts g6_worker first");
  if (vis && *vis && strcmp(vis, "0")) return err(PJRT_Error_Code_INVALID_ARGUMENT, "TPU_VISIBLE_DEVICES=%s: there is only device 0", vis);
  if (strlen(s) >= sizeof((struct sockaddr_un *)0)->sun_path) return err(PJRT_Error_Code_INVALID_ARGUMENT, "G6_PJRT_SOCKET is too long: %s", s);
  if (client0.fd[0] < 0 && (client0.fd[0] = dial(s)) < 0) return err(PJRT_Error_Code_UNAVAILABLE, "the NPU worker does not answer at %s (%s): start g6_worker first", s, strerror(errno));
  a->client = &client0; OK; }
F(Client_Destroy) { if (a->client->fd[0] >= 0) close(a->client->fd[0]); a->client->fd[0] = -1; OK; }
F(Client_PlatformName) { a->platform_name = platform(); a->platform_name_size = strlen(a->platform_name); return NULL; }
F(Client_ProcessIndex) { a->process_index = 0; return NULL; }
F(Client_PlatformVersion) { a->platform_version = VERSION; a->platform_version_size = sizeof VERSION - 1; return NULL; }
F(Client_Devices) { a->devices = devs; a->num_devices = ndev; OK; }
F(Client_AddressableDevices) { a->addressable_devices = devs; a->num_addressable_devices = ndev; OK; }
F(Client_LookupDevice) { if (!seen(a->id)) return err(PJRT_Error_Code_INVALID_ARGUMENT, "no device %d", a->id); a->device = &dev[a->id]; return NULL; }
F(Client_LookupAddressableDevice) { if (!seen(a->local_hardware_id)) return err(PJRT_Error_Code_INVALID_ARGUMENT, "no device %d", a->local_hardware_id); a->addressable_device = &dev[a->local_hardware_id]; return NULL; }
F(Client_AddressableMemories) { a->addressable_memories = mems; a->num_addressable_memories = ndev; OK; }
F(Client_DefaultDeviceAssignment) { if (a->num_replicas * a->num_partitions != 1) return err(PJRT_Error_Code_INVALID_ARGUMENT, "one device only"); a->default_assignment[0] = devs[0]->d.id; OK; }
F(Client_TopologyDescription) { a->topology = &topo0; OK; }
F(TopologyDescription_Destroy) { (void)a; return NULL; }
F(TopologyDescription_PlatformName) { a->platform_name = platform(); a->platform_name_size = strlen(a->platform_name); return NULL; }
F(TopologyDescription_PlatformVersion) { a->platform_version = VERSION; a->platform_version_size = sizeof VERSION - 1; return NULL; }
F(TopologyDescription_GetDeviceDescriptions) { a->descriptions = descs; a->num_descriptions = ndev; OK; }
F(TopologyDescription_Attributes) { a->attributes = NULL; a->num_attributes = 0; OK; }
F(DeviceDescription_Id) { a->id = a->device_description->id; return NULL; }
F(DeviceDescription_ProcessIndex) { a->process_index = 0; return NULL; }
static const int64_t XYZ[2][3] = { { 0, 0, 0 }, { 1, 0, 0 } }; static PJRT_NamedValue dattrs[2][2];
F(DeviceDescription_Attributes) { const int id = a->device_description->id; PJRT_NamedValue *dattr = dattrs[id]; dattr[0] = (PJRT_NamedValue){ .struct_size = PJRT_NamedValue_STRUCT_SIZE, .name = "coords", .name_size = 6, .type = PJRT_NamedValue_kInt64List, .int64_array_value = XYZ[id], .value_size = 3 }; dattr[1] = (PJRT_NamedValue){ .struct_size = PJRT_NamedValue_STRUCT_SIZE, .name = "core_on_chip", .name_size = 12, .type = PJRT_NamedValue_kInt64, .int64_value = 0, .value_size = 1 }; a->attributes = dattr; a->num_attributes = 2; OK; }
static void no_free(PJRT_Device_Attributes *d) { (void)d; }
F(Device_GetAttributes) { a->attributes = NULL; a->num_attributes = 0; a->device_attributes = NULL; a->attributes_deleter = no_free; OK; }
F(DeviceDescription_Kind) { a->device_kind = DEVNAME[a->device_description->id]; a->device_kind_size = strlen(a->device_kind); return NULL; }
F(DeviceDescription_DebugString) { a->debug_string = DEVNAME[a->device_description->id]; a->debug_string_size = strlen(a->debug_string); return NULL; }
F(DeviceDescription_ToString) { a->to_string = DEVNAME[a->device_description->id]; a->to_string_size = strlen(a->to_string); return NULL; }
F(Device_GetDescription) { a->device_description = &a->device->d; return NULL; }
F(Device_IsAddressable) { a->is_addressable = true; return NULL; }
F(Device_LocalHardwareId) { a->local_hardware_id = a->device->d.id; return NULL; }
F(Device_AddressableMemories) { { static PJRT_Memory *const M[2] = { &mem[0], &mem[1] }; a->memories = (PJRT_Memory *const *)&M[a->device->d.id]; } a->num_memories = 1; return NULL; }
F(Device_DefaultMemory) { a->memory = &mem[a->device->d.id]; return NULL; }
F(Memory_Id) { a->id = mem_no(a->memory); return NULL; }
F(Memory_Kind) { a->kind = KIND; a->kind_size = sizeof KIND - 1; return NULL; }
F(Memory_Kind_Id) { a->kind_id = 0; return NULL; }
F(Memory_DebugString) { a->debug_string = KIND; a->debug_string_size = sizeof KIND - 1; return NULL; }
F(Memory_ToString) { a->to_string = KIND; a->to_string_size = sizeof KIND - 1; return NULL; }
F(Memory_AddressableByDevices) { { static PJRT_Device *const D[2] = { &dev[0], &dev[1] }; a->devices = (PJRT_Device *const *)&D[mem_no(a->memory)]; } a->num_devices = 1; return NULL; }

// ---- buffers
static int64_t in_use, in_use_peak;
static void count(int64_t n) { const int64_t v = __sync_add_and_fetch(&in_use, n); if (v > in_use_peak) in_use_peak = v; }
static int shared(size_t n, void **p) { const int fd = memfd_create("g6", MFD_CLOEXEC); if (fd < 0) return -1; if (ftruncate(fd, (off_t)n) || (*p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0)) == MAP_FAILED) { *p = NULL; close(fd); return -1; } return fd; }
static int room(PJRT_Buffer *b) { if (b->bytes >= G6_MAPPED && (b->fd = shared(b->bytes, &b->data)) >= 0) return 1; if (posix_memalign(&b->data, 64, b->bytes ? b->bytes : 64)) { b->data = NULL; return 0; } return 1; }
static void empty(PJRT_Buffer *b) { if (b->fd >= 0) { munmap(b->data, b->bytes); close(b->fd); b->fd = -1; } else free(b->data); b->data = NULL; }
static PJRT_Buffer *buf_new(PJRT_Buffer_Type t, const int64_t *d, size_t r) { if (r > G6_MAXRANK || !type_bits(t)) return NULL; static uint64_t serials; PJRT_Buffer *b = calloc(1, sizeof *b); b->serial = __sync_add_and_fetch(&serials, 1); b->type = t; b->rank = r; b->bytes = (size_t)type_bits(t) / 8; for (size_t i = 0; i < r; ++i) { b->dims[i] = d[i]; b->m2m[i] = (int64_t)(r - 1 - i); b->bytes *= (size_t)d[i]; } b->fd = -1; count((int64_t)b->bytes); return b; }   // without memory
static PJRT_Buffer *buf_full(PJRT_Buffer_Type t, const int64_t *d, size_t r) { PJRT_Buffer *b = buf_new(t, d, r); if (b && !room(b)) { count(-(int64_t)b->bytes); free(b); b = NULL; } return b; }
// copies an array between any strided layout and the dense one; strides in bytes
static void strided(char *dst, const int64_t *ds, const char *src, const int64_t *ss, const int64_t *dims, size_t r, size_t e) { if (!r) { memcpy(dst, src, e); return; } for (int64_t i = 0; i < dims[0]; ++i) strided(dst + i * ds[0], ds + 1, src + i * ss[0], ss + 1, dims + 1, r - 1, e); }
static void dense(int64_t *s, const int64_t *dims, size_t r, size_t e) { int64_t v = (int64_t)e; for (size_t i = r; i--;) { s[i] = v; v *= dims[i]; } }
F(Client_BufferFromHostBuffer) { PJRT_Buffer *b = buf_full(a->type, a->dims, a->num_dims); if (!b) return err(PJRT_Error_Code_UNIMPLEMENTED, "buffer of type %d with %zu dimensions", a->type, a->num_dims);
  const size_t e = (size_t)type_bits(a->type) / 8; int64_t s[G6_MAXRANK]; dense(s, b->dims, b->rank, e); if (b->bytes) { if (a->byte_strides && a->num_byte_strides && memcmp(s, a->byte_strides, 8 * b->rank)) strided(b->data, s, a->data, a->byte_strides, b->dims, b->rank, e); else memcpy(b->data, a->data, b->bytes); }
  b->dev = a->device ? a->device->d.id : a->memory ? mem_no(a->memory) : devs[0]->d.id; a->buffer = b; a->done_with_host_buffer = done(); OK; }
F(Client_CreateUninitializedBuffer) { PJRT_Buffer *b = buf_full(a->shape_element_type, a->shape_dims, a->shape_num_dims); if (!b) return err(PJRT_Error_Code_UNIMPLEMENTED, "buffer of type %d with %zu dimensions", a->shape_element_type, a->shape_num_dims); memset(b->data, 0, b->bytes); b->dev = a->device ? a->device->d.id : a->memory ? mem_no(a->memory) : devs[0]->d.id; a->buffer = b; OK; }
static void leave(PJRT_Buffer *b) { if (!b->home) return; g6_exe *x = b->home; PJRT_Buffer **h = &holder[x->m.group][x->m.in[b->home_in].state - 1]; if (*h == b) *h = NULL; b->home = NULL; exe_drop(x); }   // b no longer lies on the NPU
static PJRT_Error *local(PJRT_Buffer *b) {                          // makes sure that b's values are here. Under client0.mu
  if (b->data || !b->home) return NULL; g6_exe *x = b->home; g6_req q = { G6_MAGIC, G6_FETCH, x->id, (uint64_t)b->home_in }; g6_rep r; if (full(client0.fd[x->dev], &q, sizeof q, 1) || full(client0.fd[x->dev], &r, sizeof r, 0)) return err(PJRT_Error_Code_UNAVAILABLE, "the NPU worker went away"); if (r.code) return err(PJRT_Error_Code_INTERNAL, "%s", r.msg);
  if (!room(b)) return err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "no memory"); memcpy(b->data, x->map + x->m.in[b->home_in].off, b->bytes); return NULL; }
static PJRT_Error *here(PJRT_Buffer *b) { pthread_mutex_lock(&client0.mu); PJRT_Error *e = local(b); pthread_mutex_unlock(&client0.mu); return e; }
static void gone(PJRT_Buffer *b) { pthread_mutex_lock(&client0.mu); leave(b); pthread_mutex_unlock(&client0.mu); }
F(Buffer_Destroy) { if (a->buffer) { gone(a->buffer); if (!a->buffer->deleted) count(-(int64_t)a->buffer->bytes); empty(a->buffer); free(a->buffer); } return NULL; }
F(Buffer_CopyToDevice) { PJRT_Buffer *s = a->buffer; if (s->deleted) return err(PJRT_Error_Code_FAILED_PRECONDITION, "buffer was deleted"); PJRT_Error *e = here(s); if (e) return e; PJRT_Buffer *b = buf_full(s->type, s->dims, s->rank); if (!b) return err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "no memory"); memcpy(b->data, s->data, s->bytes); b->dev = a->dst_device->d.id; a->dst_buffer = b; OK; }
F(Buffer_ElementType) { a->type = a->buffer->type; return NULL; }
F(Buffer_Dimensions) { a->dims = a->buffer->dims; a->num_dims = a->buffer->rank; return NULL; }
F(Buffer_UnpaddedDimensions) { a->unpadded_dims = a->buffer->dims; a->num_dims = a->buffer->rank; return NULL; }
F(Buffer_DynamicDimensionIndices) { a->dynamic_dim_indices = NULL; a->num_dynamic_dims = 0; return NULL; }
F(Buffer_GetMemoryLayout) { a->layout = (PJRT_Buffer_MemoryLayout){ .struct_size = PJRT_Buffer_MemoryLayout_STRUCT_SIZE, .type = PJRT_Buffer_MemoryLayout_Type_Tiled }; a->layout.tiled = (PJRT_Buffer_MemoryLayout_Tiled){ .struct_size = PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE, .minor_to_major = a->buffer->m2m, .minor_to_major_size = a->buffer->rank }; return NULL; }
F(Buffer_OnDeviceSizeInBytes) { a->on_device_size_in_bytes = a->buffer->bytes; return NULL; }
F(Buffer_Device) { a->device = &dev[a->buffer->dev]; return NULL; }
F(Buffer_Memory) { a->memory = &mem[a->buffer->dev]; return NULL; }
F(Buffer_Delete) { if (a->buffer->deleted) return NULL; gone(a->buffer); count(-(int64_t)a->buffer->bytes); a->buffer->deleted = 1; empty(a->buffer); return NULL; }
F(Buffer_IsDeleted) { a->is_deleted = a->buffer->deleted; return NULL; }
F(Buffer_IsOnCpu) { a->is_on_cpu = false; return NULL; }
F(Buffer_ReadyEvent) { a->event = done(); return NULL; }
F(Buffer_ToHostBuffer) { PJRT_Buffer *b = a->src; if (b->deleted) return err(PJRT_Error_Code_FAILED_PRECONDITION, "buffer was deleted"); if (!a->dst) { a->dst_size = b->bytes; return NULL; } if (a->dst_size < b->bytes) return err(PJRT_Error_Code_INVALID_ARGUMENT, "target has %zu bytes, the buffer %zu", a->dst_size, b->bytes); { PJRT_Error *x = here(b); if (x) return x; }
  const size_t e = (size_t)type_bits(b->type) / 8; int64_t s[G6_MAXRANK], t[G6_MAXRANK]; dense(s, b->dims, b->rank, e); memcpy(t, s, sizeof t); const PJRT_Buffer_MemoryLayout *l = a->host_layout;
  if (l && l->type == PJRT_Buffer_MemoryLayout_Type_Strides && l->strides.num_byte_strides == b->rank) memcpy(t, l->strides.byte_strides, 8 * b->rank);
  else if (l && l->type == PJRT_Buffer_MemoryLayout_Type_Tiled) { if (l->tiled.num_tiles) return err(PJRT_Error_Code_UNIMPLEMENTED, "tiled host layout"); int64_t v = (int64_t)e; for (size_t i = 0; i < l->tiled.minor_to_major_size && i < b->rank; ++i) { const int64_t d = l->tiled.minor_to_major[i]; t[d] = v; v *= b->dims[d]; } }
  if (b->bytes) { if (memcmp(s, t, 8 * b->rank)) strided(a->dst, t, b->data, s, b->dims, b->rank, e); else memcpy(a->dst, b->data, b->bytes); }
  a->event = done(); OK; }

F(Device_MemoryStats) { a->bytes_in_use = in_use; a->peak_bytes_in_use = in_use_peak; a->peak_bytes_in_use_is_set = true; a->num_allocs_is_set = a->largest_alloc_size_is_set = a->bytes_limit_is_set = a->bytes_reserved_is_set = a->peak_bytes_reserved_is_set = a->bytes_reservable_limit_is_set = a->largest_free_block_bytes_is_set = a->pool_bytes_is_set = a->peak_pool_bytes_is_set = false; return NULL; }

// ---- programs
static int dead[4096], ndead;                                         // programs to drop, told to the worker with the next request
static void bury(void) { int id[4096], n; pthread_mutex_lock(&notes_mu); n = ndead; memcpy(id, dead, sizeof(int) * (size_t)n); ndead = 0; pthread_mutex_unlock(&notes_mu); for (int i = 0; i < n; ++i) { g6_req q = { G6_MAGIC, G6_DROP, id[i], 0 }; full(client0.fd[0], &q, sizeof q, 1); } }   // under client0.mu
static void exe_drop(g6_exe *x) { if (__sync_sub_and_fetch(&x->refs, 1)) return; if (x->map) { pthread_mutex_lock(&notes_mu); if (ndead < 4096) dead[ndead++] = x->id; pthread_mutex_unlock(&notes_mu); } for (int i = 0; i < x->notes; ++i) if (x->note[i].dtor) x->note[i].dtor(x->note[i].val); if (x->map) munmap(x->map, x->mapn); free(x->code); free(x->opts); free(x); }
static void x_inc(PJRT_Executable *x) { __sync_add_and_fetch(&((g6_exe *)x)->refs, 1); }
static void x_dec(PJRT_Executable *x) { exe_drop((g6_exe *)x); }
static void *x_user(PJRT_Executable *p, const void *k, void *(*mk)(PJRT_Executable *), void (*d)(void *)) { g6_exe *x = (g6_exe *)p; pthread_mutex_lock(&notes_mu); void *v = note_get(x->note, x->notes, k); pthread_mutex_unlock(&notes_mu); if (v || !mk || !(v = mk(p))) return v;
  pthread_mutex_lock(&notes_mu); void *o = note_get(x->note, x->notes, k); if (!o && x->notes < 16) x->note[x->notes++] = (g6_note){ k, v, d }; pthread_mutex_unlock(&notes_mu); if (o) { if (d) d(v); return o; } return v; }
static const PJRT_Executable_FunctionTable EXET = { PJRT_Executable_FunctionTable_STRUCT_SIZE, NULL, PJRT_Executable_STRUCT_SIZE, x_inc, x_dec, x_user };
// CompileOptionsProto holds a DeviceAssignmentProto {1 replica, 1 part, devices [id]}: its bytes are 08 01 10 01 1a LEN 0a LEN ID. Without one the program is for the first device this process sees.
static int device_of(const char *o, size_t n) { static const unsigned char K[5] = { 8, 1, 16, 1, 26 }; for (size_t i = 0; i + 9 <= n; ++i) if (!memcmp(o + i, K, 5)) { const unsigned char *p = (const unsigned char *)o + i + 5; if (p[0] == 3 && p[1] == 10 && p[2] == 1) return p[3]; if (p[0] == 2 && p[1] == 8) return p[2]; } return devs[0]->d.id; }
static PJRT_Error *compile(PJRT_Client *c, const PJRT_Program *p, const char *opt, size_t on, PJRT_LoadedExecutable **out) {
  LOG("compile: format %.*s, %zu bytes", (int)p->format_size, p->format, p->code_size); if (p->format_size != 4 || memcmp(p->format, "mlir", 4)) return err(PJRT_Error_Code_UNIMPLEMENTED, "program format %.*s", (int)p->format_size, p->format);
  const int dn = device_of(opt, on); if (!seen(dn)) return err(PJRT_Error_Code_INVALID_ARGUMENT, "no device %d", dn); const int fc = c->fd[dn]; if (fc < 0) return err(PJRT_Error_Code_UNAVAILABLE, "no worker for %s: it was not started", DEVNAME[dn]);
  g6_exe *x = calloc(1, sizeof *x); x->dev = dn; x->base.vtable = &EXET; g6_req q = { G6_MAGIC, G6_COMPILE, 0, p->code_size }; g6_rep r; pthread_mutex_lock(&c->mu); bury();
  int bad = full(fc, &q, sizeof q, 1) || full(fc, p->code, p->code_size, 1) || full(fc, &r, sizeof r, 0) || (!r.code && full(fc, &x->m, sizeof x->m, 0)); pthread_mutex_unlock(&c->mu);
  if (bad) { free(x); return err(PJRT_Error_Code_UNAVAILABLE, "the NPU worker went away while compiling"); } if (r.code) { free(x); return err(PJRT_Error_Code_INTERNAL, "%s", r.msg); }
  x->id = r.id; x->refs = 1; snprintf(x->name, sizeof x->name, "g6_%d", x->id); snprintf(x->print, sizeof x->print, "%016llx", (unsigned long long)x->m.hash); x->code = malloc(p->code_size); memcpy(x->code, p->code, p->code_size); x->coden = p->code_size; x->opts = malloc(on + 1); if (on) memcpy(x->opts, opt, on); x->optn = on; for (int i = 0; i < G6_MAXIO; ++i) { x->pkinds[i] = KIND; x->pkindn[i] = sizeof KIND - 1; } size_t k = 0;
  for (int i = 0; i < x->m.nout; ++i) { const g6_io *o = &x->m.out[i]; x->otype[i] = (PJRT_Buffer_Type)o->type; x->orank[i] = (size_t)o->rank; x->kinds[i] = KIND; x->kindn[i] = sizeof KIND - 1; for (int j = 0; j < o->rank; ++j) x->odims[k++] = o->dims[j]; }
  int fd = open(x->m.shm, O_RDWR | O_CLOEXEC); if (fd < 0) { PJRT_Error *e = err(PJRT_Error_Code_INTERNAL, "%s: %s", x->m.shm, strerror(errno)); free(x->code); free(x); return e; } x->mapn = x->m.shm_size; x->map = mmap(NULL, x->mapn, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); close(fd);
  if (x->map == MAP_FAILED) { x->map = NULL; exe_drop(x); return err(PJRT_Error_Code_INTERNAL, "shared memory: %s", strerror(errno)); }
  PJRT_LoadedExecutable *l = calloc(1, sizeof *l); l->x = x; *out = l; LOG("compiled: program %d, %d inputs, %d outputs", x->id, x->m.nin, x->m.nout); return NULL; }
F(Client_Compile) { return compile(a->client, a->program, a->compile_options, a->compile_options_size, &a->executable); }
static int hand_over(int k, const int *fd, int n) { for (int at = 0; at < n;) { const int c = n - at < G6_FDS ? n - at : G6_FDS; union { struct cmsghdr h; char b[CMSG_SPACE(sizeof(int) * G6_FDS)]; } u; memset(&u, 0, sizeof u); char x = 0; struct iovec v = { &x, 1 }; struct msghdr m = { .msg_iov = &v, .msg_iovlen = 1, .msg_control = &u, .msg_controllen = CMSG_SPACE(sizeof(int) * (size_t)c) }; struct cmsghdr *h = CMSG_FIRSTHDR(&m); h->cmsg_level = SOL_SOCKET; h->cmsg_type = SCM_RIGHTS; h->cmsg_len = CMSG_LEN(sizeof(int) * (size_t)c); memcpy(CMSG_DATA(h), fd + at, sizeof(int) * (size_t)c); ssize_t z; do z = sendmsg(k, &m, 0); while (z < 0 && errno == EINTR); if (z != 1) return -1; at += c; } return 0; }
F(LoadedExecutable_Execute) { g6_exe *x = a->executable->x; const g6_meta *m = &x->m; if (a->num_devices != 1 || a->num_args != (size_t)m->nin) return err(PJRT_Error_Code_INVALID_ARGUMENT, "%zu devices, %zu inputs; the program has %d inputs", a->num_devices, a->num_args, m->nin);
  for (int i = 0; i < m->nin; ++i) { const PJRT_Buffer *b = a->argument_lists[0][i]; if (b->deleted) return err(PJRT_Error_Code_FAILED_PRECONDITION, "input %d was deleted", i); if (b->dev != x->dev) return err(PJRT_Error_Code_INVALID_ARGUMENT, "input %d lies on device %d, the program runs on device %d", i, b->dev, x->dev); if (b->bytes != m->in[i].bytes || (int)b->type != m->in[i].type) return err(PJRT_Error_Code_INVALID_ARGUMENT, "input %d: %zu bytes of type %d, the program wants %zu of type %d", i, b->bytes, b->type, (size_t)m->in[i].bytes, m->in[i].type); }
  // States (attention caches) stay on the NPU: nothing is copied as long as the same buffer comes back. Whoever still holds on to values that are about to be overwritten gets them first, unless JAX gave them away (donate_argnums).
  pthread_mutex_lock(&client0.mu); PJRT_Error *e = NULL; uint8_t new[G6_MAXIO], given[G6_MAXIO] = {0}; PJRT_Buffer *const *in = a->argument_lists[0]; const PJRT_ExecuteOptions *o = a->options;
  for (int i = 0; i < m->nin; ++i) { given[i] = (uint8_t)m->in[i].donate; if (o) for (size_t k = 0; k < o->num_non_donatable_input_indices; ++k) if (o->non_donatable_input_indices[k] == i) given[i] = 0; }
  for (int i = 0; i < m->nin && !e; ++i) { PJRT_Buffer *b = in[i]; new[i] = m->in[i].state ? holder[m->group][m->in[i].state - 1] != b : !m->in[i].weight || x->last[i] != b->serial; if (new[i]) e = local(b); }
  for (int i = 0; i < m->nin && !e; ++i) if (m->in[i].state) { PJRT_Buffer *h = holder[m->group][m->in[i].state - 1]; if (!h) continue; int away = 0; for (int k = 0; k < m->nin; ++k) away |= in[k] == h && given[k]; if (!away && !h->data) { static int told; if (!told++) LOG("a cache is copied out before it is overwritten, because the old one is still in use: jax.jit(..., donate_argnums=...) avoids that"); e = local(h); } if (!e) leave(h); }
  if (e) { pthread_mutex_unlock(&client0.mu); return e; } for (int i = 0; i < m->nin; ++i) if (new[i]) { if (m->in[i].weight != 2) memcpy(x->map + m->in[i].off, in[i]->data, m->in[i].bytes); if (m->in[i].weight) x->last[i] = in[i]->serial; } __sync_synchronize();
  // Large weights: when one of them (or a small one) is new, all of them are handed over, because the worker keeps only the packed form
  static uint64_t serial[G6_MAXIO]; static int fd[G6_MAXIO], own[G6_MAXIO]; int nfd = 0, nown = 0, fresh = 0; for (int i = 0; i < m->nin; ++i) fresh |= new[i] && m->in[i].weight; for (int i = 0; i < m->nin; ++i) if (m->in[i].weight == 2) { new[i] = 0; if (!fresh) continue; new[i] = 2; serial[nfd] = in[i]->serial; int f = in[i]->fd; if (f < 0) { void *p = NULL; f = shared(in[i]->bytes, &p); if (f >= 0) { memcpy(p, in[i]->data, in[i]->bytes); munmap(p, in[i]->bytes); own[nown++] = f; } else if (!e) e = err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "no shared memory for weight %d: %s", i, strerror(errno)); } fd[nfd++] = f; }
  if (e) { for (int i = 0; i < nown; ++i) close(own[i]); memset(x->last, 0, sizeof x->last); pthread_mutex_unlock(&client0.mu); return e; }
  g6_req q = { G6_MAGIC, G6_RUN, x->id, (uint64_t)m->nin }; g6_rep r; if (full(client0.fd[x->dev], &q, sizeof q, 1) || full(client0.fd[x->dev], new, (size_t)m->nin, 1) || (nfd && (full(client0.fd[x->dev], serial, sizeof *serial * (size_t)nfd, 1) || hand_over(client0.fd[x->dev], fd, nfd))) || full(client0.fd[x->dev], &r, sizeof r, 0)) e = err(PJRT_Error_Code_UNAVAILABLE, "the NPU worker went away while running"); else if (r.code) e = err(PJRT_Error_Code_INTERNAL, "%s", r.msg);
  for (int i = 0; i < nown; ++i) close(own[i]); if (e) memset(x->last, 0, sizeof x->last);
  for (int i = 0; i < m->nin; ++i) if (given[i] && !in[i]->deleted) { leave(in[i]); count(-(int64_t)in[i]->bytes); in[i]->deleted = 1; empty(in[i]); }
  if (!e) for (int i = 0; i < m->nout; ++i) { PJRT_Buffer *b = buf_new((PJRT_Buffer_Type)m->out[i].type, m->out[i].dims, (size_t)m->out[i].rank); b->dev = x->dev; a->output_lists[0][i] = b; if (!m->out[i].state) { if (!room(b)) abort(); memcpy(b->data, x->map + m->out[i].off, b->bytes); continue; } b->home = x; __sync_add_and_fetch(&x->refs, 1); for (int k = 0; k < m->nin; ++k) if (m->in[k].state == m->out[i].state) b->home_in = k; holder[m->group][m->out[i].state - 1] = b; }
  pthread_mutex_unlock(&client0.mu); if (e) return e; if (a->device_complete_events) a->device_complete_events[0] = done(); LOG("run: program %d, %.3f ms on the NPU", x->id, r.ms); return NULL; }
static PJRT_LogicalDeviceIds LOGICAL[1] = { { 0, 0 } }; static const char ASSIGN[1][9] = { { 0x08, 1, 0x10, 1, 0x1a, 3, 0x0a, 1, 0 } };   // DeviceAssignmentProto: one replica, one part, device 0
static void no_free_da(PJRT_DeviceAssignmentSerialized *d) { (void)d; }
static void no_free_co(PJRT_SerializedCompileOptions *d) { (void)d; }
F(LoadedExecutable_AddressableDeviceLogicalIds) { a->addressable_device_logical_ids = LOGICAL; a->num_addressable_device_logical_ids = 1; return NULL; }
F(LoadedExecutable_GetDeviceAssignment) { a->serialized_bytes = ASSIGN[a->executable->x->dev]; a->serialized_bytes_size = sizeof ASSIGN[0]; a->serialized_device_assignment = NULL; a->serialized_device_assignment_deleter = no_free_da; return NULL; }
F(LoadedExecutable_Fingerprint) { a->executable_fingerprint = a->executable->x->print; a->executable_fingerprint_size = strlen(a->executable->x->print); return NULL; }
F(Executable_GetCompileOptions) { g6_exe *x = (g6_exe *)a->executable; a->serialized_bytes = x->opts; a->serialized_bytes_size = x->optn; a->serialized_compile_options = NULL; a->serialized_compile_options_deleter = no_free_co; return NULL; }
F(Executable_ParameterMemoryKinds) { g6_exe *x = (g6_exe *)a->executable; a->num_parameters = (size_t)x->m.nin; a->memory_kinds = x->pkinds; a->memory_kind_sizes = x->pkindn; return NULL; }
F(Executable_GetCompiledMemoryStats) { g6_exe *x = (g6_exe *)a->executable; int64_t i = 0, o = 0; for (int k = 0; k < x->m.nin; ++k) i += (int64_t)x->m.in[k].bytes; for (int k = 0; k < x->m.nout; ++k) o += (int64_t)x->m.out[k].bytes; const size_t from = offsetof(PJRT_Executable_GetCompiledMemoryStats_Args, generated_code_size_in_bytes); if (a->struct_size > from) memset((char *)a + from, 0, (a->struct_size < sizeof *a ? a->struct_size : sizeof *a) - from); a->generated_code_size_in_bytes = (int64_t)x->m.prog_bytes; a->argument_size_in_bytes = i; a->output_size_in_bytes = o; return NULL; }
F(LoadedExecutable_Destroy) { exe_drop(a->executable->x); free(a->executable); return NULL; }
F(LoadedExecutable_GetExecutable) { a->executable = &a->loaded_executable->x->base; x_inc(a->executable); return NULL; }
F(LoadedExecutable_AddressableDevices) { { static PJRT_Device *const D[2] = { &dev[0], &dev[1] }; a->addressable_devices = (PJRT_Device *const *)&D[a->executable->x->dev]; } a->num_addressable_devices = 1; return NULL; }
F(LoadedExecutable_Delete) { a->executable->deleted = 1; return NULL; }
F(LoadedExecutable_IsDeleted) { a->is_deleted = a->executable->deleted; return NULL; }
#define X ((g6_exe *)a->executable)
F(Executable_Destroy) { exe_drop(X); return NULL; }
F(Executable_Name) { a->executable_name = X->name; a->executable_name_size = strlen(X->name); return NULL; }
F(Executable_NumReplicas) { a->num_replicas = 1; return NULL; }
F(Executable_NumPartitions) { a->num_partitions = 1; return NULL; }
F(Executable_NumOutputs) { a->num_outputs = (size_t)X->m.nout; return NULL; }
F(Executable_SizeOfGeneratedCodeInBytes) { a->size_in_bytes = (int64_t)X->m.prog_bytes; return NULL; }
F(Executable_OutputMemoryKinds) { a->num_outputs = (size_t)X->m.nout; a->memory_kinds = X->kinds; a->memory_kind_sizes = X->kindn; return NULL; }
F(Executable_OutputElementTypes) { a->output_types = X->otype; a->num_output_types = (size_t)X->m.nout; return NULL; }
F(Executable_OutputDimensions) { a->num_outputs = (size_t)X->m.nout; a->dims = X->odims; a->dim_sizes = X->orank; return NULL; }
F(Executable_Fingerprint) { a->executable_fingerprint = X->print; a->executable_fingerprint_size = strlen(X->print); return NULL; }
F(Executable_OptimizedProgram) { g6_exe *x = X; PJRT_Program *p = a->program; p->format = "mlir"; p->format_size = 4; if (!p->code) p->code_size = x->coden; else { if (p->code_size < x->coden) return err(PJRT_Error_Code_INVALID_ARGUMENT, "too little room"); memcpy(p->code, x->code, x->coden); } OK; }

// ---- everything else: an error with the function's name (table made from the header by gen_table.py)
#include "table.inc"
const PJRT_Api *GetPjrtApi(void);
__attribute__((visibility("default"))) const PJRT_Api *GetPjrtApi(void) { static PJRT_Api api; static int once; if (!once) { fill(&api); once = 1; LOG("GetPjrtApi, version %d.%d", PJRT_API_MAJOR, PJRT_API_MINOR); } return &api; }
