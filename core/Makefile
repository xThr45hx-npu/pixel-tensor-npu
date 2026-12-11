# libnpu_g6.so — C ABI over the G6 NPU (dlopen'd vendor libs): direct DarwinnApi2 path (root / allowlist) or the Tachyon service (any app)
CC ?= clang
CFLAGS ?= -O2 -fPIC -Wall -Iinclude
libnpu_g6.so: src/npu_g6.c src/npu_g6_tachyon.inc src/npu_g6_pack.c include/npu_g6.h
	$(CC) $(CFLAGS) -shared -o $@ src/npu_g6.c src/npu_g6_pack.c -ldl -lm
clean:
	rm -f libnpu_g6.so
