CC ?= clang
CFLAGS ?= -O2 -Wall -Wextra
G4 = ../../g4
# ACCEL=1: the mainline DRM accel driver (/dev/accel/accel0) instead of the vendor /dev/edgetpu driver
ifeq ($(ACCEL),1)
CFLAGS += -DG4_ACCEL
endif
gemma3: gemma3.c $(G4)/src/npu_g4.c $(G4)/src/g4_tflite.c ../../common/spm_bpe.c
	$(CC) $(CFLAGS) -I$(G4)/include -I../../common -o $@ $^ -ldl -lm
clean:
	rm -f gemma3
