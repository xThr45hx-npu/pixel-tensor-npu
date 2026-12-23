CC ?= clang
CFLAGS ?= -O2 -Wall -Wextra
G4 = ../../g4
LFM = ../lfm2_onecall
qwen35: qwen35.c $(G4)/src/npu_g4.c $(G4)/src/g4_tflite.c $(LFM)/tok.c
	$(CC) $(CFLAGS) -I$(G4)/include -I$(LFM) -o $@ $^ -ldl -lm
clean:
	rm -f qwen35
