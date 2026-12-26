// what g4_program.c and g4_matmul.c share: one NPU connection per process, one lock
#pragma once
#include "npu_g4.h"
g4_dev *g4p_hold(void);        // takes the lock, opens the connection if needed and counts a user. NULL (lock free again): g4p_error()
void g4p_drop(void);           // with the lock held: one user less, the last one closes the connection
void g4p_lock(void);
void g4p_unlock(void);
g4_dev *g4p_device(void);      // with the lock held
int g4p_fail(const char *fmt, ...);   // sets g4p_error(), returns -1
