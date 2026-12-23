// Byte-level BPE tokenizer for LFM2 / LFM2.5 GGUF vocabularies (gpt2 byte encoding, llama3-style pre-split, ignore_merges),
// matching llama.cpp's tokenizer (llama-vocab.cpp / unicode.cpp). Data: assets/tok.bin written by gen_tok.py. Also for Qwen3.5,
// whose file models/qwen35_g4/hf2tok.py writes; its text should be in NFC already.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct lfm_tok lfm_tok;

lfm_tok *tok_load(const char *path);
void tok_free(lfm_tok *t);
// text -> ids. parse_special: control / user-defined token texts (e.g. "<|im_start|>") become their ids (llama.cpp parse_special).
// No BOS is added (the chat template writes it). Returns the number of ids (written up to max), or -1 on error.
int tok_encode(const lfm_tok *t, const char *text, size_t len, int parse_special, int32_t *ids, int max);
// id -> bytes of its text (normal tokens: the byte-decoded piece; control tokens: their literal text). *n = length.
const char *tok_piece(const lfm_tok *t, int32_t id, int *n);
int tok_is_control(const lfm_tok *t, int32_t id);
int32_t tok_find(const lfm_tok *t, const char *text);   // exact token text (as stored) -> id, or -1
int tok_n_vocab(const lfm_tok *t);
int32_t tok_bos(const lfm_tok *t);
