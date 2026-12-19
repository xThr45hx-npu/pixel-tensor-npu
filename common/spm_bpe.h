// spm_bpe — SentencePiece BPE encoder in C (Gemma tokenizer: BPE, byte fallback, identity normalizer, spaces -> U+2581,
// no dummy prefix). Reads the sentencepiece .model protobuf directly. Same algorithm as sentencepiece bpe_model.cc.
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct spm spm;
spm *spm_load(const char *model_path);                  // NULL on error (message on stderr)
int spm_encode(const spm *s, const char *text, int len, int32_t *ids, int max_ids);   // returns count (may exceed max_ids: truncated)
int spm_bos(const spm *s);
int spm_eos(const spm *s);
int spm_size(const spm *s);
int spm_decode(const spm *s, int id, char *out, int cap);   // the text a token stands for (U+2581 -> ' ', <0xNN> -> byte,
                                                            // control tokens -> ""); returns its length
void spm_free(spm *s);
#ifdef __cplusplus
}
#endif
