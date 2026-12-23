#!/usr/bin/env python3
"""hf2tok.py TOKENIZER.json OUT.tok: Qwen3.5's Hugging Face tokenizer -> the file models/lfm2_onecall/tok.c reads."""
import json
import struct
import sys

NORMAL, CONTROL, USER = 1, 3, 4

j = json.load(open(sys.argv[1], encoding="utf-8"))
tokens = {i: (s, NORMAL) for s, i in j["model"]["vocab"].items()}
for a in j["added_tokens"]:
  tokens[a["id"]] = (a["content"], CONTROL if a["special"] else USER)
assert sorted(tokens) == list(range(len(tokens))), "ids are not contiguous"
merges = [m if isinstance(m, str) else " ".join(m) for m in j["model"]["merges"]]

with open(sys.argv[2], "wb") as f:
  f.write(b"QWNTOK1\0" + struct.pack("<I", len(tokens)))
  for i in range(len(tokens)):
    s = tokens[i][0].encode()
    f.write(struct.pack("<BH", tokens[i][1], len(s)) + s)
  f.write(struct.pack("<I", len(merges)))
  for m in merges:
    s = m.encode()
    f.write(struct.pack("<H", len(s)) + s)
  f.write(struct.pack("<i", -1))  # no BOS
print(f"{len(tokens)} tokens, {len(merges)} merges")
