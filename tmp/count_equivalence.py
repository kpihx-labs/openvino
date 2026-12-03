"""Prove the tokenizer swap does not change what the 413 guard counts.

Compares, on the same IR directory and the same string:
  - new runtime path: openvino_genai engine, counting input_ids.data
  - old runtime path: transformers AutoTokenizer, len(encode())
"""

import numpy as np
import openvino_genai
from transformers import AutoTokenizer

TEXT = "hello world, this is a counting probe for the 413 guard"
IR = "/home/kpihx/.local/share/openvino/models/qwen3-1.7b"

engine = openvino_genai.Tokenizer(IR)
new = int(np.asarray(engine.encode(TEXT).input_ids.data).size)

legacy = AutoTokenizer.from_pretrained(IR)
old = len(legacy.encode(TEXT))

print(f"openvino_genai input_ids.data : {new}")
print(f"transformers len(encode())    : {old}")
print("MATCH" if new == old else f"MISMATCH (delta {new - old})")
