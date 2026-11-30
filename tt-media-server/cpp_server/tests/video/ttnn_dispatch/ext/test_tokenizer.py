#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""The C++ tokenizer (spiece.model reader, normalizer, unigram encoder, T5 wrapper) and prompt_clean against sentencepiece, the Hugging Face
T5Tokenizer and tt_dit's prompt_clean. No device needed."""

import glob
import random
import sys

import sentencepiece as spm
import ttnn  # noqa: F401
import ttnn_wan_cpp
from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline
from models.tt_dit.pipelines.wan.text_encoder import prompt_clean
from transformers import AutoTokenizer

d = glob.glob("/home/abulatovic/.cache/huggingface/hub/models--Wan-AI--Wan2.2-T2V-A14B-Diffusers/snapshots/*/tokenizer")[0]
sp = spm.SentencePieceProcessor(model_file=d + "/spiece.model")
hf = AutoTokenizer.from_pretrained(d)
tok = ttnn_wan_cpp.Tokenizer(d + "/spiece.model")

fixed = [
    "a red ball rolling on grass",
    "A cat playing piano, cinematic lighting, 4k",
    WanPipeline.DEFAULT_NEGATIVE_PROMPT,
    "naïve café — “quotes” 100% ok",
    "The quick brown fox jumps over the lazy dog. " * 20,
    "x",
    "",
    "Ünïcödé text, 日本語のテキスト, и русский язык, العربية",
    "a" * 3000,
    "emoji 🙂 and symbols ©®™ ½ ² ³ ₂ ﬁne ① ㎏",
    "Tom &amp; Jerry &lt;3 &#233; &#x4e2d;",
    "line1\nline2\t\ttab   spaces  ",
    "fullwidth ＡＢＣ１２３，。！ and curly ‘single’ “double”",
]
words = "a the red blue ball cat dog running walking sunset ocean mountain city night camera slowly cinematic 4k detailed photo of with and over under in on".split()
random.seed(0)
for _ in range(400):
    fixed.append(" ".join(random.choice(words) for _ in range(random.randint(1, 60))))
chars = "abcdefghij klmnopqrstuvwxyzABCDEFGHIJ0123456789.,;:!?'\"()-—–…éüñçß中文日本語한국어😀  \t"
for _ in range(300):
    fixed.append("".join(random.choice(chars) for _ in range(random.randint(1, 120))))

bad_clean = bad_enc = bad_t5 = n = 0
for text in fixed:
    n += 1
    ref_clean = prompt_clean(text)
    mine_clean = ttnn_wan_cpp.prompt_clean(text)
    if ref_clean != mine_clean:
        bad_clean += 1
        if bad_clean <= 5:
            print("CLEAN MISMATCH", repr(text[:60]), repr(ref_clean[:60]), repr(mine_clean[:60]))
    ids_ref = sp.encode(ref_clean)
    ids_mine = list(tok.encode(ref_clean))
    if ids_ref != ids_mine:
        bad_enc += 1
        if bad_enc <= 5:
            print("ENCODE MISMATCH", repr(ref_clean[:60]))
    h = hf(ref_clean, padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_attention_mask=True)
    t, m = tok.encode_t5(ref_clean, 512, 1, 0)
    if list(t) != h.input_ids or list(m) != h.attention_mask:
        bad_t5 += 1
        if bad_t5 <= 5:
            print("T5 MISMATCH", repr(ref_clean[:60]))
print(f"texts {n}: prompt_clean mismatches {bad_clean}, sentencepiece-id mismatches {bad_enc}, T5 wrapper mismatches {bad_t5}")
sys.exit(1 if (bad_enc or bad_t5) else 0)
