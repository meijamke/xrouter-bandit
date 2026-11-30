# -*- coding: utf-8 -*-
"""工单③：prompt → 定长特征向量（hashed char n-gram + 长度/结构），prompt 原文不落盘。

- ``featurize`` 是 LinUCB 的上下文特征：定长、确定性、L2 归一；
- ``structure_features`` 是 5 维长度/结构标量（可选，工单⑤⑥ 可拼进上下文）；
- 哈希用 FNV-1a（确定性，不依赖 Python ``hash()`` 的进程盐）。
"""
from __future__ import annotations

import numpy as np

_FNV_OFFSET = 0x811C9DC5
_FNV_PRIME = 0x01000193


def fnv1a(text: str) -> int:
    """FNV-1a 32 位哈希，逐 UTF-8 字节，确定性。"""
    h = _FNV_OFFSET
    for b in (text or "").encode("utf-8"):
        h = ((h ^ b) * _FNV_PRIME) & 0xFFFFFFFF
    return h


def char_ngrams(text: str, n: int) -> list:
    """按码点取 char n-gram；整串不足 n 码点时整串一个 gram。"""
    chars = list(text)
    if len(chars) < n:
        return [text] if text else []
    return ["".join(chars[i:i + n]) for i in range(len(chars) - n + 1)]


def _normalize(text: str) -> str:
    return " ".join((text or "").lower().split())


def featurize(prompt: str, *, dim: int = 4096, ngram: int = 3) -> np.ndarray:
    """hashed char n-gram 桶计数 → L2 归一，定长 ``dim``。空/纯空白 → 零向量。"""
    if dim <= 0 or ngram <= 0:
        raise ValueError("dim 与 ngram 必须 > 0")
    counts = np.zeros(dim, dtype=float)
    for g in char_ngrams(_normalize(prompt), ngram):
        counts[fnv1a(g) % dim] += 1.0
    norm = float(np.linalg.norm(counts))
    if norm > 0:
        counts = counts / norm
    return counts


def structure_features(prompt: str) -> list:
    """长度/结构标量（固定 5 维），供工单⑤⑥ 拼接进上下文；不落盘原文本。"""
    s = prompt or ""
    n_chars = len(s)
    n_words = len(s.split())
    return [
        min(n_chars, 4000) / 4000.0,
        min(n_words, 800) / 800.0,
        min(s.count("\n"), 20) / 20.0,
        min(s.count("?"), 20) / 20.0,
        1.0 if ("```" in s or "def " in s or "import " in s) else 0.0,
    ]