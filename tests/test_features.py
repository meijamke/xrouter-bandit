# -*- coding: utf-8 -*-
"""工单③ 单测。"""
import numpy as np
import pytest

from features import char_ngrams, featurize, fnv1a, structure_features


def test_deterministic():
    assert np.array_equal(featurize("hello world", dim=64), featurize("hello world", dim=64))


def test_empty_and_short_no_error():
    for s in ["", "   ", "a", "你好", "x" * 5]:
        v = featurize(s, dim=64)
        assert v.shape == (64,)
        assert np.all(np.isfinite(v))


def test_empty_is_zero_vector():
    assert np.allclose(featurize("", dim=64), 0.0)
    assert np.allclose(featurize("   ", dim=64), 0.0)


def test_nonempty_l2_normalized():
    assert np.linalg.norm(featurize("hello world", dim=64)) == pytest.approx(1.0, abs=1e-6)


def test_char_ngrams():
    assert char_ngrams("abc", 2) == ["ab", "bc"]
    assert char_ngrams("ab", 3) == ["ab"]
    assert char_ngrams("", 3) == []


def test_fn_v1a_stable_and_int():
    assert fnv1a("abc") == fnv1a("abc")
    assert isinstance(fnv1a("abc"), int)


def test_structure_features_fixed_len():
    v = structure_features("def foo():\n    return 1")
    assert len(v) == 5
    assert all(isinstance(x, float) for x in v)


def test_prompt_not_retained():
    # 返回的是纯数值向量，不含 prompt 文本
    v = featurize("secret prompt text", dim=32)
    assert v.dtype == np.float64
    assert "secret" not in str(v)