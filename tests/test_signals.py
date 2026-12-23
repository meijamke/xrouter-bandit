# -*- coding: utf-8 -*-
"""WO-1: bench/signals.py 纯函数单测（合成 logprobs，无网络）。"""
import math

import pytest

from bench.signals import (
    frac_low_conf, geom_prob, mean_entropy, mean_logprob, mean_margin,
    min_logprob, summarize_logprobs,
)


def _lp():
    return [
        {"token": "A", "logprob": -0.5,
         "top_logprobs": [{"token": "A", "logprob": -0.5},
                          {"token": "B", "logprob": -1.5}]},
        {"token": "B", "logprob": -1.0,
         "top_logprobs": [{"token": "B", "logprob": -1.0},
                          {"token": "C", "logprob": -1.0}]},
    ]


def test_basic_signals():
    lp = _lp()
    assert mean_logprob(lp) == pytest.approx(-0.75)
    assert min_logprob(lp) == pytest.approx(-1.0)
    assert geom_prob(lp) == pytest.approx(math.exp(-0.75))
    assert mean_margin(lp) == pytest.approx(0.5)
    assert frac_low_conf(lp) == 0.0
    assert summarize_logprobs(lp)["n_tokens"] == 2


def test_entropy():
    # first: p=(1,e^-1)/(1+e^-1) ~= (.731,.269); H~=.582; second: (.5,.5); H=.693
    h = mean_entropy(_lp())
    assert h == pytest.approx(0.6375, abs=0.01)


def test_empty_and_missing():
    assert summarize_logprobs([]) is None
    assert summarize_logprobs(None) is None
    assert mean_logprob([]) is None
    assert mean_entropy([]) is None
    # 只有一个 top 候选 -> 边距 0
    one = [{"token": "x", "logprob": -2.0,
            "top_logprobs": [{"token": "x", "logprob": -2.0}]}]
    assert mean_margin(one) == 0.0


def test_low_conf_ratio():
    lp = _lp()
    assert frac_low_conf(lp, thresh=-0.75) == pytest.approx(0.5)
