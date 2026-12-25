# -*- coding: utf-8 -*-
"""WO-0: logprobs 形状转换的单测（纯离线，不调模型）。"""
from types import SimpleNamespace

from bench.logprobs import logprobs_to_list


def test_none():
    assert logprobs_to_list(None) is None
    assert logprobs_to_list(SimpleNamespace(content=None)) is None


def test_sdk_object_shape():
    lp = SimpleNamespace(content=[
        SimpleNamespace(token="A", logprob=-0.5, top_logprobs=[
            SimpleNamespace(token="A", logprob=-0.5),
            SimpleNamespace(token="B", logprob=-1.5),
        ]),
        SimpleNamespace(token="B", logprob=-0.1, top_logprobs=[]),
    ])
    out = logprobs_to_list(lp)
    assert len(out) == 2
    assert out[0]["token"] == "A"
    assert out[0]["logprob"] == -0.5
    assert [t["token"] for t in out[0]["top_logprobs"]] == ["A", "B"]
    assert out[1]["top_logprobs"] == []


def test_dict_shape():
    lp = {"content": [{"token": "X", "logprob": -2.0,
                       "top_logprobs": [{"token": "X", "logprob": -2.0}]}]}
    out = logprobs_to_list(lp)
    assert out[0] == {"token": "X", "logprob": -2.0,
                      "top_logprobs": [{"token": "X", "logprob": -2.0}]}


def test_run_once_requests_logprobs_only_when_wanted():
    """run_once 只在 want_logprobs=True 时传 logprobs/top_logprobs，并返回 logprobs 列表。"""
    import os
    import sys
    from pathlib import Path

    old = os.getcwd()
    try:
        bench_dir = str(Path(__file__).resolve().parent.parent / "bench")
        if bench_dir not in sys.path:
            sys.path.insert(0, bench_dir)
        import eval_collect as ec
    finally:
        os.chdir(old)

    calls = []

    class Completions:
        def create(self, **kw):
            calls.append(kw)
            lp = SimpleNamespace(content=[SimpleNamespace(
                token="A", logprob=-0.5,
                top_logprobs=[SimpleNamespace(token="A", logprob=-0.5)])])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="A"), logprobs=lp)],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))

    out = ec.run_once(client, "m", "q", 5, want_logprobs=True)
    assert out.logprobs is not None and out.logprobs[0]["token"] == "A"
    assert calls[-1].get("logprobs") is True and calls[-1].get("top_logprobs") == 5

    out2 = ec.run_once(client, "m", "q", 5, want_logprobs=False)
    assert out2.logprobs is None
    assert "logprobs" not in calls[-1] and "top_logprobs" not in calls[-1]


def test_run_once_truncated_and_reasoning_fields():
    """finish_reason=length 且 content 空 → truncated=True；reasoning_content 被取出；max_tokens 生效。"""
    import os
    import sys
    from pathlib import Path

    old = os.getcwd()
    try:
        bench_dir = str(Path(__file__).resolve().parent.parent / "bench")
        if bench_dir not in sys.path:
            sys.path.insert(0, bench_dir)
        import eval_collect as ec
    finally:
        os.chdir(old)

    calls = []

    class Completions:
        def create(self, **kw):
            calls.append(kw)
            msg = SimpleNamespace(content="", model_extra={"reasoning_content": "思考了很久..."})
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason="length", logprobs=None)],
                usage=SimpleNamespace(prompt_tokens=2, completion_tokens=16384))

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    r = ec.run_once(client, "m", "q", 5, max_tokens=16384)
    assert r.truncated is True
    assert r.finish_reason == "length"
    assert r.reasoning_content == "思考了很久..."
    assert calls[-1].get("max_tokens") == 16384

    class Completions2:
        def create(self, **kw):
            msg = SimpleNamespace(content="ok", model_extra={})
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason="stop", logprobs=None)],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))

    r2 = ec.run_once(SimpleNamespace(chat=SimpleNamespace(completions=Completions2())),
                     "m", "q", 5)
    assert r2.truncated is False and r2.finish_reason == "stop"


def test_trim_reasoning():
    import os
    import sys
    from pathlib import Path

    old = os.getcwd()
    try:
        bench_dir = str(Path(__file__).resolve().parent.parent / "bench")
        if bench_dir not in sys.path:
            sys.path.insert(0, bench_dir)
        import eval_collect as ec
    finally:
        os.chdir(old)

    assert ec.trim_reasoning(None) is None
    assert ec.trim_reasoning("abc") == "abc"
    big = "x" * 10000
    t = ec.trim_reasoning(big)
    assert len(t) < 5000 and "snip" in t

    # 截断行不得调 evaluator；超时也不得调
    ok = ec.RunResult("x", 0.1, False, 1, 1, None, "stop", None, False)
    tr = ec.RunResult("", 0.1, False, 1, 16384, None, "length", "thinking", True)
    to = ec.RunResult("err", 0.1, True, 0, 0)
    assert ec.should_evaluate(ok) is True
    assert ec.should_evaluate(tr) is False
    assert ec.should_evaluate(to) is False
