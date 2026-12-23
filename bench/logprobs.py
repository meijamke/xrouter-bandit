# -*- coding: utf-8 -*-
"""WO-0: 把 OpenAI-compatible chat completion 的 ``logprobs`` 结构转成可 JSON 化的列表。

MLX 27B（OpenAI 兼容接口）在请求带 ``logprobs=True, top_logprobs=5`` 时返回
``choices[0].logprobs.content``：每个 token 一条 ``{token, logprob, top_logprobs:[...]}``。
这个模块只做形状转换，不做任何模型调用。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def logprobs_to_list(lp: Any) -> Optional[List[Dict[str, Any]]]:
    """把 SDK 的 ``Choice.logprobs`` 对象（或等价 dict）转成 JSON 可序列化列表。

    - 无 logprobs（None / 无 content）→ 返回 None
    - 每项：{"token": str|None, "logprob": float,
             "top_logprobs": [{"token": str|None, "logprob": float}, ...]}
    """
    if lp is None:
        return None
    content = _get(lp, "content", None)
    if content is None:
        return None
    out: List[Dict[str, Any]] = []
    for t in content:
        top = _get(t, "top_logprobs", None) or []
        out.append({
            "token": _get(t, "token", None),
            "logprob": float(_get(t, "logprob", 0.0)),
            "top_logprobs": [
                {"token": _get(a, "token", None), "logprob": float(_get(a, "logprob", 0.0))}
                for a in top
            ],
        })
    return out
