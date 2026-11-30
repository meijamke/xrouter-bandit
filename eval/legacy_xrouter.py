# -*- coding: utf-8 -*-
"""旧 XRouter 启发式分类器的自包含重实现（供「旧 XRouter 无 bandit」对拍基线使用）。

语义与冻结基线 ``xrouter/device_llm_router.py`` 的 ``classify_heuristic`` 一致；
冻结基线（MiniPC PR#11 移植）不随本仓库发布，故在此保留一份自包含实现。
"""
from __future__ import annotations

import re
from typing import Dict, List

REASONING_KEYWORDS = [
    "prove", "proof", "theorem", "lemma", "corollary", "axiom",
    "formal verification", "formal proof", "mathematical proof",
    "by induction", "induction hypothesis", "qed",
    "contrapositive", "bijection", "isomorphism",
    "differential equation", "eigenvalue", "tensor calculus",
    "fourier transform", "laplace transform",
    "np-complete", "np-hard", "sat solver", "model checking",
]
RESEARCH_KEYWORDS = [
    "quantum entanglement", "quantum cryptography", "quantum computing",
    "bell's inequality", "epr paradox", "wave function collapse",
    "qubit", "decoherence",
    "genomics", "proteomics", "pharmacokinetics", "pharmacodynamics",
    "pathophysiology", "epidemiology", "clinical trial", "meta-analysis",
    "neurological", "etiology", "comorbidity",
    "jurisprudence", "constitutional law", "case precedent",
    "litigation", "habeas corpus", "estoppel",
    "derivative pricing", "black-scholes", "monte carlo simulation",
    "stochastic process", "martingale",
    "transformer architecture", "attention mechanism", "rlhf",
    "systematic review", "literature review", "survey paper",
]
COMPLEX_KEYWORDS = [
    "analyze all", "analyze multiple", "across all files",
    "end-to-end", "architecture design", "root cause analysis",
    "multi-step plan", "step by step plan", "step by step", "step-by-step",
    "compare and contrast", "trade-off analysis",
    "long document", "entire codebase",
]
MEDIUM_KEYWORDS = [
    "write a script", "write a function", "generate code", "implement",
    "refactor", "optimize", "rewrite", "debug", "fix this bug",
    "how does", "how do i",
    "summarize", "translate", "convert", "parse", "extract",
]

_WHITESPACE_RE = re.compile(r"\s+")

TOKENS_MEDIUM = 80
TOKENS_COMPLEX = 400
TOKENS_RESEARCH = 1200
USER_TURNS_MEDIUM = 2
USER_TURNS_COMPLEX = 6
QUESTIONS_COMPLEX = 3


def _has_keyword(text: str, keywords: List[str]) -> bool:
    return any(k in text for k in keywords)


def classify_heuristic(messages: List[Dict[str, str]]) -> str:
    """免模型分类器（与冻结 XRouter 的启发式一致：词数 + 轮次 + 问号 + 关键词）。"""
    view = []
    for m in messages or []:
        role = (m.get("role") or "user").lower()
        content = str(m.get("content") or "").strip()
        if role == "system" or not content:
            continue
        view.append({"role": role, "content": content})
    text = " ".join(m["content"] for m in view).lower()
    stripped = text.strip()
    token_count = len(_WHITESPACE_RE.split(stripped)) if stripped else 0
    user_turns = sum(1 for m in view if m["role"] == "user")
    question_count = text.count("?") + text.count("？")
    if _has_keyword(text, REASONING_KEYWORDS):
        return "REASONING"
    if _has_keyword(text, RESEARCH_KEYWORDS) or token_count > TOKENS_RESEARCH:
        return "RESEARCH"
    if (_has_keyword(text, COMPLEX_KEYWORDS) or token_count > TOKENS_COMPLEX
            or user_turns > USER_TURNS_COMPLEX or question_count > QUESTIONS_COMPLEX):
        return "COMPLEX"
    if (_has_keyword(text, MEDIUM_KEYWORDS) or token_count > TOKENS_MEDIUM
            or user_turns > USER_TURNS_MEDIUM):
        return "MEDIUM"
    return "SIMPLE"


def classify_prompt(prompt: str) -> str:
    return classify_heuristic([{"role": "user", "content": prompt}])