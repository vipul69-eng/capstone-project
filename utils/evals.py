# evals.py
from typing import List, Dict, Tuple
from collections import Counter
import re

def _normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def rouge_l(pred: str, ref: str) -> float:
    # Simple LCS-based ROUGE-L approximation
    a = pred.split()
    b = ref.split()
    n, m = len(a), len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n):
        for j in range(m):
            if a[i] == b[j]:
                dp[i+1][j+1] = dp[i][j] + 1
            else:
                dp[i+1][j+1] = max(dp[i][j+1], dp[i+1][j])
    lcs = dp[n][m]
    if n == 0 or m == 0:
        return 0.0
    prec = lcs / n
    rec = lcs / m
    if prec + rec == 0:
        return 0.0
    beta = (rec / (prec + 1e-9))
    f = (1 + beta**2) * prec * rec / (rec**2 + prec + 1e-9)
    return f

def qa_em_f1(pred: str, gold: str) -> Tuple[float, float]:
    p = _normalize(pred)
    g = _normalize(gold)
    em = 1.0 if p == g else 0.0
    p_tokens = p.split()
    g_tokens = g.split()
    common = Counter(p_tokens) & Counter(g_tokens)
    num_same = sum(common.values())
    if len(p_tokens) == 0 or len(g_tokens) == 0:
        return em, 0.0
    prec = num_same / len(p_tokens)
    rec = num_same / len(g_tokens)
    if prec + rec == 0:
        f1 = 0.0
    else:
        f1 = 2 * prec * rec / (prec + rec)
    return em, f1
