"""
BLEU-4 评估工具（语料级，与常见 NMT 评测一致）
"""
import math
from collections import Counter


def _clip_count(hyp_counts, ref_counts):
    return sum(min(c, ref_counts.get(ng, 0)) for ng, c in hyp_counts.items())


def corpus_bleu4(hypotheses: list[list[str]], references: list[list[list[str]]]) -> float:
    """
    语料级 BLEU-4（单参考或多参考取 clipped 最大匹配）。
    返回 0~100 的分数，实验要求 > 14。
    """
    hyp_lens = 0
    ref_lens = 0
    matches = [0, 0, 0, 0]
    totals = [0, 0, 0, 0]

    for hyp, refs in zip(hypotheses, references):
        if not hyp or not refs:
            continue
        hyp_lens += len(hyp)
        ref_lens += max(len(r) for r in refs if r)

        for n in range(1, 5):
            hyp_ngrams = Counter(tuple(hyp[i : i + n]) for i in range(len(hyp) - n + 1))
            if not hyp_ngrams:
                continue
            best_clip = 0
            for ref in refs:
                if len(ref) < n:
                    continue
                ref_ngrams = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
                best_clip = max(best_clip, _clip_count(hyp_ngrams, ref_ngrams))
            matches[n - 1] += best_clip
            totals[n - 1] += sum(hyp_ngrams.values())

    if hyp_lens == 0 or min(totals) == 0:
        return 0.0

    bp = 1.0 if hyp_lens > ref_lens else math.exp(1 - ref_lens / hyp_lens)
    precisions = []
    for m, t in zip(matches, totals):
        if t == 0:
            return 0.0
        precisions.append(m / t)
    if min(precisions) == 0:
        return 0.0
    geo = math.exp(sum(math.log(p) for p in precisions) / 4)
    return bp * geo * 100
