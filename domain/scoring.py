"""
领域层检索与打分纯函数。零 IO。

关键词检索免分词库：候选集由 FTS5 trigram（或 LIKE 降级）给出，
term 抽取是确定性的中文连续串 + ASCII 词切分。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .models import Memory

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[a-zA-Z0-9_]+")


def extract_terms(text: str) -> list[str]:
    """把文本切成检索 term：连续中文串与 ASCII 词。

    中文串按 12 字符切片（子串匹配交给 trigram/LIKE），
    避免超长 phrase 与检索窗口错配。
    """
    terms: list[str] = []
    for raw in _TOKEN_RE.findall(text or ""):
        if re.fullmatch(r"[\u4e00-\u9fff]+", raw):
            terms.extend(raw[i : i + 12] for i in range(0, len(raw), 12))
        else:
            terms.append(raw)
    return [t for t in terms if t]


def fts_terms(query: str, max_terms: int = 6) -> list[str]:
    """FTS 检索 term：≥3 字的 term 展开为 3-gram 滑窗（免分词库的轻量方案）。

    trigram 分词器按 3 字窗口建索引，整句 phrase 难以命中；
    展开成 3-gram OR 查询后，任一 gram 命中即可召回。长串步长取 2 控制数量。
    """
    out: list[str] = []
    for raw in _TOKEN_RE.findall(query or ""):
        if len(raw) < 3:
            continue
        if len(raw) == 3:
            out.append(raw)
        else:
            grams = [raw[i : i + 3] for i in range(len(raw) - 2)]
            if len(grams) > 6:
                grams = grams[::2]
            for g in grams:
                if g not in out:
                    out.append(g)
        if len(out) >= max_terms:
            break
    return out[:max_terms]


def fts_match_clause(query: str, max_terms: int = 6) -> str:
    """为 FTS5 trigram 构造 OR 短语查询；过短 term 由调用方 LIKE 兜底。"""
    return " OR ".join(
        '"' + t.replace('"', '""') + '"' for t in fts_terms(query, max_terms)
    )


def short_terms(query: str) -> list[str]:
    """短于 3 字符、超出 trigram 窗口的 term，供 LIKE 兜底。"""
    return [t for t in extract_terms(query) if 0 < len(t) < 3]


def kw_overlap(terms: list[str], content: str) -> float:
    """query term 命中记忆内容比例（0~1，ASCII 大小写不敏感）。"""
    if not terms:
        return 0.0
    content_cf = (content or "").casefold()
    hit = sum(1 for t in terms if t and t.casefold() in content_cf)
    return hit / len(terms)


def recency_factor(now: float, created_at: float, half_life_hours: float,
                   floor: float = 0.1) -> float:
    """exp(-Δt/half_life)，下限 floor（旧记忆权重保底趋近该值）。"""
    half = max(1.0, float(half_life_hours)) * 3600.0
    delta = max(0.0, now - created_at)
    return max(floor, math.exp(-(delta / half) * math.log(2)))


@dataclass
class RecallCandidate:
    """融合排序的候选：策略命中的记忆 + 各策略原始得分。"""

    memory: Memory
    kw_score: float = 0.0
    emb_score: float = 0.0
    graph_score: float = 0.0
    adapter_score: float = 0.0


def fuse_candidates(
    candidates: dict[str, RecallCandidate],
    weights: dict[str, float],
    now: float,
    half_life_hours: float,
    threshold: float,
    limit: int = 5,
) -> list[RecallCandidate]:
    """加权融合 + recency/strength 乘性因子 + 阈值过滤 + 截断。

    权重自动归一化：仅统计启用策略的有效权重，防止配置和为 0 时全零。
    """
    if not candidates:
        return []
    weights_in = {
        "kw": float(weights.get("kw", 0.0)),
        "emb": float(weights.get("emb", 0.0)),
        "graph": float(weights.get("graph", 0.0)),
    }
    # 策略只要被任意候选命中就参与归一化（未命中的策略权重置 0）
    active_w = {
        key: w if any(getattr(c, f"{key}_score") > 0.0 for c in candidates.values()) else 0.0
        for key, w in weights_in.items()
    }
    total = sum(active_w.values())
    if total <= 0.0:
        total = 1.0
    kw_w, emb_w, graph_w = (active_w["kw"] / total, active_w["emb"] / total,
                            active_w["graph"] / total)

    scored: list[RecallCandidate] = []
    for cand in candidates.values():
        base = (kw_w * cand.kw_score + emb_w * cand.emb_score +
                graph_w * cand.graph_score)
        raw_strength = getattr(cand.memory, "strength", None)
        try:
            strength = 1.0 if raw_strength is None else float(raw_strength)
        except (TypeError, ValueError):
            strength = 1.0
        strength = max(0.05, min(1.0, strength))
        score = base * recency_factor(now, cand.memory.created_at, half_life_hours) * strength
        if score >= threshold:
            cand.adapter_score = score
            scored.append(cand)
    scored.sort(key=lambda c: c.adapter_score, reverse=True)
    return scored[: max(0, limit)]


def find_mentioned_elements(
    query: str,
    element_names: list[tuple[str, str]],
) -> list[str]:
    """从 query 中找被提到的 element id。

    匹配规则：元素名作为子串出现在 query 中；或名称 ≥3 字时，
    名称的前两个 2-gram 窗口都在 query 中出现（名称被半简称时仍命中）。
    """
    q = query or ""
    q_compact = q.replace(" ", "")
    hits: list[str] = []
    for elem_id, name in element_names:
        n = (name or "").strip()
        if not n or len(n) < 2:
            continue
        n_compact = n.replace(" ", "")
        if n_compact in q_compact:
            hits.append(elem_id)
            continue
        if len(n_compact) >= 3 and all(
            n_compact[i : i + 2] in q_compact for i in range(2)
        ):
            hits.append(elem_id)
    return hits


__all__ = [
    "RecallCandidate",
    "extract_terms",
    "find_mentioned_elements",
    "fts_match_clause",
    "fts_terms",
    "fuse_candidates",
    "kw_overlap",
    "recency_factor",
    "short_terms",
]
