"""
Shared utility for parsing CAIL criminal label format and legal text tokenization.

Label format: "中华人民共和国刑法||三百四十八"
  - Left of ||  : law name (e.g., 中华人民共和国刑法)
  - Right of || : article number in Chinese (e.g., 三百四十八 = 348)

Usage:
    from parse_labels import parse_labels, labels_to_article_ids, labels_to_article_nums, tokenize_legal, tokenize_legal_batch
"""
from __future__ import annotations

# Chinese number character mapping
_CN_DIGITS = {
    '零': 0, '一': 1, '二': 2, '三': 3, '四': 4,
    '五': 5, '六': 6, '七': 7, '八': 8, '九': 9
}
_CN_UNITS = {'十': 10, '百': 100, '千': 1000}

# Tokenizer: prefer spacy-pkuseg (pip install spacy-pkuseg), then pkuseg, then jieba. Used for BM25 and retrieval.
_legal_seg = None
_tok_fallback = None
# 1) Prefer spacy-pkuseg (same API: pkuseg(model_name=...), .cut(text))
try:
    import spacy_pkuseg
    for _model in ("law", "spacy_ontonotes", "default"):
        try:
            _legal_seg = spacy_pkuseg.pkuseg(model_name=_model)
            _tok_fallback = "spacy_pkuseg"
            break
        except Exception:
            continue
except ImportError:
    pass
# 2) Standalone pkuseg (e.g. pip install pkuseg) with law model
if _legal_seg is None:
    try:
        import pkuseg
        _legal_seg = pkuseg.pkuseg(model_name="law")
        _tok_fallback = "pkuseg"
    except (ImportError, Exception):
        pass
# 3) Jieba fallback
if _legal_seg is None:
    try:
        import jieba
        _tok_fallback = "jieba"
    except ImportError:
        pass


def cn_to_int(cn: str) -> int:
    """Convert Chinese number string to integer. E.g., 三百四十八 -> 348"""
    result, current = 0, 0
    for char in cn:
        if char in _CN_DIGITS:
            current = _CN_DIGITS[char]
        elif char in _CN_UNITS:
            unit = _CN_UNITS[char]
            if current == 0:
                current = 1
            result += current * unit
            current = 0
    result += current
    return result


def parse_labels(labels: list) -> list:
    """
    Parse list of label strings into structured dicts.

    Input:  ["中华人民共和国刑法||三百四十八", "中华人民共和国刑法||六十七"]
    Output: [{"law": "中华人民共和国刑法", "article_cn": "三百四十八", "article_num": 348,
              "article_id": "刑法第348条"},
             {"law": "中华人民共和国刑法", "article_cn": "六十七", "article_num": 67,
              "article_id": "刑法第67条"}]
    """
    parsed = []
    for label in labels:
        if '||' not in label:
            continue
        parts = label.split('||', 1)
        law_name = parts[0].strip()
        article_cn = parts[1].strip()
        try:
            article_num = cn_to_int(article_cn)
        except Exception:
            article_num = -1

        # Short law name for display (刑法, 刑诉法, etc.)
        short_name = (law_name
                     .replace('中华人民共和国', '')
                     .replace('人民共和国', ''))

        parsed.append({
            "law": law_name,
            "short_law": short_name,
            "article_cn": article_cn,
            "article_num": article_num,
            "article_id": f"{short_name}第{article_num}条"
        })
    return parsed


def labels_to_article_ids(labels: list) -> list:
    """Returns list of article_id strings, e.g. ['刑法第348条', '刑法第67条']"""
    return [p["article_id"] for p in parse_labels(labels)]


def labels_to_article_nums(labels: list) -> list:
    """Returns list of (law_name, article_num) tuples for lookup."""
    return [(p["law"], p["article_num"]) for p in parse_labels(labels)]


def tokenize_legal(text: str) -> list:
    """Tokenize Chinese legal text. Uses spacy-pkuseg, pkuseg, or jieba (in that order)."""
    if not text or not str(text).strip():
        return []
    s = str(text).strip()
    if _legal_seg is not None:
        out = _legal_seg.cut(s)
        # spacy_pkuseg can return (word, tag) if postag=True; we need words only
        if out and isinstance(out[0], (list, tuple)):
            return [w.strip() for w, _ in out if w and str(w).strip()]
        return [t.strip() for t in out if t and str(t).strip()]
    if _tok_fallback == "jieba":
        import jieba
        return [t.strip() for t in jieba.lcut(s, HMM=False) if t and t.strip()]
    raise RuntimeError(
        "[FATAL] No tokenizer available. Install spacy-pkuseg (pip install spacy-pkuseg) or pkuseg or jieba."
    )


def tokenize_legal_batch(texts: list) -> list:
    """Tokenize a list of Chinese legal texts. Uses the same segmenter as tokenize_legal."""
    if not texts:
        return []
    return [tokenize_legal(t) for t in texts]
