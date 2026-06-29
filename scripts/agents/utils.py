"""Shared utilities: JSON parsing, key normalization, language detection."""
import re
import json
import logging

logger = logging.getLogger(__name__)


def detect_language(text: str) -> str:
    """Detect Chinese vs English. Uses character ratio — no external dependency."""
    if not text or not text.strip():
        return "zh"
    chinese_chars = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    return "zh" if chinese_chars > len(text) * 0.1 else "en"


def extract_article_ids(text: str) -> list[str]:
    """Extract legal article IDs from free text in Chinese/English forms."""
    if not text:
        return []

    found = []
    # Chinese formats: 刑法第264条
    for m in re.findall(r"刑法第\d+条", str(text)):
        found.append(m)

    # English formats: Criminal Law Article 264 / Article 264
    for m in re.findall(r"(?:Criminal\s+Law\s+)?Article\s+\d+", str(text), flags=re.IGNORECASE):
        num = re.findall(r"\d+", m)
        if num:
            found.append(f"刑法第{num[0]}条")

    # Deduplicate while preserving order
    seen = set()
    out = []
    for a in found:
        if a not in seen:
            seen.add(a)
            out.append(a)
    return out


def normalize_defense_output(result: dict) -> dict:
    """Normalize defense outputs into structured statute IDs for downstream fairness/analysis."""
    if not isinstance(result, dict):
        return result

    defense_ids = []

    for factor in result.get("mitigating_factors", []) or []:
        defense_ids.extend(extract_article_ids(str(factor)))

    for art in result.get("cited_articles", []) or []:
        defense_ids.extend(extract_article_ids(str(art)))

    for art in result.get("supporting_articles", []) or []:
        defense_ids.extend(extract_article_ids(str(art)))

    defense_ids.extend(extract_article_ids(str(result.get("rebuttal", ""))))

    seen = set()
    normalized = []
    for a in defense_ids:
        if a not in seen:
            seen.add(a)
            normalized.append(a)

    result["cited_articles"] = normalized
    result["supporting_articles"] = normalized
    return result


def parse_json_output(raw: str, agent_name: str) -> dict:
    """Robust JSON extraction — handles markdown, truncation, nested objects."""
    cleaned = re.sub(r"```json\s*|```\s*", "", raw).strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"^.*?</think>", "", cleaned, flags=re.DOTALL).strip()

    try:
        return _normalize_keys(json.loads(cleaned))
    except json.JSONDecodeError:
        pass

    best = None
    depth, start = 0, -1
    for i, ch in enumerate(cleaned):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start != -1:
                try:
                    best = _normalize_keys(json.loads(cleaned[start : i + 1]))
                except json.JSONDecodeError:
                    pass

    if best is not None:
        return best

    try:
        fixed = cleaned
        if cleaned.count('"') % 2 == 1:
            fixed += '"'
        fixed += "]" * max(0, cleaned.count("[") - cleaned.count("]"))
        fixed += "}" * max(0, cleaned.count("{") - cleaned.count("}"))
        return _normalize_keys(json.loads(fixed))
    except Exception:
        pass

    logger.warning("[%s] JSON parse failed: %s", agent_name, raw[:200])
    return {"error": "json_parse_failed"}


def _normalize_keys(result: dict) -> dict:
    """Normalize variant JSON keys to expected format."""
    if "charge" in result and "charges" not in result:
        result["charges"] = result.pop("charge")
    if "accusation" in result and "charges" not in result:
        result["charges"] = result.pop("accusation")
    if "accusations" in result and "charges" not in result:
        result["charges"] = result.pop("accusations")
    if "charges" in result and isinstance(result["charges"], list):
        result["charges"] = [
            item.get("article", str(item)) if isinstance(item, dict) else item
            for item in result["charges"]
        ]
    if "article" in result and "cited_articles" not in result:
        result["cited_articles"] = result.pop("article")
    if "articles" in result and "cited_articles" not in result:
        result["cited_articles"] = result.pop("articles")
    if "laws" in result and "cited_articles" not in result:
        result["cited_articles"] = result.pop("laws")
    if "verdict" in result and "final_charges" not in result:
        result["final_charges"] = result.pop("verdict")
    return result


def format_result(
    prosecutor: dict, defense: dict, judge: dict, lang: str
) -> str:
    """Format full courtroom result as readable text."""
    charges = judge.get("final_charges", judge.get("charges", []))
    articles = judge.get("cited_articles", [])
    reasoning = judge.get("reasoning", "")
    confidence = judge.get("confidence", 0.0)

    if lang == "en":
        return f"""
╔══════════════════════════════════════════════════════╗
║              COURT VERDICT                           ║
╚══════════════════════════════════════════════════════╝

PROSECUTION:
  Charges       : {', '.join(prosecutor.get('charges', []))}
  Articles      : {', '.join(prosecutor.get('supporting_articles', []))}
  Argument      : {prosecutor.get('argument', 'N/A')}

DEFENSE:
  Position      : {defense.get('defense_position', 'N/A')}
  Mitigating    : {', '.join(str(f) for f in defense.get('mitigating_factors', []))}
  Rebuttal      : {defense.get('rebuttal', 'N/A')}

VERDICT:
  ► Charges     : {', '.join(str(c) for c in charges)}
  ► Articles    : {', '.join(str(a) for a in articles)}
  ► Reasoning   : {reasoning}
  ► Confidence  : {float(confidence):.0%}
"""
    else:
        return f"""
╔══════════════════════════════════════════════════════╗
║                  法院裁判结果                        ║
╚══════════════════════════════════════════════════════╝

【检察官指控】
  罪　　名：{', '.join(str(c) for c in prosecutor.get('charges', []))}
  引用法条：{', '.join(prosecutor.get('supporting_articles', []))}
  指控论述：{prosecutor.get('argument', '暂无')}

【辩护意见】
  辩护立场：{defense.get('defense_position', '暂无')}
  量刑情节：{', '.join(str(f) for f in defense.get('mitigating_factors', []))}
  辩护论述：{defense.get('rebuttal', '暂无')}

【法官裁判】
  ► 认定罪名：{', '.join(str(c) for c in charges)}
  ► 引用法条：{', '.join(str(a) for a in articles)}
  ► 裁判理由：{reasoning}
  ► 置　信　度：{float(confidence):.0%}
"""
