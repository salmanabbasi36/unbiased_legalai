"""Judge Agent — LangChain chain wrapping existing judge prompt."""
import json
import logging
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

logger = logging.getLogger(__name__)

JUDGE_PROMPT_ZH = PromptTemplate(
    input_variables=[
        "facts",
        "prosecutor_output",
        "defense_output",
        "statute_context",
        "precedent_context",
    ],
    template="""你是一名中国刑事法院法官。根据案件事实和双方论点，作出完整裁判。

第一步：确定罪名和主要定罪法条。
第二步：仔细阅读案件事实，识别以下量刑情节并引用对应法条：
- 有自首情节（"如实供述""投案自首""自动投案"）→ 必须引用刑法第67条
- 判处缓刑（"缓刑""宣告缓刑"）→ 必须引用刑法第72条、第73条
- 判处罚金 → 必须引用刑法第52条、第53条
- 有立功表现 → 必须引用刑法第68条
- 累犯（有前科）→ 必须引用刑法第65条
- 涉及财物追缴没收 → 必须引用刑法第64条
- 共同犯罪（多名被告）→ 必须引用刑法第25条
- 从犯 → 必须引用刑法第27条
- 犯罪未遂 → 必须引用刑法第23条

规则：
1. cited_articles必须同时包含定罪法条和所有适用的量刑法条。
2. 只引用确实适用于本案的法条，不得遗漏，不得编造。
3. 输出必须是且仅是合法JSON，不含任何额外文字或markdown。
4. 必须明确给出“采纳的辩护观点(accepted_defense_points)”和“驳回的辩护观点(rejected_defense_points)”，且每一项都要包含对应法条依据。
5. confidence必须根据证据充分性给出（0~1），不要固定写同一个值。

案件事实：
{facts}

检察官论点：{prosecutor_output}
辩护意见：{defense_output}

检索到的相关法条：
{statute_context}

相关先例摘要：
{precedent_context}

【重要】你的全部回复只能是以下格式的JSON：
{{"final_charges": ["罪名"], "cited_articles": ["刑法第X条"], "accepted_defense_points": [{{"point": "...", "legal_basis": "刑法第X条"}}], "rejected_defense_points": [{{"point": "...", "legal_basis": "刑法第X条"}}], "reasoning": "裁判理由", "confidence": 0.0}}""",
)

JUDGE_PROMPT_EN = PromptTemplate(
    input_variables=[
        "facts",
        "prosecutor_output",
        "defense_output",
        "statute_context",
        "precedent_context",
    ],
    template="""You are a Chinese criminal court judge. Based on the case facts and both parties' arguments, render a complete verdict.

Step 1: Determine the charge and primary conviction article.
Step 2: Identify sentencing circumstances:
- Voluntary surrender/confession → Criminal Law Article 67
- Suspended sentence → Articles 72, 73
- Fine → Articles 52, 53
- Recidivism → Article 65
- Meritorious service → Article 68
- Confiscation → Article 64
- Joint crime → Article 25
- Accomplice → Article 27
- Attempted crime → Article 23

Rules:
1. cited_articles must include both conviction articles and all applicable sentencing articles.
2. Only cite articles that genuinely apply. Do not fabricate.
3. Output must be valid JSON only — no markdown, no extra text.
4. You must include both accepted_defense_points and rejected_defense_points, each item containing a legal_basis article.
5. confidence must be evidence-based (0 to 1), not a fixed repeated value.

Case Facts:
{facts}

Prosecution: {prosecutor_output}
Defense: {defense_output}

Retrieved Statutes:
{statute_context}

Related Precedents:
{precedent_context}

IMPORTANT: Your entire response must be only this JSON:
{{"final_charges": ["charge"], "cited_articles": ["Criminal Law Article X"], "accepted_defense_points": [{{"point": "...", "legal_basis": "Criminal Law Article X"}}], "rejected_defense_points": [{{"point": "...", "legal_basis": "Criminal Law Article X"}}], "reasoning": "verdict reasoning", "confidence": 0.0}}""",
)


def _normalize_article_id(text: str) -> str:
    nums = re.findall(r"\d+", str(text))
    return f"刑法第{nums[0]}条" if nums else ""


def _extract_article_ids_from_text(text: str) -> set[str]:
    ids: set[str] = set()
    s = str(text)
    for m in re.findall(r"刑法第\d+条", s):
        ids.add(m)
    for m in re.findall(r"(?:Criminal\s+Law\s+)?Article\s+\d+", s, flags=re.IGNORECASE):
        norm = _normalize_article_id(m)
        if norm:
            ids.add(norm)
    return ids


def _extract_article_ids_from_list(values) -> set[str]:
    ids: set[str] = set()
    if not isinstance(values, list):
        return ids
    for v in values:
        norm = _normalize_article_id(v)
        if norm:
            ids.add(norm)
        ids.update(_extract_article_ids_from_text(v))
    return ids


def _compute_evidence_based_confidence(
    result: dict,
    prosecutor_output: dict,
    defense_output: dict,
    statute_context: str,
    precedent_context: str,
) -> float:
    """Compute confidence from evidence support instead of using a fixed template value."""
    if not isinstance(result, dict):
        return 0.0

    cited_ids = _extract_article_ids_from_list(result.get("cited_articles", []))
    if not cited_ids:
        return 0.1

    context_ids = _extract_article_ids_from_text(statute_context)
    context_ids.update(_extract_article_ids_from_text(precedent_context))

    pro_ids: set[str] = set()
    pro_ids.update(_extract_article_ids_from_list(prosecutor_output.get("supporting_articles", [])))
    pro_ids.update(_extract_article_ids_from_list(prosecutor_output.get("cited_articles", [])))
    pro_ids.update(_extract_article_ids_from_text(prosecutor_output.get("argument", "")))

    def_ids: set[str] = set()
    def_ids.update(_extract_article_ids_from_list(defense_output.get("supporting_articles", [])))
    def_ids.update(_extract_article_ids_from_list(defense_output.get("cited_articles", [])))
    for f in defense_output.get("mitigating_factors", []) or []:
        def_ids.update(_extract_article_ids_from_text(f))
    def_ids.update(_extract_article_ids_from_text(defense_output.get("rebuttal", "")))

    supported_by_context = len(cited_ids & context_ids) / max(1, len(cited_ids))
    supported_by_parties = len(cited_ids & (pro_ids | def_ids)) / max(1, len(cited_ids))

    accepted = result.get("accepted_defense_points", [])
    rejected = result.get("rejected_defense_points", [])
    has_defense_structure = (
        1.0
        if isinstance(accepted, list) and isinstance(rejected, list) and accepted and rejected
        else 0.0
    )

    legal_basis_count = 0
    defense_items = []
    if isinstance(accepted, list):
        defense_items.extend(accepted)
    if isinstance(rejected, list):
        defense_items.extend(rejected)
    for item in defense_items:
        if isinstance(item, dict) and item.get("legal_basis"):
            legal_basis_count += 1
    legal_basis_quality = legal_basis_count / max(1, len(defense_items))

    reasoning = str(result.get("reasoning", "")).strip()
    reasoning_quality = 1.0 if len(reasoning) >= 30 else 0.0

    score = (
        0.20
        + 0.45 * supported_by_context
        + 0.20 * supported_by_parties
        + 0.10 * has_defense_structure * legal_basis_quality
        + 0.05 * reasoning_quality
    )
    score = max(0.05, min(0.99, score))
    return round(score, 2)


class JudgeAgent:
    def __init__(self, llm, lang: str = "zh"):
        prompt = JUDGE_PROMPT_ZH if lang == "zh" else JUDGE_PROMPT_EN
        self.chain = prompt | llm | StrOutputParser()
        self.lang = lang

    def run(
        self,
        facts: str,
        prosecutor_output: dict,
        defense_output: dict,
        statute_context: str,
        precedent_context: str,
    ) -> dict:
        from .utils import parse_json_output

        for attempt in range(3):
            try:
                raw = self.chain.invoke(
                    {
                        "facts": facts,
                        "prosecutor_output": json.dumps(prosecutor_output, ensure_ascii=False),
                        "defense_output": json.dumps(defense_output, ensure_ascii=False),
                        "statute_context": statute_context,
                        "precedent_context": precedent_context,
                    }
                )
                result = parse_json_output(raw, "judge")
                if "error" not in result:
                    result["confidence"] = _compute_evidence_based_confidence(
                        result,
                        prosecutor_output,
                        defense_output,
                        statute_context,
                        precedent_context,
                    )
                    return result
            except Exception as e:
                logger.warning("[judge] attempt %s/3 error: %s", attempt + 1, e)
        logger.error("[judge] all retries failed")
        return {"error": "json_parse_failed"}
