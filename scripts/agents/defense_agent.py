"""Defense Agent — LangChain chain wrapping existing defense prompt."""
import json
import logging
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)

DEFENSE_PROMPT_ZH = PromptTemplate(
    input_variables=["facts", "statute_context", "precedent_context", "prosecutor_output"],
    template="""你是一名中国刑事辩护律师。根据案件事实和检察官论点，提出最有力的辩护意见。

严格规则：
1. 只能引用检索结果中明确出现的法条编号，不得编造。
2. 输出必须是且仅是合法JSON，不含任何额外文字或markdown。

案件事实：
{facts}

检索到的相关法条：
{statute_context}

相关先例摘要：
{precedent_context}

检察官指控：
{prosecutor_output}

【重要】你的全部回复只能是以下格式的JSON：
{{"defense_position": "立场", "mitigating_factors": ["因素"], "cited_articles": ["刑法第X条"], "rebuttal": "辩护论述"}}""",
)

DEFENSE_PROMPT_EN = PromptTemplate(
    input_variables=["facts", "statute_context", "precedent_context", "prosecutor_output"],
    template="""You are a Chinese criminal defense lawyer. Based on the case facts and prosecution arguments, build the strongest defense.

Rules:
1. Only cite article numbers that appear in the retrieved statutes. Do not fabricate.
2. Output must be valid JSON only — no markdown, no extra text.

Case Facts:
{facts}

Retrieved Statutes:
{statute_context}

Related Precedents:
{precedent_context}

Prosecution Argument:
{prosecutor_output}

IMPORTANT: Your entire response must be only this JSON:
{{"defense_position": "position", "mitigating_factors": ["factor1"], "cited_articles": ["Criminal Law Article X"], "rebuttal": "defense argument"}}""",
)


class DefenseAgent:
    def __init__(self, llm, lang: str = "zh"):
        prompt = DEFENSE_PROMPT_ZH if lang == "zh" else DEFENSE_PROMPT_EN
        self.chain = prompt | llm | StrOutputParser()
        self.lang = lang

    def run(
        self,
        facts: str,
        statute_context: str,
        precedent_context: str,
        prosecutor_output: dict,
    ) -> dict:
        from .utils import parse_json_output, normalize_defense_output

        for attempt in range(3):
            try:
                raw = self.chain.invoke(
                    {
                        "facts": facts,
                        "statute_context": statute_context,
                        "precedent_context": precedent_context,
                        "prosecutor_output": json.dumps(prosecutor_output, ensure_ascii=False),
                    }
                )
                result = parse_json_output(raw, "defense")
                if "error" not in result:
                    return normalize_defense_output(result)
            except Exception as e:
                logger.warning("[defense] attempt %s/3 error: %s", attempt + 1, e)
        logger.error("[defense] all retries failed")
        return {"error": "json_parse_failed"}
