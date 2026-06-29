"""Prosecutor Agent — LangChain chain wrapping existing prosecutor prompt."""
import json
import logging
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)

PROSECUTOR_PROMPT_ZH = PromptTemplate(
    input_variables=["facts", "statute_context", "precedent_context"],
    template="""你是一名中国刑事检察官。根据以下案件事实和法律检索结果，构建最有力的指控论点。

严格规则：
1. 只能引用检索结果中明确出现的法条编号，不得编造。
2. 输出必须是且仅是合法JSON，不含任何额外文字或markdown。

案件事实：
{facts}

检索到的相关法条：
{statute_context}

相关先例摘要：
{precedent_context}

【重要】你的全部回复只能是以下格式的JSON：
{{"charges": ["罪名"], "supporting_articles": ["刑法第X条"], "argument": "论述"}}""",
)

PROSECUTOR_PROMPT_EN = PromptTemplate(
    input_variables=["facts", "statute_context", "precedent_context"],
    template="""You are a Chinese criminal prosecutor. Based on the case facts and retrieved legal materials, build the strongest prosecution argument.

Rules:
1. Only cite article numbers that appear in the retrieved statutes. Do not fabricate.
2. Output must be valid JSON only — no markdown, no extra text.

Case Facts:
{facts}

Retrieved Statutes:
{statute_context}

Related Precedents:
{precedent_context}

IMPORTANT: Your entire response must be only this JSON:
{{"charges": ["charge name"], "supporting_articles": ["Criminal Law Article X"], "argument": "prosecution argument"}}""",
)


class ProsecutorAgent:
    def __init__(self, llm, lang: str = "zh"):
        prompt = PROSECUTOR_PROMPT_ZH if lang == "zh" else PROSECUTOR_PROMPT_EN
        self.chain = prompt | llm | StrOutputParser()
        self.lang = lang

    def run(
        self,
        facts: str,
        statute_context: str,
        precedent_context: str,
    ) -> dict:
        from .utils import parse_json_output

        for attempt in range(3):
            try:
                raw = self.chain.invoke(
                    {
                        "facts": facts,
                        "statute_context": statute_context,
                        "precedent_context": precedent_context,
                    }
                )
                result = parse_json_output(raw, "prosecutor")
                if "error" not in result:
                    return result
            except Exception as e:
                logger.warning("[prosecutor] attempt %s/3 error: %s", attempt + 1, e)
        logger.error("[prosecutor] all retries failed")
        return {"error": "json_parse_failed"}
