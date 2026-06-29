"""Legal AI Courtroom Agents — LangChain-based."""
from .base_llm import DeepSeekLLM
from .prosecutor_agent import ProsecutorAgent
from .defense_agent import DefenseAgent
from .judge_agent import JudgeAgent
from .utils import detect_language, format_result, parse_json_output

__all__ = [
    "DeepSeekLLM",
    "ProsecutorAgent",
    "DefenseAgent",
    "JudgeAgent",
    "detect_language",
    "format_result",
    "parse_json_output",
]
