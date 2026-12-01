# eval/judges/__init__.py
from eval.judges.gemini_judge import GeminiFlashJudge, get_gemini_judge

__all__ = ["GeminiFlashJudge", "get_gemini_judge"]
