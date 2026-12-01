import os

# Ensure telemetry is disabled for fast, quiet execution
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"

from deepeval.models import GeminiModel


class GeminiFlashJudge(GeminiModel):
    """DeepEval judge model wrapper for Google Gemini Flash."""

    def __init__(self, model: str = "gemini-3.6-flash", **kwargs):
        # Prefer GEMINI_API_KEY if GOOGLE_API_KEY is not set
        api_key = kwargs.pop("api_key", None) or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        super().__init__(model=model, api_key=api_key, **kwargs)


def get_gemini_judge(model_name: str = "gemini-3.6-flash") -> GeminiFlashJudge:
    return GeminiFlashJudge(model=model_name)
