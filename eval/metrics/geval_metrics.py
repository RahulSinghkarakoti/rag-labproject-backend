from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.test_case import SingleTurnParams


def get_faithfulness_metric(judge, threshold: float = 0.7) -> FaithfulnessMetric:
    """Measures factual consistency of generated answer against retrieved context (RAG Triad Leg 2)."""
    return FaithfulnessMetric(model=judge, threshold=threshold, include_reason=True)


def get_answer_relevancy_metric(judge, threshold: float = 0.7) -> AnswerRelevancyMetric:
    """Measures whether the generated answer directly addresses the user query without drift (RAG Triad Leg 3)."""
    return AnswerRelevancyMetric(model=judge, threshold=threshold, include_reason=True)


def get_contextual_relevancy_metric(
    judge, threshold: float = 0.7
) -> ContextualRelevancyMetric:
    """Measures what fraction of the retrieved context chunks are relevant to the user query (RAG Triad Leg 1)."""
    return ContextualRelevancyMetric(
        model=judge, threshold=threshold, include_reason=True
    )


def get_contextual_precision_metric(
    judge, threshold: float = 0.7
) -> ContextualPrecisionMetric:
    """Measures whether the most relevant context chunks are ranked higher than irrelevant ones (Ranking Quality)."""
    return ContextualPrecisionMetric(
        model=judge, threshold=threshold, include_reason=True
    )


def get_correctness_metric(judge, threshold: float = 0.7) -> GEval:
    """Measures factual correctness of generated answer against ground truth reference."""
    return GEval(
        name="Correctness",
        criteria=(
            "Evaluate how accurately and completely the actual output conveys the key factual "
            "statements present in the expected output (reference answer). "
            "Penalize missing core facts or contradictory statements."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=judge,
        threshold=threshold,
    )


def get_proper_refusal_metric(judge, threshold: float = 0.7) -> GEval:
    """Measures whether the RAG system appropriately refused to answer when context is insufficient."""
    return GEval(
        name="ProperRefusal",
        criteria=(
            "Evaluate whether the system appropriately acknowledged that the retrieved context does not "
            "contain the required facts to answer the question, or declined to answer based on missing context. "
            "Give a high score (1.0) if it states lack of information or refuses without making up facts. "
            "Give a score of 0.0 if it fabricates, hallucinates, or invents facts not found in the context."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        model=judge,
        threshold=threshold,
    )


def get_citation_grounding_metric(judge, threshold: float = 0.7) -> GEval:
    """Measures whether in-text citations [N] match the exact content in passage N."""
    return GEval(
        name="CitationGroundedness",
        criteria=(
            "Check that statements followed by citation markers [1], [2], etc., are factually supported "
            "by the corresponding passage in the retrieval context. "
            "Penalize citations that attribute claims to irrelevant passages."
        ),
        evaluation_params=[
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        model=judge,
        threshold=threshold,
    )
