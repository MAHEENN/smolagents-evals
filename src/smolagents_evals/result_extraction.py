import pandas as pd

from deepeval.evaluate.types import EvaluationResult


def extract_metric_results(
    results: EvaluationResult,
    *,
    run_id: str,
) -> pd.DataFrame:
    """Convert DeepEval metric results into analytical records."""

    if not results.test_results:
        raise ValueError("No evaluation results available.")

    records = []
    for case_result in results.test_results:
        if not case_result.metrics_data:
            raise ValueError(f"No metric results for {case_result.name}.")

        for metric_result in case_result.metrics_data:
            records.append({
                "run_id": run_id,
                "case_id": case_result.name,
                "case_pass": case_result.success,
                "metric_name": metric_result.name,
                "score": metric_result.score,
                "threshold": metric_result.threshold,
                "metric_pass": metric_result.success,
                "reason": metric_result.reason,
                "error": metric_result.error,
                "evaluation_model": metric_result.evaluation_model,
            })

    return pd.DataFrame(records)
