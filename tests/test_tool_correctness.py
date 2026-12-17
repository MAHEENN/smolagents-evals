
import pytest

from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams

DOCS_URL = "https://huggingface.co/docs/smolagents/v1.26.0/en/reference/agents"
WRONG_URL = "https://huggingface.co/docs/smolagents/v1.26.0/en/reference/tools"


@pytest.mark.parametrize(
    "actual_urls, expected_score",
    [
        pytest.param([DOCS_URL], 1.0, id="correct_call"),
        pytest.param([WRONG_URL], 0.0, id="wrong_argument"),
        pytest.param([], 0.0, id="missing_call"),
        pytest.param([DOCS_URL, DOCS_URL], 0.0, id="duplicate_call"),
    ],
)
def test_tool_correctness(actual_urls, expected_score):

    expected_tools = [
        ToolCall(
            name="visit_webpage",
            input_parameters={"url": DOCS_URL}
        )
    ]

    tools_called = [
        ToolCall(
            name="visit_webpage",
            input_parameters={"url": url}
        )
        for url in actual_urls
    ]

    test_case = LLMTestCase(
        input="Read the specified documentation.",
        actual_output="ToolCallingAgent",
        expected_tools=expected_tools,
        tools_called=tools_called,
    )

    metric = ToolCorrectnessMetric(
        threshold=1.0,
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
        should_exact_match=True,
    )

    metric.measure(test_case)

    assert metric.score == expected_score, metric.reason
