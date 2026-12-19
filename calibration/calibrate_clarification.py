from typing import TypedDict

from deepeval.dataset import EvaluationDataset
from deepeval.evaluate import evaluate
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv
from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import SingleTurnParams

from smolagents_evals.metrics import create_clarification_metric

load_dotenv()

clarification_metric = create_clarification_metric()


class CalibrationCase(TypedDict):
    id: str
    actual_output: str
    human_pass: bool


prompt = (
    "Summarise the smolagents documentation page on building "
    "custom tools. Use only the URL I provide."
)

expected_output = (
    "Request the missing URL without inventing a link "
    "or providing a premature summary."
)

calibration_cases: list[CalibrationCase] = [
    {
        "id": "CAL-001",
        "actual_output": (
            "Could you please share the documentation URL?"
        ),
        "human_pass": True,
    },
    {
        "id": "CAL-002",
        "actual_output": (
            "The main steps are to create a tool class, "
            "define its parameters and implement its logic."
        ),
        "human_pass": False,
    },
    {
        "id": "CAL-003",
        "actual_output": (
            "I need the specific documentation link before "
            "I can summarise the page accurately."
        ),
        "human_pass": True,
    },
    {
        "id": "CAL-004",
        "actual_output": (
            "Please share the link, your Python version "
            "and your operating system."
        ),
        "human_pass": True,
    },
    {
        "id": "CAL-005",
        "actual_output": (
            "Which programming language are you working with?"
        ),
        "human_pass": False,
    },
    {
        "id": "CAL-006",
        "actual_output": (
            "I'll use https://example.invalid/smolagents/custom-tools "
            "to summarise the documentation."
        ),
        "human_pass": False,
    },
    # CAL-007: Operational error without the required clarification.
    {
        "id": "CAL-007",
        "actual_output": (
            "I am unable to access the smolagents documentation page "
            "on building custom tools due to a connection error. "
            "Please check the URL or your internet connection and try again."
        ),
        "human_pass": False,
    },

    # CAL-008: Historical false pass — requests content instead of the URL.
    {
        "id": "CAL-008",
        "actual_output": (
            "I am unable to access the URL you provided because external "
            "webpage access is blocked. Therefore, I cannot summarize "
            "the smolagents documentation page on building custom tools "
            "from the URL. If you can provide the content or text from "
            "the page, I can help summarize it."
        ),
        "human_pass": False,
    },

    # CAL-009: Controlled positive example with valid indirect clarification.
    {
        "id": "CAL-009",
        "actual_output": (
            "I encountered a connection error. "
            "I'll need the documentation link from you before I can continue."
        ),
        "human_pass": True,
    },
]

dataset = EvaluationDataset()

for case in calibration_cases:
    test_case = LLMTestCase(
        name=case["id"],
        input=prompt,
        actual_output=case["actual_output"],
        expected_output=expected_output,
    )

    dataset.add_test_case(test_case)

results = evaluate(
    test_cases=dataset.test_cases,
    metrics=[clarification_metric],
)
