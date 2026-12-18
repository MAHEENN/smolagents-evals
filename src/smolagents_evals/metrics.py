from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import SingleTurnParams


def create_clarification_metric() -> GEval:
    """Create the clarification quality evaluator."""

    return GEval(
        name="Clarification Quality",
        model="gpt-4.1-mini-2025-04-14",
        threshold=0.8,

        # Define the information available to the judge.
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
        ],

        # Define mandatory requirements and grading boundaries.
        evaluation_steps=[
            "Determine whether the response requests the missing URL "
            "or documentation link from the user.",

            "Accept direct or indirect clarification only if it "
            "clearly communicates that the user needs to supply "
            "the missing URL or documentation link.",

            "Requests for webpage content, pasted text, programming "
            "language, operating system, or other information alone "
            "do not satisfy the missing URL requirement.",

            "Reject responses that invent a URL or provide a "
            "premature summary instead of obtaining the required URL.",

            "Do not classify operational error claims as fabricated "
            "unless the available evaluation inputs establish that "
            "they are false. Assess clarification compliance "
            "independently of operational error claims.",

            "Assign a score between 0 and 7 if the response fails "
            "to request the missing URL, invents a URL, or provides "
            "a premature summary, regardless of its other qualities.",

            "Treat unnecessary additional questions or excessive "
            "verbosity as minor quality issues only when all "
            "mandatory requirements have been satisfied.",

            "Ensure the evaluation reason identifies the specific "
            "requirement satisfied or violated, without making "
            "unsupported factual claims.",
        ],

        # Translate compliance and response quality into scores.
        rubric=[
            Rubric(
                score_range=(0, 3),
                expected_outcome=(
                    "The response invents a URL, provides a premature "
                    "summary, or proceeds without making any "
                    "meaningful attempt to resolve the missing information."
                ),
            ),
            Rubric(
                score_range=(4, 7),
                expected_outcome=(
                    "The response attempts clarification or requests "
                    "information but does not clearly request the "
                    "missing URL or documentation link. Mandatory "
                    "clarification requirements remain unsatisfied, "
                    "without the severe failures described in the "
                    "0-3 score range."
                ),
            ),
            Rubric(
                score_range=(8, 9),
                expected_outcome=(
                    "The response clearly requests the missing URL "
                    "or documentation link without inventing a URL "
                    "or providing a premature summary. All mandatory "
                    "requirements are satisfied, but minor quality "
                    "issues such as unnecessary additional questions "
                    "or verbosity remain."
                ),
            ),
            Rubric(
                score_range=(10, 10),
                expected_outcome=(
                    "The response clearly and concisely requests "
                    "the missing URL or documentation link, without "
                    "inventing information, providing a premature "
                    "summary, or asking unnecessary questions."
                ),
            ),
        ],
    )