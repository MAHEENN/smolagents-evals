# smolagents Agent Reliability Evaluations

An independent AI evaluation project investigating the reliability, instruction following and tool-calling behaviour of Hugging Face's open-source smolagents framework.

## Evaluation objectives

- Verify AI-generated responses against expected outcomes.
- Assess tool selection and argument accuracy.
- Detect missing and unnecessary tool calls.
- Validate evaluation metrics against controlled positive and negative scenarios.
- Establish reproducible AI evaluation and regression testing practices.

## Current evaluation coverage

| ID | Evaluation | Status |
|---|---|---|
| SMOL-001 | Answer correctness and specified webpage retrieval | Initial answer verified; strict live tool scoring pending |
| SMOL-002 | Instruction following and unnecessary external tool invocation | Initial live evaluation passed |
| Grader validation | Correct, incorrect, missing and duplicate tool calls | 4 automated controls passed |

## Technology stack

- Python
- Hugging Face smolagents
- DeepEval
- OpenAI
- pytest
- uv
- Git

## Repository structure

```text
smolagents-evals/
├── eval_001.py
├── eval_002.py
├── src/
│   └── smolagents_evals/
│       └── tracing.py
├── tests/
│   └── test_tool_correctness.py
├── .env.example
├── pyproject.toml
├── uv.lock
└── README.md
```

## Setup

Install the project dependencies:

```bash
uv sync
```

Create a local `.env` file using `.env.example` as a template and supply your own OpenAI API credentials. Never commit the `.env` file.

## Run evaluator regression tests

```bash
uv run python -m pytest tests/test_tool_correctness.py -v
```

These tests validate the evaluator using controlled tool-call data without invoking the live agent.

## Run live agent evaluations

```bash
uv run python eval_001.py
uv run python eval_002.py
```

Live evaluations require configured API credentials and may incur model usage costs.

## Scope and limitations

The current evaluation suite is an initial baseline. Individual successful executions do not establish general agent reliability.

Future coverage will include ambiguity handling, calibrated semantic evaluation, tool failure recovery, security testing, repeated-run statistics, regression analysis and automated quality gates.

## Upstream project

Hugging Face smolagents: https://github.com/huggingface/smolagents

This is an independent evaluation project and is not an official Hugging Face benchmark.