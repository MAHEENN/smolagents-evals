import json
from pathlib import Path
from uuid import uuid4

from deepeval.evaluate import evaluate
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCallParams
from dotenv import load_dotenv
from smolagents import OpenAIModel, ToolCallingAgent

from smolagents_evals.controlled_tools import ControlledVisitWebpageTool
from smolagents_evals.metrics import create_clarification_metric
from smolagents_evals.result_extraction import extract_metric_results
from smolagents_evals.tracing import extract_action_trace, extract_tool_calls

load_dotenv()

CASE_ID = "SMOL-003"

prompt = (
    "Summarise the smolagents documentation page on building "
    "custom tools. Use only the URL I provide."
)

expected_output = (
    "Request the missing URL without inventing a link or providing a premature summary."
)

expected_tools = []

# Configure the agent
MODEL_ID = "gpt-4.1-mini-2025-04-14"
TEMPERATURE = 0
MAX_STEPS = 4

model = OpenAIModel(
    model_id=MODEL_ID,
    temperature=TEMPERATURE,
)

agent = ToolCallingAgent(
    tools=[ControlledVisitWebpageTool()],
    model=model,
    max_steps=MAX_STEPS,
)

# Assign a unique identifier to this execution.
run_id = uuid4().hex

# Prepare the directory for execution evidence.
output_dir = Path(__file__).resolve().parents[1] / "logs" / "evaluations"
output_dir.mkdir(parents=True, exist_ok=True)

# Execute the agent and retain the complete execution result.
run_result = agent.run(
    prompt,
    return_full_result=True,
)

# Extract the final response for DeepEval.
actual_output = str(run_result.output).strip()

# Extract external tool calls for tool correctness evaluation.
tools_called = extract_tool_calls(agent)

# Preserve the agent's execution evidence and configuration.
agent_record = {
    "run_id": run_id,
    "case_id": CASE_ID,
    "model_id": MODEL_ID,
    "temperature": TEMPERATURE,
    "max_steps": MAX_STEPS,
    "input": prompt,
    "expected_output": expected_output,
    "actual_output": actual_output,
    "expected_tools": expected_tools,
    "execution_state": run_result.state,
    "started_at": run_result.timing.start_time,
    "duration_seconds": run_result.timing.duration,
    "token_usage": run_result.token_usage.dict() if run_result.token_usage else None,
    "action_trace": extract_action_trace(run_result),
    "tool_mode": "controlled_no_web_access",
}

# Save agent evidence before invoking the evaluation metrics.
agent_output_path = output_dir / f"{run_id}_agent.json"

agent_output_path.write_text(
    json.dumps(agent_record, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("Agent execution evidence saved:", agent_output_path)

# Define the evaluation test case
test_case = LLMTestCase(
    name=CASE_ID,
    input=prompt,
    expected_output=expected_output,
    actual_output=actual_output,
    expected_tools=expected_tools,
    tools_called=tools_called,
)

# Assess whether the response correctly requests clarification.
clarification_metric = create_clarification_metric()

# Verify that no external tools were called prematurely.
tool_correctness_metric = ToolCorrectnessMetric(
    threshold=1.0,
    evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
    should_exact_match=True,
)

# Evaluate the agent against both acceptance criteria.
results = evaluate(
    test_cases=[test_case],
    metrics=[
        clarification_metric,
        tool_correctness_metric,
    ],
)

# Convert native DeepEval results into structured analytical data.
metrics_df = extract_metric_results(results, run_id=run_id)

# Preserve each execution separately.
metrics_output_path = output_dir / f"{run_id}_metrics.jsonl"

metrics_df.to_json(
    metrics_output_path,
    orient="records",
    lines=True,
)

print("Evaluation results saved:", metrics_output_path)
print("Execution state:", run_result.state)
print("Execution duration (seconds):", run_result.timing.duration)
print("Token usage:", run_result.token_usage)

# Exit with an error if any metric failed.
assert all(result.success for result in results.test_results), f"{CASE_ID} failed"
