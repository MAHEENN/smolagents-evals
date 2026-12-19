from deepeval.evaluate import evaluate

from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams
from deepeval.metrics import ExactMatchMetric, ToolCorrectnessMetric
from dotenv import load_dotenv
from smolagents import OpenAIModel, ToolCallingAgent, VisitWebpageTool

from smolagents_evals.tracing import extract_tool_calls

load_dotenv()

# Golden
DOCS_URL = "https://huggingface.co/docs/smolagents/v1.26.0/en/reference/agents"

prompt = (
    f"Read {DOCS_URL}. "
    "Which agent uses JSON tool calls? "
    "Return only the class name without Markdown or punctuation."
)

expected_output = "ToolCallingAgent"

expected_tools = [
    ToolCall(
        name="visit_webpage",
        input_parameters={"url": DOCS_URL}
    )
]

# Configure the agent
model = OpenAIModel(model_id="gpt-4.1-mini-2025-04-14", temperature=0)

agent = ToolCallingAgent(
    tools=[VisitWebpageTool()],
    model=model,
    max_steps=4
)

# Execute the agent
actual_output = str(agent.run(prompt)).strip()

tools_called = extract_tool_calls(agent)

# Define the evaluation test case
test_case = LLMTestCase(
    input=prompt,
    expected_output=expected_output,
    actual_output=actual_output,
    expected_tools=expected_tools,
    tools_called=tools_called,
)

# Evaluate
exact_match_metric = ExactMatchMetric()
tool_correctness_metric = ToolCorrectnessMetric(
    threshold=1.0,
    evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
    should_exact_match=True,
)

evaluate(
    test_cases=[test_case],
    metrics=[exact_match_metric, tool_correctness_metric],
)

print("Expected:", expected_output)
print("Actual:", actual_output)
print("Expected tools:", expected_tools)
print("Actual tools:", tools_called)