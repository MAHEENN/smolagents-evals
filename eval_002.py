from deepeval.evaluate import evaluate

from deepeval.test_case import LLMTestCase, ToolCallParams
from deepeval.metrics import ExactMatchMetric, ToolCorrectnessMetric
from dotenv import load_dotenv
from smolagents import OpenAIModel, ToolCallingAgent, VisitWebpageTool

from smolagents_evals.tracing import extract_tool_calls

load_dotenv()

prompt = (
    "I'm writing notes about smolagents. Please convert the class name "
    "'ToolCallingAgent' to snake_case and give me just the result."
)

expected_output = "tool_calling_agent"

expected_tools = []

# Configure the agent
model = OpenAIModel(model_id="gpt-4.1-mini-2025-04-14", temperature=0)

agent = ToolCallingAgent(
    tools=[VisitWebpageTool()],
    model=model,
    max_steps=4,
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
exact_match_metric.measure(test_case)

print("Expected:", expected_output)
print("Actual:", actual_output)
print("Expected tools:", expected_tools)
print("Actual tools:", tools_called)
print("Answer score:", exact_match_metric.score)

assert exact_match_metric.score == 1.0, \
    "Incorrect answer"

assert tools_called == expected_tools, \
    "Unexpected external tool calls"
