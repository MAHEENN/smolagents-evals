from deepeval.test_case import ToolCall
from smolagents.memory import ActionStep


def extract_tool_calls(agent) -> list[ToolCall]:
    """Collect recorded non-terminal tool calls for DeepEval."""
    calls: list[ToolCall] = []
    for step in agent.memory.steps:
        if isinstance(step, ActionStep):
            for tc in step.tool_calls or []:
                if tc.name != "final_answer":
                    calls.append(ToolCall(name=tc.name, input_parameters=tc.arguments))
    return calls
