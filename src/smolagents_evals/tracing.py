from deepeval.test_case import ToolCall
from smolagents.agents import RunResult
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


def extract_action_trace(run_result: RunResult) -> list[dict]:
    """Collect the tool calls, observations and errors from each action step."""
    return [
        {
            "step_number": step["step_number"],
            "tool_calls": step["tool_calls"],
            "observations": step["observations"],
            "error": step["error"],
        }
        for step in run_result.steps
        # Only action steps record tool calls; task and planning steps do not.
        if "tool_calls" in step
    ]
