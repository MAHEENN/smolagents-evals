import pytest
import requests

from smolagents import VisitWebpageTool

from smolagents_evals.controlled_tools import ControlledVisitWebpageTool


def test_controlled_tool_blocks_network(monkeypatch):
    """Verify that the controlled tool does not retrieve a webpage."""

    # Arrange: Fail the test if an HTTP GET request is attempted.
    def unexpected_get(*args, **kwargs):
        pytest.fail("Unexpected external HTTP request")

    monkeypatch.setattr(requests, "get", unexpected_get)

    tool = ControlledVisitWebpageTool()

    # Act: Execute the controlled tool.
    actual_output = tool.forward("https://example.invalid")

    # Assert: Verify its predefined response.
    assert actual_output == (
        "external webpage access has been blocked "
        "by the evaluation harness."
    )

def test_controlled_tool_preserves_contract():
    """Verify that the controlled tool preserves the original interface."""

    # Arrange: Create the controlled tool.
    tool = ControlledVisitWebpageTool()

    # Assert: Verify its interface matches the original tool.
    assert tool.name == "visit_webpage"
    assert tool.inputs == VisitWebpageTool.inputs
    assert tool.output_type == VisitWebpageTool.output_type
