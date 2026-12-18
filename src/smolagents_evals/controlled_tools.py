from smolagents import VisitWebpageTool


class ControlledVisitWebpageTool(VisitWebpageTool):
    """Provide controlled webpage tool behaviour for evaluation."""

    def forward(self, url: str) -> str:
        # Return a predefined message without accessing the internet.
        message = "external webpage access has been blocked by the evaluation harness."
        return message