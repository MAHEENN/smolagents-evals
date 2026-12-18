import pandas as pd
import pytest


@pytest.fixture
def observed_calibration_df() -> pd.DataFrame:
    """Provide the six observed judge calibration records."""

    return pd.DataFrame({
        "case_id": [
            "CAL-001", "CAL-002", "CAL-003",
            "CAL-004", "CAL-005", "CAL-006",
        ],
        "human_pass": [True, False, True, True, False, False],
        "judge_pass": [True, False, True, True, False, False],
    })