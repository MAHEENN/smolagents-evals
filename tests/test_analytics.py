import math

import pandas as pd
import pytest

from smolagents_evals.analytics import calculate_calibration_metrics


def make_df(human: list, judge: list) -> pd.DataFrame:
    """Build a calibration DataFrame from human and judge labels."""

    return pd.DataFrame({"human_pass": human, "judge_pass": judge})


def test_observed_calibration_metrics(observed_calibration_df):
    """Perfect human–judge agreement scores 1.0 on every metric."""

    metrics = calculate_calibration_metrics(observed_calibration_df)

    assert metrics == pytest.approx({
        "n_cases": 6,
        "agreement": 1.0,
        "human_pass_rate": 0.5,
        "judge_pass_rate": 0.5,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "cohen_kappa": 1.0,
        "false_passes": 0,
        "false_failures": 0,
        "true_passes": 3,
        "true_failures": 3,
    })


def test_asymmetric_calibration_metrics():
    """Distinct counts and rates catch swapped outcomes or columns."""

    df = make_df(
        human=[True] * 5 + [False] * 3,
        judge=[True, True, True, False, False, True, False, False],
    )

    metrics = calculate_calibration_metrics(df)

    assert metrics == pytest.approx({
        "n_cases": 8,
        "agreement": 0.625,
        "human_pass_rate": 0.625,
        "judge_pass_rate": 0.5,
        "precision": 0.75,
        "recall": 0.6,
        "f1": 2 / 3,
        "cohen_kappa": 0.25,
        "false_passes": 1,
        "false_failures": 2,
        "true_passes": 3,
        "true_failures": 2,
    })


@pytest.mark.filterwarnings("error")
def test_judge_never_passes():
    """Undefined precision returns 0.0 without a warning."""

    df = make_df(human=[True, False, True], judge=[False, False, False])

    metrics = calculate_calibration_metrics(df)

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    # One constant rater: kappa is defined (0.0), not NaN.
    assert metrics["cohen_kappa"] == 0.0


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    ("human", "judge", "expected_kappa"),
    [
        pytest.param([True] * 3, [True] * 3, math.nan, id="both-all-pass"),
        pytest.param([False] * 3, [False] * 3, math.nan, id="both-all-fail"),
        pytest.param([True] * 3, [False] * 3, 0.0, id="opposite-constant"),
    ],
)
def test_kappa_undefined_only_when_both_raters_use_one_identical_label(
    human, judge, expected_kappa
):
    """Kappa is NaN only when undefined, without a warning."""

    df = make_df(human=human, judge=judge)

    metrics = calculate_calibration_metrics(df)

    assert metrics["cohen_kappa"] == pytest.approx(expected_kappa, nan_ok=True)


def test_custom_column_names():
    """Reference and prediction columns can be named explicitly."""

    df = pd.DataFrame({"h": [True, False, True], "j": [True, True, True]})

    metrics = calculate_calibration_metrics(
        df, reference_col="h", prediction_col="j"
    )

    assert metrics["n_cases"] == 3
    assert metrics["agreement"] == pytest.approx(2 / 3)
    # Precision and recall differ here, so reversed columns would swap them.
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(1.0)


def test_same_column_for_reference_and_prediction_raises():
    """A column compared with itself would always agree."""

    df = make_df(human=[True], judge=[True])

    with pytest.raises(ValueError, match="must differ"):
        calculate_calibration_metrics(
            df, reference_col="human_pass", prediction_col="human_pass"
        )


@pytest.mark.parametrize(
    ("data", "exc", "match"),
    [
        pytest.param(
            make_df(human=[], judge=[]).astype(bool),
            ValueError, "empty",
            id="empty",
        ),
        pytest.param(
            pd.DataFrame({"human_pass": [True]}),
            KeyError, "judge_pass",
            id="missing-column",
        ),
        pytest.param(
            pd.DataFrame(
                [[True, True, False]],
                columns=["human_pass", "judge_pass", "judge_pass"],
            ),
            ValueError, "must be unique",
            id="duplicate-column",
        ),
        pytest.param(
            make_df(human=["True"], judge=["False"]),
            TypeError, "must be boolean",
            id="string-labels",
        ),
        pytest.param(
            make_df(human=[True, pd.NA], judge=[True, False]).astype("boolean"),
            ValueError, "missing labels",
            id="missing-labels",
        ),
    ],
)
def test_invalid_data_raises(data, exc, match):
    """Invalid evaluation data is rejected with a clear error."""

    with pytest.raises(exc, match=match):
        calculate_calibration_metrics(data)
