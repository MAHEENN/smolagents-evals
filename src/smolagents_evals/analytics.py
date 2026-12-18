import math

import pandas as pd
from pandas.api.types import is_bool_dtype
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def calculate_calibration_metrics(
    data: pd.DataFrame,
    *,
    reference_col: str = "human_pass",
    prediction_col: str = "judge_pass",
) -> dict[str, float | int]:
    """Compare judge decisions against human reference labels.

    "Pass" is the positive class. Precision is the share of judge passes
    the human agreed with; recall is the share of human passes the judge
    also passed. Precision, recall and F1 are 0.0 when undefined, and
    Cohen's kappa is NaN when both raters give every case the same label.
    """
    # Prevent misleading agreement from comparing a column with itself.
    if reference_col == prediction_col:
        raise ValueError("Reference and prediction columns must differ.")
    missing = {reference_col, prediction_col} - set(data.columns)
    if missing:
        raise KeyError(f"Missing columns: {sorted(missing)}")
    if not data.columns.is_unique:
        raise ValueError("Column names must be unique.")
    if data.empty:
        raise ValueError("Cannot calculate metrics on an empty dataset.")
    for col in (reference_col, prediction_col):
        if not is_bool_dtype(data[col]):
            raise TypeError(
                f"Column {col!r} must be boolean, got {data[col].dtype}."
            )
        # Reject incomplete evaluation records.
        if data[col].isna().any():
            raise ValueError(f"Column {col!r} contains missing labels.")

    # Human decisions are the reference; judge decisions are evaluated.
    y_true = data[reference_col]
    y_pred = data[prediction_col]

    tn, fp, fn, tp = confusion_matrix(
        y_true=y_true, y_pred=y_pred, labels=[False, True]
    ).ravel()

    # Kappa is undefined (0/0) only when both raters use one identical label.
    # Checked here because sklearn warns in this case.
    kappa_undefined = y_true.nunique() == 1 and (y_true == y_pred).all()
    kappa = (
        math.nan
        if kappa_undefined
        else cohen_kappa_score(y1=y_true, y2=y_pred)
    )

    return {
        "n_cases": len(data),
        "agreement": float((y_true == y_pred).mean()),
        "human_pass_rate": float(y_true.mean()),
        "judge_pass_rate": float(y_pred.mean()),
        "precision": precision_score(y_true=y_true, y_pred=y_pred, zero_division=0.0),
        "recall": recall_score(y_true=y_true, y_pred=y_pred, zero_division=0.0),
        "f1": f1_score(y_true=y_true, y_pred=y_pred, zero_division=0.0),
        "cohen_kappa": kappa,
        "false_passes": int(fp),
        "false_failures": int(fn),
        "true_passes": int(tp),
        "true_failures": int(tn),
    }
