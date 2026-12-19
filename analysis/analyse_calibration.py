from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
)

import matplotlib.pyplot as plt
import seaborn as sns

df = pd.DataFrame({
    "case_id": [
        "CAL-001", "CAL-002", "CAL-003",
        "CAL-004", "CAL-005", "CAL-006",
    ],
    "human_pass": [True, False, True, True, False, False],
    "judge_pass": [True, False, True, True, False, False],
})

print(df)

df["agreement"] = df["human_pass"] == df["judge_pass"]

print(df)

agreement_rate = df["agreement"].mean()

print(f"Human-judge agreement: {agreement_rate:.1%}")

judge_response_pass_rate = df["judge_pass"].mean()

print(f"Judge's response pass rate: {judge_response_pass_rate:.1%}")

false_passes = df.loc[
    (~df["human_pass"]) & (df["judge_pass"])
]

print(false_passes)

print("False passes:", len(false_passes))

false_failures = df.loc[
    (df["human_pass"]) & (~df["judge_pass"])
]

print(false_failures)

print("False failures:", len(false_failures))

validation_df = df.copy()

validation_df.loc[
    validation_df["case_id"] == "CAL-002",
    "judge_pass",
] = True

validation_df.loc[
    validation_df["case_id"] == "CAL-001",
    "judge_pass",
] = False

validation_df["agreement"] = validation_df["human_pass"] == validation_df["judge_pass"]

agreement_rate_v = validation_df["agreement"].mean()

print(f"Human-judge agreement: {agreement_rate_v:.1%}")

human_response_pass_rate = validation_df["judge_pass"].mean()

print(f"Human-judge response pass rate:{human_response_pass_rate:.1%}")

false_passes_v = validation_df.loc[
    (~validation_df["human_pass"]) & (validation_df["judge_pass"])
]

print("False passes:", len(false_passes_v))

false_failures_v = validation_df.loc[
    (validation_df["human_pass"]) & (~validation_df["judge_pass"])
]

print("False failures:", len(false_failures_v))

from sklearn.metrics import confusion_matrix

# Compare the AI judge's decisions against human reference labels.
# Explicit label ordering ensures consistent matrix interpretation.
simulated_confusion_matrix = confusion_matrix(
    y_true=validation_df["human_pass"],
    y_pred=validation_df["judge_pass"],
    labels=[False, True],
)

print(simulated_confusion_matrix)

# Flatten the matrix and unpack the four classification outcomes.
tn, fp, fn, tp = simulated_confusion_matrix.ravel()

print("True negatives:", tn)
print("False positives:", fp)
print("False negatives:", fn)
print("True positives:", tp)

observed_confusion_matrix = confusion_matrix(
    y_true=df["human_pass"],
    y_pred=df["judge_pass"],
    labels=[False, True],
)

print(observed_confusion_matrix)

# Flatten the matrix and unpack the four classification outcomes.
tn, fp, fn, tp = observed_confusion_matrix.ravel()

print("True negatives:", tn)
print("False positives:", fp)
print("False negatives:", fn)
print("True positives:", tp)

# Measure how reliably the judge approves acceptable responses.
observed_precision = precision_score(
    y_true=df["human_pass"],
    y_pred=df["judge_pass"],
)

print(f"Observed precision: {observed_precision:.1%}")

observed_recall = recall_score(
    y_true=df["human_pass"],
    y_pred=df["judge_pass"], )

print(f"Observed recall: {observed_recall:.1%}")

observed_f1 = f1_score(
    y_true=df["human_pass"],
    y_pred=df["judge_pass"], )

print(f"Observed f1: {observed_f1:.1%}")

# Measure how reliably the judge approves acceptable responses.
simulated_precision = precision_score(
    y_true=validation_df["human_pass"],
    y_pred=validation_df["judge_pass"],
)

print(f"simulated precision: {simulated_precision:.1%}")

simulated_recall = recall_score(
    y_true=validation_df["human_pass"],
    y_pred=validation_df["judge_pass"], )

print(f"simulated recall: {simulated_recall:.1%}")

simulated_f1 = f1_score(
    y_true=validation_df["human_pass"],
    y_pred=validation_df["judge_pass"], )

print(f"simulated f1: {simulated_f1:.1%}")

# Measure human–judge agreement beyond chance expectations.
observed_kappa = cohen_kappa_score(
    y1=df["human_pass"],
    y2=df["judge_pass"],
)

print(f"Observed Kappa: {observed_kappa:.3f}")

simulated_kappa = cohen_kappa_score(
    y1=validation_df["human_pass"],
    y2=validation_df["judge_pass"],
)

print(f"Simulated Kappa: {simulated_kappa:.3f}")

# Visualise observed human–judge classification results.
# sns.heatmap(
#     observed_confusion_matrix,
#     annot=True,
#     fmt="d",
#     cmap="Blues",
#     xticklabels=["Fail", "Pass"],
#     yticklabels=["Fail", "Pass"],
#     vmin=0,
#     vmax=3,
# )
#
# plt.xlabel("AI judge decision")
# plt.ylabel("Human decision")
# plt.title("Observed Judge Confusion Matrix")
# plt.tight_layout()
# plt.show()
#
#
# sns.heatmap(
#     simulated_confusion_matrix,
#     annot=True,
#     fmt="d",
#     cmap="Blues",
#     xticklabels=["Fail", "Pass"],
#     yticklabels=["Fail", "Pass"],
#     vmin=0,
#     vmax=3,
# )
#
# plt.xlabel("AI judge decision")
# plt.ylabel("Human decision")
# plt.title("Simulated Judge Confusion Matrix")
# plt.tight_layout()
# plt.show()

def plot_confusion_matrix(matrix, ax, title, max_count):
    """Plot human–judge classification counts."""

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fail", "Pass"],
        yticklabels=["Fail", "Pass"],
        vmin=0,
        vmax=max_count,
        ax=ax,
    )

    ax.set_xlabel("AI judge decision")
    ax.set_ylabel("Human decision")
    ax.set_title(title)

# Create two plotting areas in a single figure.
fig, (observed_ax, simulated_ax) = plt.subplots(
    nrows=1,
    ncols=2,
    figsize=(12, 5),
)

# Use a consistent colour scale across both matrices.
max_count = max(
    observed_confusion_matrix.max(),
    simulated_confusion_matrix.max(),
)

# Plot the observed calibration results.
plot_confusion_matrix(
    observed_confusion_matrix,
    observed_ax,
    "Observed calibration",
    max_count,
)


# Plot the observed calibration results.
plot_confusion_matrix(
    simulated_confusion_matrix,
    simulated_ax,
    "Simulated calibration",
    max_count,
)

# Adjust figure spacing and display the report.
fig.tight_layout()
plt.show()

# Create a directory for generated evaluation reports.
report_dir = Path(__file__).resolve().parents[1] / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

# Export the calibration comparison for quality reporting.
fig.savefig(
    report_dir / "judge_calibration.png",
    dpi=200,
    bbox_inches="tight",
)