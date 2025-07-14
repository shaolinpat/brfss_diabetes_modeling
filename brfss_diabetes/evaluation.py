import numbers
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import shap
import warnings
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


def find_optimal_threshold(y_true, y_probs, beta=1.0):
    """
    Find the classification threshold that maximizes the F-beta score.

    Parameters:
        y_true (array-like): True binary labels
        y_probs (array-like): Predicted probabilities for the positive class
        beta (float): Beta parameter for F-beta score

    Returns:
        float: Optimal threshold value
    """

    if not isinstance(beta, (int, float)) or beta <= 0:
        raise ValueError(f"`beta` must be a positive number, got {beta}")

    y_true = np.asarray(y_true)
    y_probs = np.asarray(y_probs)

    if y_true.shape != y_probs.shape:
        raise ValueError("`y_true` and `y_probs` must have the same shape.")

    if not np.issubdtype(y_true.dtype, np.integer):
        raise ValueError("`y_true` must be binary integers (0 or 1).")

    if not np.issubdtype(y_probs.dtype, np.floating):
        raise ValueError("`y_probs` must be an array of floats between 0 and 1.")

    if np.any(y_probs < 0) or np.any(y_probs > 1):
        raise ValueError("`y_probs` contains values outside [0, 1].")

    precision, recall, thresholds = precision_recall_curve(y_true, y_probs)
    f_beta_scores = (
        (1 + beta**2)
        * (precision[:-1] * recall[:-1])
        / (beta**2 * precision[:-1] + recall[:-1] + 1e-8)
    )
    best_idx = np.argmax(f_beta_scores)
    return thresholds[best_idx]


def plot_classification_report(
    y_true, y_pred, title="Classification Report", save_path=None
):
    """
    Generate a heatmap from classification report metrics.

    Parameters:
        y_true (array-like): True binary labels
        y_pred (array-like): Predicted binary labels
        title (str): Plot title
        save_path (Path or str, optional): If specified, saves plot to path
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError("`y_true` and `y_pred` must have the same shape.")

    if not np.issubdtype(y_true.dtype, np.integer) or not np.issubdtype(
        y_pred.dtype, np.integer
    ):
        raise ValueError(
            "`y_true` and `y_pred` must be arrays of binary integers (0 or 1)."
        )

    if save_path is not None and not isinstance(save_path, (str, Path)):
        raise ValueError("`save_path` must be a string or Path object.")

    report_dict = classification_report(
        y_true, y_pred, output_dict=True, zero_division=True
    )
    df = pd.DataFrame(report_dict).transpose()

    # Format row labels with support counts
    df.rename(index={"0": "No Diabetes", "1": "Diabetes"}, inplace=True)
    supports = (
        df.loc[["No Diabetes", "Diabetes"], "support"]
        .dropna()
        .astype(int)
        .map("{:,}".format)
    )
    row_labels = {
        label: f"{label}\n(n = {supports[label]})"
        for label in ["No Diabetes", "Diabetes"]
    }
    row_labels.update(
        {
            "accuracy": "Accuracy",
            "macro avg": "Macro avg",
            "weighted avg": "Weighted avg",
        }
    )

    rows_to_plot = ["No Diabetes", "Diabetes", "accuracy", "macro avg", "weighted avg"]
    metrics = df.loc[rows_to_plot, ["precision", "recall", "f1-score"]].round(2)
    row_label_list = [row_labels[r] for r in rows_to_plot]

    fig, ax = plt.subplots(figsize=(8, 3.8))
    sns.heatmap(
        metrics,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        cbar=False,
        linewidths=0.5,
        linecolor="gray",
        ax=ax,
        xticklabels=["Precision", "Recall", "F1-Score"],
        yticklabels=row_label_list,
    )
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    plt.title(title, fontsize=12, pad=10)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    else:
        plt.show()


def plot_confusion_matrix(y_true, y_pred, title=None, save_path=None):
    """
    Plots a labeled confusion matrix with optional title and save path.

    Parameters:
    -----------
    y_true : array-like
        True binary labels (0 or 1).

    y_pred : array-like
        Predicted binary labels (0 or 1).

    title : str, optional
        Title to display on the plot.

    save_path : Path or str, optional
        File path to save the plot image.

    Raises:
    -------
    ValueError
        If y_true and y_pred are not of the same length or not array-like.
    """

    # Validate inputs
    if not hasattr(y_true, "__len__") or not hasattr(y_pred, "__len__"):
        raise ValueError("Inputs must be array-like.")

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be the same length.")

    # Compute normalized confusion matrix
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    labels = ["No Diabetes", "Diabetes"]

    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",  # <-- Raw decimals, not percentages
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,  # <-- Show color bar
    )

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    plt.text(
        0.5,
        -0.2,
        "Values are row-normalized and show recall per true class",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )

    if title:
        ax.set_title(title)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=UserWarning, message='.*legend with loc="best".*'
        )
        plt.tight_layout()

        plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_threshold_precision_recall(
    y_true, y_probs, threshold, title=None, save_path=None
):
    """
    Plots precision and recall curves with a highlighted decision threshold.

    Parameters
    ----------
    y_true : array-like
        True binary labels (0 or 1).

    y_probs : array-like
        Predicted probabilities for the positive class.

    threshold : float
        Threshold value to highlight on the plot.

    title : str, optional
        Title to display on the plot.

    save_path : Path or str, optional
        File path to save the plot image.

    Returns
    -------
    None
    """

    # Validate y_true and y_probs are array-like and not strings/bytes
    if not hasattr(y_true, "__len__") or not hasattr(y_probs, "__len__"):
        raise ValueError("y_true and y_probs must be array-like.")

    if isinstance(y_true, (str, bytes)) or not isinstance(
        y_true, (list, tuple, np.ndarray, pd.Series)
    ):
        raise ValueError("y_true must be array-like (not a string or bytes).")

    if isinstance(y_probs, (str, bytes)) or not isinstance(
        y_probs, (list, tuple, np.ndarray, pd.Series)
    ):
        raise ValueError("y_probs must be array-like (not a string or bytes).")

    if len(y_true) != len(y_probs):
        raise ValueError("y_true and y_probs must be the same length.")

    # Validate title
    if title is not None and not isinstance(title, str):
        raise ValueError("title must be a string or None.")

    # Validate save_path
    if save_path is not None and not isinstance(save_path, (str, Path)):
        raise ValueError("save_path must be a string, Path object, or None.")

    # Validate threshold
    if not isinstance(threshold, numbers.Number):
        raise ValueError("threshold must be a numeric value.")

    # Compute PR curve
    precision, recall, thresholds = precision_recall_curve(y_true, y_probs)

    # Find index of closest threshold to highlight
    closest_idx = np.argmin(np.abs(thresholds - threshold))
    p_val = precision[closest_idx]
    r_val = recall[closest_idx]

    # Plot
    plt.figure(figsize=(6, 4))
    plt.plot(thresholds, precision[:-1], label="Precision")
    plt.plot(thresholds, recall[:-1], label="Recall")
    plt.axvline(
        threshold, linestyle="--", color="gray", label=f"Threshold = {threshold:.5f}"
    )
    plt.scatter([threshold], [r_val], color="red", zorder=5)
    plt.text(threshold + 0.03, r_val, f"{threshold:.5f}", fontsize=9, va="center")

    plt.xlabel("Threshold")
    plt.ylabel("Score")
    if title:
        plt.title(title)
    else:
        plt.title("Precision and Recall vs. Threshold")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


def plot_precision_recall_curve(y_true, y_probs, threshold, title=None, save_path=None):
    """
    Plots the precision-recall curve with a marker at the specified threshold.

    Parameters
    ----------
    y_true : array-like
        True binary labels (0 or 1).

    y_probs : array-like
        Predicted probabilities for the positive class.

    threshold : float
        Threshold to highlight on the plot.

    title : str, optional
        Plot title. If None, a default title is used.

    save_path : str or Path, optional
        If provided, saves the plot to this path.

    Returns
    -------
    None
    """

    # Type checks
    if not hasattr(y_true, "__len__") or not hasattr(y_probs, "__len__"):
        raise ValueError("y_true and y_probs must be array-like.")

    if isinstance(y_true, (str, bytes)) or not isinstance(
        y_true, (list, tuple, np.ndarray, pd.Series)
    ):
        raise ValueError("y_true must be array-like (not a string or bytes).")

    if isinstance(y_probs, (str, bytes)) or not isinstance(
        y_probs, (list, tuple, np.ndarray, pd.Series)
    ):
        raise ValueError("y_probs must be array-like (not a string or bytes).")

    if len(y_true) != len(y_probs):
        raise ValueError("y_true and y_probs must be the same length.")

    if title is not None and not isinstance(title, str):
        raise ValueError("title must be a string or None.")

    if save_path is not None and not isinstance(save_path, (str, Path)):
        raise ValueError("save_path must be a string, Path object, or None.")

    if not isinstance(threshold, (int, float, np.integer, np.floating)):
        raise ValueError("threshold must be a numeric value.")

    # Compute precision-recall curve
    precision, recall, thresholds = precision_recall_curve(y_true, y_probs)

    # Find closest index to threshold
    idx = np.argmin(np.abs(thresholds - threshold))
    p_val = precision[idx]
    r_val = recall[idx]

    # Plot
    plt.figure(figsize=(6, 4))
    plt.plot(recall, precision, color="blue", label="Precision-Recall Curve")
    plt.scatter(
        r_val, p_val, color="red", zorder=5, label=f"Threshold ≈ {threshold:.5f}"
    )
    plt.axhline(
        np.mean(y_true),
        linestyle="--",
        color="gray",
        label=f"Baseline Precision ≈ {np.mean(y_true):.2f}",
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    if title:
        plt.title(title)
    else:
        plt.title("Precision-Recall Curve")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


def plot_shap_summary(shap_values, X, save_path=None, show=True):
    """
    Plots and optionally saves a SHAP summary plot for feature importance.

    Parameters
    ----------
    shap_values : shap.Explanation
        SHAP values computed from shap.Explainer.

    X : pandas.DataFrame
        The feature matrix (same shape and columns as used in Explainer).

    save_path : Path or str, optional
        File path to save the figure. If None, the plot is not saved.

    show : bool, default=True
        If True, displays the plot interactively.

    Returns
    -------
    None
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if not isinstance(shap_values, shap.Explanation):
        raise TypeError("shap_values must be a shap.Explanation object.")

    shap.summary_plot(shap_values, X, show=False)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=300)

    if show:
        plt.show()

    plt.clf()
    plt.close()
