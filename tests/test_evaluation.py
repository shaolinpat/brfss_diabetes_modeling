import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import re
import shap
import xgboost as xgb
from pathlib import Path


@pytest.fixture(autouse=True)
def disable_show(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)


from brfss_diabetes.evaluation import (
    find_optimal_threshold,
    plot_classification_report,
    plot_confusion_matrix,
    plot_threshold_precision_recall,
    plot_precision_recall_curve,
    plot_shap_summary,
)

# Sample binary classification data
y_true = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 1])
y_probs = np.array([0.1, 0.9, 0.2, 0.8, 0.6, 0.3, 0.4, 0.85, 0.05, 0.95])
y_pred = (y_probs >= 0.5).astype(int)


def test_find_optimal_threshold_valid():
    threshold = find_optimal_threshold(y_true, y_probs, beta=1.0)
    assert isinstance(threshold, float)
    assert 0 <= threshold <= 1


def test_find_optimal_threshold_invalid_beta():
    with pytest.raises(ValueError):
        find_optimal_threshold(y_true, y_probs, beta=0)


def test_find_optimal_threshold_mismatched_shapes():
    with pytest.raises(ValueError):
        find_optimal_threshold(y_true, y_probs[:-1])


def test_find_optimal_threshold_wrong_dtype():
    with pytest.raises(ValueError):
        find_optimal_threshold(y_true.astype(float), y_probs)


def test_find_optimal_threshold_non_float_probs():
    y_true = np.array([0, 1, 0, 1])
    y_probs = np.array([0, 1, 1, 0])  # Integers, not floats

    with pytest.raises(ValueError, match="must be an array of floats"):
        find_optimal_threshold(y_true, y_probs, beta=1.0)


def test_find_optimal_threshold_invalid_probs_gt_one():
    y_true = np.array([0, 1, 0, 1])
    y_probs = np.array([0.2, 0.8, 0.5, 1.2])  # Invalid (> 1)
    with pytest.raises(ValueError, match="y_probs.*outside"):
        find_optimal_threshold(y_true, y_probs)


def test_find_optimal_threshold_invalid_probs_lt_zero():
    y_true = np.array([0, 1, 1, 0])
    y_probs = np.array([0.3, -0.1, 0.6, 0.4])  # Invalid (< 0)
    with pytest.raises(ValueError, match="y_probs.*outside"):
        find_optimal_threshold(y_true, y_probs)


def test_plot_classification_report_valid(tmp_path):
    save_path = tmp_path / "test_classification_report.png"
    plot_classification_report(y_true, y_pred, title="Test Report", save_path=save_path)
    assert save_path.exists()


def test_plot_classification_report_mismatched_shapes():
    with pytest.raises(ValueError):
        plot_classification_report(y_true, y_pred[:-1])


def test_plot_classification_report_wrong_dtype():
    with pytest.raises(ValueError):
        plot_classification_report(y_true.astype(float), y_pred)


def test_plot_classification_report_bad_savepath():
    with pytest.raises(ValueError):
        plot_classification_report(y_true, y_pred, save_path=12345)


def test_plot_classification_report_no_save(monkeypatch):
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1])

    # Patch plt.show so it doesn't actually render a popup window
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)

    # This should run silently and hit the `else: plt.show()` block
    plot_classification_report(y_true, y_pred, save_path=None)


def test_plot_confusion_matrix_valid(tmp_path):
    save_path = tmp_path / "confusion_matrix.png"
    y_true = [0, 1, 0, 1]
    y_pred = [0, 1, 1, 1]
    plot_confusion_matrix(y_true, y_pred, title="Confusion", save_path=save_path)
    assert save_path.exists()


def test_plot_confusion_matrix_invalid_inputs():
    with pytest.raises(ValueError):
        plot_confusion_matrix("not_array", [1, 0])
    with pytest.raises(ValueError):
        plot_confusion_matrix([1, 0], "not_array")
    with pytest.raises(ValueError):
        plot_confusion_matrix([1, 0], [0])  # shape mismatch


def test_plot_confusion_matrix_non_array_like_inputs():
    y_true = 123  # Not array-like
    y_pred = [0, 1]
    with pytest.raises(ValueError, match="Inputs must be array-like."):
        plot_confusion_matrix(y_true, y_pred)

    y_true = [0, 1]
    y_pred = 456  # Not array-like
    with pytest.raises(ValueError, match="Inputs must be array-like."):
        plot_confusion_matrix(y_true, y_pred)


def test_plot_threshold_precision_recall_runs_and_saves(tmp_path):
    y_true = [0, 1, 0, 1]
    y_probs = [0.2, 0.8, 0.1, 0.9]
    threshold = 0.5
    save_path = tmp_path / "pr_curve.png"
    plot_threshold_precision_recall(
        y_true, y_probs, threshold, title="Test Plot", save_path=save_path
    )
    assert save_path.exists()


def test_plot_threshold_precision_recall_invalid_y_true_type():
    with pytest.raises(
        ValueError,
        match=re.escape("y_true must be array-like (not a string or bytes)."),
    ):
        plot_threshold_precision_recall("not_a_list", [0.5, 0.5], threshold=0.5)


def test_plot_threshold_precision_recall_invalid_y_probs_type():
    with pytest.raises(
        ValueError,
        match=re.escape("y_probs must be array-like (not a string or bytes)."),
    ):
        plot_threshold_precision_recall([0, 1], "not_probs", threshold=0.5)


def test_plot_threshold_precision_recall_length_mismatch():
    with pytest.raises(ValueError, match="must be the same length"):
        plot_threshold_precision_recall([0, 1, 0], [0.2, 0.8], threshold=0.5)


def test_plot_threshold_precision_recall_invalid_title_type():
    with pytest.raises(ValueError, match="title must be a string or None"):
        plot_threshold_precision_recall([0, 1], [0.2, 0.8], threshold=0.5, title=123)


def test_plot_threshold_precision_recall_invalid_threshold():
    with pytest.raises(ValueError, match="threshold must be a numeric value"):
        plot_threshold_precision_recall([0, 1], [0.2, 0.8], threshold="not_numeric")


def test_plot_threshold_precision_recall_invalid_save_path_type():
    with pytest.raises(
        ValueError, match="save_path must be a string, Path object, or None"
    ):
        plot_threshold_precision_recall(
            [0, 1], [0.2, 0.8], threshold=0.5, save_path=12345
        )


def test_plot_threshold_precision_recall_non_array_like_inputs():
    y_true = 123  # Not array-like
    y_pred = [0, 1]
    with pytest.raises(ValueError, match="y_true and y_probs must be array-like."):
        plot_threshold_precision_recall(y_true, y_pred, threshold=0.5, save_path=12345)

    y_true = [0, 1]
    y_pred = 456  # Not array-like
    with pytest.raises(ValueError, match="y_true and y_probs must be array-like."):
        plot_threshold_precision_recall(y_true, y_pred, threshold=0.5, save_path=12345)


def test_plot_threshold_precision_recall_default_title(monkeypatch):
    y_true = [0, 1]
    y_probs = [0.1, 0.9]

    # Patch plt.title to monitor the input
    captured_titles = []

    def mock_title(val, *args, **kwargs):
        captured_titles.append(val)

    monkeypatch.setattr("matplotlib.pyplot.title", mock_title)

    # Should trigger the else branch (default title)
    plot_threshold_precision_recall(y_true, y_probs, threshold=0.5, title=None)

    assert captured_titles[0] == "Precision and Recall vs. Threshold"


def test_plot_threshold_precision_recall_saves_plot(monkeypatch, tmp_path):
    y_true = [0, 1]
    y_probs = [0.2, 0.8]
    save_path = tmp_path / "test_plot.png"

    called = {"savefig": False}

    def mock_savefig(path, *args, **kwargs):
        called["savefig"] = True
        assert path == save_path

    monkeypatch.setattr("matplotlib.pyplot.savefig", mock_savefig)

    plot_threshold_precision_recall(y_true, y_probs, threshold=0.5, save_path=save_path)

    assert called["savefig"]


def test_plot_threshold_precision_recall_shows_plot(monkeypatch):
    y_true = [0, 1]
    y_probs = [0.4, 0.6]

    called = {"show": False}

    def mock_show():
        called["show"] = True

    monkeypatch.setattr("matplotlib.pyplot.show", mock_show)

    plot_threshold_precision_recall(y_true, y_probs, threshold=0.5)

    assert called["show"]


def test_plot_threshold_precision_recall_with_path(tmp_path, monkeypatch):
    y_true = [0, 1]
    y_probs = [0.3, 0.7]
    save_path = tmp_path / "plot.png"

    monkeypatch.setattr("matplotlib.pyplot.savefig", lambda p, *a, **k: None)
    plot_threshold_precision_recall(y_true, y_probs, threshold=0.5, save_path=save_path)


def test_plot_threshold_precision_recall_constant_probs(monkeypatch):
    y_true = [0, 1, 1]
    y_probs = [0.5, 0.5, 0.5]

    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    plot_threshold_precision_recall(y_true, y_probs, threshold=0.5)


def test_plot_precision_recall_curve_runs_without_error(tmp_path):
    y_true = [0, 1, 1, 0, 1]
    y_probs = [0.1, 0.9, 0.8, 0.2, 0.7]
    threshold = 0.5
    save_path = tmp_path / "pr_curve.png"

    plot_precision_recall_curve(
        y_true, y_probs, threshold, title="Test Curve", save_path=save_path
    )

    assert save_path.exists()


def test_plot_precision_recall_curve_threshold_accepts_python_float():
    y_true = [0, 1, 1]
    y_probs = [0.2, 0.8, 0.6]
    try:
        plot_precision_recall_curve(y_true, y_probs, threshold=0.5)
    except Exception:
        pytest.fail("Function raised an exception on float threshold")


def test_plot_precision_recall_curve_threshold_accepts_numpy_float():
    y_true = [0, 1, 1]
    y_probs = [0.2, 0.8, 0.6]
    try:
        plot_precision_recall_curve(y_true, y_probs, threshold=np.float32(0.5))
    except Exception:
        pytest.fail("Function raised an exception on np.float32 threshold")


def test_plot_precision_recall_curve_threshold_accepts_numpy_int():
    y_true = [0, 1, 1]
    y_probs = [0.2, 0.8, 0.6]
    try:
        plot_precision_recall_curve(y_true, y_probs, threshold=np.int32(0))
    except Exception:
        pytest.fail("Function raised an exception on np.int32 threshold")


def test_plot_precision_recall_curve_threshold_rejects_non_numeric():
    y_true = [0, 1, 1]
    y_probs = [0.2, 0.8, 0.6]
    with pytest.raises(ValueError, match="threshold must be a numeric value"):
        plot_precision_recall_curve(y_true, y_probs, threshold="not_a_number")


@pytest.mark.parametrize("ytype", [list, np.array, pd.Series])
def test_plot_precision_recall_curve_accepts_various_array_types(ytype, tmp_path):
    y_true = ytype([0, 1, 1, 0, 1])
    y_probs = ytype([0.1, 0.9, 0.8, 0.2, 0.7])
    threshold = 0.5

    plot_precision_recall_curve(y_true, y_probs, threshold)


def test_plot_precision_recall_curve_invalid_string_input_raises():
    with pytest.raises(ValueError, match="y_true must be array-like"):
        plot_precision_recall_curve("invalid", [0.1, 0.9], 0.5)

    with pytest.raises(ValueError, match="y_probs must be array-like"):
        plot_precision_recall_curve([0, 1], "invalid", 0.5)


def test_plot_precision_recall_curve_mismatched_lengths_raises():
    with pytest.raises(ValueError, match="must be the same length"):
        plot_precision_recall_curve([0, 1, 1], [0.2, 0.3], 0.5)


def test_plot_precision_recall_curve_invalid_threshold_type_raises():
    with pytest.raises(ValueError, match="threshold must be a numeric value"):
        plot_precision_recall_curve([0, 1], [0.2, 0.8], "not a number")


def test_plot_precision_recall_curve_invalid_title_type_raises():
    with pytest.raises(ValueError, match="title must be a string or None"):
        plot_precision_recall_curve([0, 1], [0.1, 0.9], 0.5, title=123)


def test_plot_precision_recall_curve_invalid_save_path_type_raises():
    with pytest.raises(ValueError, match="save_path must be"):
        plot_precision_recall_curve([0, 1], [0.1, 0.9], 0.5, save_path=12345)


def test_plot_precision_recall_curve_extreme_threshold_does_not_crash():
    y_true = [0, 1, 1, 0, 1]
    y_probs = [0.1, 0.2, 0.3, 0.4, 0.5]
    # Threshold beyond max(y_probs)
    plot_precision_recall_curve(y_true, y_probs, threshold=1.5)
    plot_precision_recall_curve(y_true, y_probs, threshold=-0.1)


def test_plot_precision_recall_curve_y_true_or_y_probs_without_len_raises():
    class NoLen:
        def __init__(self, values):
            self.values = values

    y_true = NoLen([0, 1])
    y_probs = [0.1, 0.9]

    with pytest.raises(ValueError, match="y_true and y_probs must be array-like"):
        plot_precision_recall_curve(y_true, y_probs, 0.5)

    y_true = [0, 1]
    y_probs = NoLen([0.1, 0.9])

    with pytest.raises(ValueError, match="y_true and y_probs must be array-like"):
        plot_precision_recall_curve(y_true, y_probs, 0.5)


def test_plot_shap_summary(tmp_path):
    # Prepare dummy data
    X = pd.DataFrame({"age": [50, 60], "bmi": [30, 32], "exercise": [1, 0]})
    y = [1, 0]

    model = xgb.XGBClassifier(n_estimators=2, eval_metric="logloss")
    model.fit(X, y)

    explainer = shap.Explainer(model)
    shap_vals = explainer(X)

    save_path = tmp_path / "shap_plot.png"

    # Should not raise errors
    plot_shap_summary(shap_vals, X, save_path=save_path, show=False)

    # Check that file was saved
    assert save_path.exists()


def test_plot_shap_summary_raises_on_not_dataframe(tmp_path):
    # Prepare dummy data
    X = pd.DataFrame({"age": [50, 60], "bmi": [30, 32], "exercise": [1, 0]})
    y = [1, 0]

    model = xgb.XGBClassifier(n_estimators=2, eval_metric="logloss")
    model.fit(X, y)

    explainer = shap.Explainer(model)
    shap_vals = explainer(X)

    save_path = tmp_path / "shap_plot.png"

    # new_name only needed for recode_missing
    with pytest.raises(TypeError, match="X must be a pandas DataFrame."):
        plot_shap_summary(shap_vals, "not a dataframe", save_path=save_path, show=False)


def test_plot_shap_summary_raises_on_not_shap_vals(tmp_path):
    # Prepare dummy data
    X = pd.DataFrame({"age": [50, 60], "bmi": [30, 32], "exercise": [1, 0]})
    y = [1, 0]

    save_path = tmp_path / "shap_plot.png"

    # new_name only needed for recode_missing
    with pytest.raises(
        TypeError, match="shap_values must be a shap.Explanation object."
    ):
        plot_shap_summary("not shap fals", X, save_path=save_path, show=False)


def test_plot_shap_summary_saves_file(tmp_path):
    # Create dummy data
    X = pd.DataFrame({"feature1": np.random.rand(100), "feature2": np.random.rand(100)})
    y = np.random.randint(0, 2, size=100)

    # Train a minimal XGBoost model
    model = xgb.XGBClassifier(n_estimators=2, eval_metric="logloss", random_state=42)
    model.fit(X, y)

    explainer = shap.Explainer(model)
    shap_vals = explainer(X)

    # Define output path
    save_path = tmp_path / "shap_plot.png"

    # Call function
    plot_shap_summary(shap_vals, X, save_path=save_path)

    # Assert the file was saved
    assert save_path.exists()
    assert save_path.stat().st_size > 0
