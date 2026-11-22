"""TEST step. OWNER: A.

Evaluates every saved model on data/processed/test.csv.
Run as: python -m src.test   (from the repo root; plain `python src/test.py` clashes with Python's built-in `test` module)

Never report accuracy alone: only ~5% of ads are fraudulent. Focus on precision, recall,
F1, false-positive rate and PR-AUC.
"""
import pandas as pd

from src import settings
from src.prepare import load_train_test


def load_model(featureset: str, algo: str):
    """joblib.load(settings.model_path(featureset, algo))."""
    # TODO
    raise NotImplementedError


def select_input_columns(df: pd.DataFrame, featureset: str):
    """Return the right X: text -> df[settings.TEXT_COL], metadata -> df[settings.METADATA_COLS]."""
    # TODO
    raise NotImplementedError


def evaluate_model(model, X, y, threshold: float = settings.DEFAULT_THRESHOLD) -> dict:
    """Return a dict with: precision, recall, f1, false_positive_rate, pr_auc,
    and confusion matrix counts (tn, fp, fn, tp).

    false_positive_rate = fp / (fp + tn): the share of legitimate ads wrongly flagged.
    """
    # TODO: predict_proba, apply threshold, sklearn.metrics
    raise NotImplementedError


def evaluate_all_models() -> pd.DataFrame:
    """Evaluate all 8 models (settings.FEATURE_SETS x settings.ALGOS).
    Return one row per model and save to settings.RESULTS_CSV."""
    # TODO
    raise NotImplementedError


def plot_pr_curves(results: pd.DataFrame) -> None:
    """Precision-recall curves: text vs metadata models. Save to settings.FIGURES_DIR."""
    # TODO
    raise NotImplementedError


def plot_confusion_matrix(model, X, y, name: str) -> None:
    """Save a confusion-matrix plot for one model to settings.FIGURES_DIR."""
    # TODO
    raise NotImplementedError


if __name__ == "__main__":
    results = evaluate_all_models()
    print(results.to_string())
    plot_pr_curves(results)
