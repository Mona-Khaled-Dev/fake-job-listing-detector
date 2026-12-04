from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.tree import plot_tree

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


def main():
    X_test = pd.read_csv(DATA / "x_test.csv")
    y_test = pd.read_csv(DATA / "y_test.csv")["fraudulent"]
    model = joblib.load(MODEL_PATH)

    y_pred = model.predict(X_test)
    print("Test accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print(classification_report(y_test, y_pred))

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
    plt.title("Decision Tree - Confusion Matrix")
    plt.show()

    # Top 15 most important features
    importances = (
        pd.Series(model.feature_importances_, index=X_test.columns)
        .sort_values(ascending=False)
        .head(15)
    )
    print("\nTop features:\n", importances)

    plt.figure(figsize=(20, 10))
    plot_tree(model, max_depth=3, feature_names=X_test.columns,
              class_names=["real", "fake"], filled=True, fontsize=8)
    plt.show()


if __name__ == "__main__":
    main()
