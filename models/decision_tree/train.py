from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


def main():
    X_train = pd.read_csv(DATA / "x_train.csv")
    y_train = pd.read_csv(DATA / "y_train.csv")["fraudulent"]

    # Fake job listings are usually a minority class, so balance the weights
    # and tune on F1 rather than plain accuracy.
    param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [5, 10, 20, None],
        "min_samples_split": [2, 10, 20],
        "min_samples_leaf": [1, 2, 5],
    }
    grid = GridSearchCV(
        DecisionTreeClassifier(class_weight="balanced", random_state=42),
        param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    model = grid.best_estimator_
    print("Best parameters:", grid.best_params_)
    print("Best CV F1:", round(grid.best_score_, 4))
    print("Train F1:", round(f1_score(y_train, model.predict(X_train)), 4))

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
