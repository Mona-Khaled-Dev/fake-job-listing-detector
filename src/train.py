"""TRAIN step. OWNER: A.

Trains 4 algorithms x 2 feature sets = 8 models and saves each as a full Pipeline:
    Pipeline([(settings.FEATURE_STEP, <feature builder>), (settings.CLASSIFIER_STEP, <classifier>)])
to settings.model_path(featureset, algo).
Run as: python -m src.train
"""
from sklearn.pipeline import Pipeline

from src import settings
from src.prepare import load_train_test, make_metadata_features, make_text_features


def make_classifier(algo: str):
    """Return an unfitted classifier for one of settings.ALGOS.

    - "logreg": LogisticRegression(class_weight="balanced", max_iter=1000)
    - "nb":     MultinomialNB()   (no class_weight option; consider priors / threshold tuning)
    - "rf":     RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=settings.RANDOM_STATE)
    - "svm":    LinearSVC(class_weight="balanced") wrapped in CalibratedClassifierCV
                so it can output probabilities
    """
    # TODO
    raise NotImplementedError


def build_pipeline(featureset: str, algo: str) -> Pipeline:
    """Combine the right feature builder from prepare.py (settings.FEATURE_SETS) with make_classifier(algo).
    Step names MUST be settings.FEATURE_STEP and settings.CLASSIFIER_STEP; why_flagged.py relies on them."""
    # TODO
    raise NotImplementedError


def train_all_models() -> None:
    """Load train data, fit all 8 pipelines on (X, y), save with joblib.dump.

    X is df[settings.TEXT_COL] for "text" and df[settings.METADATA_COLS] for "metadata".
    y is df[settings.TARGET].
    """
    # TODO: load_train_test(), loop, fit, joblib.dump(..., settings.model_path(fs, algo))
    raise NotImplementedError


# TODO (extensions, after the baseline works):
# - threshold tuning on a validation split
# - SMOTE / undersampling comparison (imblearn) vs class_weight
# - combined text + metadata model

if __name__ == "__main__":
    train_all_models()
