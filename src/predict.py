"""PREDICT step. OWNER: K.

The ONLY file the web app talks to.
"""
from src import settings
from src.clean import clean_text
from src.why_flagged import explain_prediction

_MODEL = None  # loaded once, reused


def load_text_model():
    """Load models/text_logreg.joblib on first call and cache it in _MODEL."""
    # TODO: joblib.load(settings.model_path("text", "logreg"))
    raise NotImplementedError


def predict(text: str, threshold: float = settings.DEFAULT_THRESHOLD) -> tuple[float, str, list[tuple[str, float]]]:
    """Score one pasted job ad.

    Returns (probability, label, top_factors) where
      probability: float in [0, 1], risk score from predict_proba
      label: "Flagged for further checking" or "No strong warning signs"
      top_factors: list of (word, contribution) from why_flagged.explain_prediction
    Wording matters: never say an employer is fake, only that the ad is flagged.
    """
    # TODO: clean_text -> model.predict_proba -> compare to threshold -> explain
    raise NotImplementedError


def predict_placeholder(text: str, threshold: float = settings.DEFAULT_THRESHOLD):
    """Stand-in with the same return shape so the app can be built before models exist.
    Delete once predict() works."""
    return 0.5, "Flagged for further checking", [("wire transfer", 0.4), ("experience", -0.2)]
