"""WHY FLAGGED: which words pushed an ad's score up or down. OWNER: K.

Works on the text + Logistic Regression model.
Depends on the pipeline contract: steps named settings.FEATURE_STEP and settings.CLASSIFIER_STEP.
"""
from sklearn.pipeline import Pipeline

from src import settings


def explain_prediction(pipeline: Pipeline, text: str, top_n: int = 8) -> list[tuple[str, float]]:
    """Return the top_n (word, contribution) pairs for one cleaned ad.

    contribution = tfidf_value_of_word_in_this_ad * logistic_regression_coefficient_for_word
    Positive -> pushes towards "fraudulent", negative -> towards "legitimate".
    Sort by absolute value and keep only words that actually appear in the ad.

    Hint: vectorizer = pipeline.named_steps[settings.FEATURE_STEP]
          classifier = pipeline.named_steps[settings.CLASSIFIER_STEP]
          vectorizer.get_feature_names_out(), classifier.coef_[0]
    """
    # TODO
    raise NotImplementedError


def top_words_overall(pipeline: Pipeline, n: int = 20) -> dict:
    """Return {'fraud': [...], 'legit': [...]}: the n words with the largest positive and
    negative coefficients overall. Useful for the report."""
    # TODO
    raise NotImplementedError
