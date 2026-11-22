"""FIND FRAUD PATTERNS (the unsupervised part). OWNER: M.

Only needs data/processed/ (run prepare.py first). Independent of the supervised models.
Run as: python -m src.find_fraud_patterns
"""
import pandas as pd

from src import settings
from src.prepare import load_train_test, make_text_features


def cluster_ads(df: pd.DataFrame, n_clusters: int = 8):
    """TF-IDF -> TruncatedSVD (~100 dims) -> KMeans.
    Return cluster labels. Compute the fraud rate inside each cluster to see
    whether fraudulent ads cluster together (labels are NOT used for clustering,
    only to interpret the result)."""
    # TODO
    raise NotImplementedError


def plot_clusters(df: pd.DataFrame, labels) -> None:
    """2D scatter (SVD or PCA) coloured by cluster and by true label.
    Save to settings.FIGURES_DIR."""
    # TODO
    raise NotImplementedError


def find_fraud_topics(df: pd.DataFrame, n_topics: int = 5, n_words: int = 10) -> dict:
    """Fit NMF (or LDA) on ONLY the fraudulent ads and return the top words per topic.
    This answers 'what do fraudulent ads have in common?'."""
    # TODO
    raise NotImplementedError


def compare_fraud_vs_legit(df: pd.DataFrame) -> pd.DataFrame:
    """Compare fraudulent vs legitimate ads on metadata: share missing company profile,
    share with logo, average text length, most common countries and employment types, etc.
    Return a summary table and save a bar chart."""
    # TODO
    raise NotImplementedError


if __name__ == "__main__":
    train, _ = load_train_test()
    labels = cluster_ads(train)
    plot_clusters(train, labels)
    print(find_fraud_topics(train))
    print(compare_fraud_vs_legit(train))
