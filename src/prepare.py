"""PREPARE step. OWNER: M.

(1) Stratified train/test split saved to data/processed/.
(2) Feature builders (TF-IDF for text, scaled/encoded columns for metadata).

Builders are returned UNFITTED; train.py puts them inside a Pipeline so they are
fitted on training data only (no test leakage).
Run as: python -m src.prepare
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from src import settings
from src.clean import clean_dataframe


def split_and_save() -> None:
    """Clean the data, do a STRATIFIED split on settings.TARGET
    (test_size=settings.TEST_SIZE, random_state=settings.RANDOM_STATE),
    and write settings.TRAIN_CSV / settings.TEST_CSV.
    Stratified matters: only ~5% of ads are fraudulent, so both files must keep that ratio."""
    # TODO: clean_dataframe(), train_test_split(stratify=...), to_csv
    raise NotImplementedError


def load_train_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read train.csv and test.csv. Used by train.py, test.py and find_fraud_patterns.py.
    Remember to fill NaN in settings.TEXT_COL with '' after reading."""
    # TODO
    raise NotImplementedError


def make_text_features() -> TfidfVectorizer:
    """Return an unfitted TfidfVectorizer for the text feature set.

    Suggested start: stop_words='english', ngram_range=(1, 2), min_df=5, max_features=20000.
    """
    # TODO
    raise NotImplementedError


def make_metadata_features() -> ColumnTransformer:
    """Return an unfitted ColumnTransformer for the metadata feature set.

    - settings.NUMERIC_COLS     -> MinMaxScaler (NOT StandardScaler: Naive Bayes needs non-negative values)
    - settings.CATEGORICAL_COLS -> OneHotEncoder(handle_unknown='ignore', min_frequency=20)
      (industry and country have many rare values; min_frequency groups the rare ones together)
    """
    # TODO
    raise NotImplementedError


if __name__ == "__main__":
    split_and_save()
