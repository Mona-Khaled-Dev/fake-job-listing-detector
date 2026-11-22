"""CLEAN step. OWNER: M.

Raw CSV in, one tidy dataframe out. No splitting and no model code here.
Run as: python -m src.clean

Facts about the raw data (17,880 rows, 866 fraudulent):
- Many columns are mostly empty (salary_range 84%, department 65%, benefits 40%, company_profile 18%).
- 281 rows are duplicates apart from job_id. Drop them BEFORE splitting, otherwise the same
  ad can land in both train and test and inflate your scores.
- One ad (job_id 17514) has no description.
"""
import pandas as pd

from src import settings


def load_raw() -> pd.DataFrame:
    """Read settings.RAW_CSV into a dataframe."""
    # TODO: pd.read_csv(settings.RAW_CSV)
    raise NotImplementedError


def add_missing_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 0/1 column `missing_<col>` for each col in settings.COLUMNS_TO_FLAG_IF_MISSING.

    Emptiness itself is a signal (fake ads often skip the company profile),
    so create the flags BEFORE filling missing values.
    """
    # TODO
    raise NotImplementedError


def add_country(df: pd.DataFrame) -> pd.DataFrame:
    """Create settings.COUNTRY_COL from settings.LOCATION_COL.

    Raw location looks like "US, NY, New York" or "NZ, , Auckland": take the text before
    the first comma. Empty locations (346 rows) become "" and are set to 'unknown' later.
    """
    # TODO: df[location].str.split(",").str[0].str.strip()
    raise NotImplementedError


def clean_text(s: str) -> str:
    """Lowercase, strip HTML tags and URLs, collapse whitespace."""
    # TODO: regex for <...> tags, http(s):// links, extra spaces
    raise NotImplementedError


def build_text(df: pd.DataFrame) -> pd.DataFrame:
    """Fill NaN in settings.RAW_TEXT_COLS with '', join them into settings.TEXT_COL,
    clean it with clean_text, and add settings.LENGTH_COLS (text_length, word_count)."""
    # TODO
    raise NotImplementedError


def fill_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Fill NaN and empty strings in settings.CATEGORICAL_COLS with 'unknown'."""
    # TODO
    raise NotImplementedError


def clean_dataframe() -> pd.DataFrame:
    """Full cleaning pipeline: load -> drop duplicates -> flags -> country -> text -> categoricals.

    Returns a dataframe containing settings.TEXT_COL, settings.METADATA_COLS and settings.TARGET.
    Drop settings.ID_COL, and drop duplicate rows (ignoring job_id) before anything else.
    """
    # TODO: chain the functions above
    raise NotImplementedError


if __name__ == "__main__":
    df = clean_dataframe()
    print(df.shape)
    print(df[settings.TARGET].value_counts())
