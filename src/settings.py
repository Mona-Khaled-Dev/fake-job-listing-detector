"""Shared paths, column names and settings. OWNER: M.

Everyone imports from here. Never hard-code a path or column name in another file;
ask M to add it.

The raw CSV (fake_job_postings.csv) has 18 columns:
job_id, title, location, department, salary_range, company_profile, description,
requirements, benefits, telecommuting, has_company_logo, has_questions,
employment_type, required_experience, required_education, industry, function, fraudulent
"""
from pathlib import Path

# ---- Paths ----
ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "fake_job_postings.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
RESULTS_CSV = ROOT / "reports" / "results.csv"

# ---- Reproducibility ----
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---- Columns ----
ID_COL = "job_id"              # dropped in clean.py, never used as a feature
TARGET = "fraudulent"          # 1 = fraudulent, 0 = legitimate
TEXT_COL = "text"              # merged + cleaned text built in clean.py
RAW_TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]

LOCATION_COL = "location"      # raw values look like "US, NY, New York" (3,105 distinct)
COUNTRY_COL = "country"        # built in clean.py: first part of location (91 distinct)

BINARY_COLS = ["telecommuting", "has_company_logo", "has_questions"]
CATEGORICAL_COLS = [
    "employment_type", "required_experience", "required_education",
    "industry", "function", COUNTRY_COL,
]
# clean.py creates a "missing_<col>" flag (1 if empty) for each of these.
# company_profile is the strongest: ~18% of ads are fraudulent when it is empty vs ~2% when present.
COLUMNS_TO_FLAG_IF_MISSING = ["company_profile", "salary_range", "department", "requirements", "benefits"]
MISSING_FLAG_COLS = [f"missing_{c}" for c in COLUMNS_TO_FLAG_IF_MISSING]
LENGTH_COLS = ["text_length", "word_count"]
NUMERIC_COLS = BINARY_COLS + MISSING_FLAG_COLS + LENGTH_COLS
METADATA_COLS = NUMERIC_COLS + CATEGORICAL_COLS

# ---- Model contract (shared by prepare/train/test/why_flagged/predict) ----
FEATURE_SETS = ["text", "metadata"]
ALGOS = ["logreg", "nb", "rf", "svm"]
FEATURE_STEP = "features"        # name of the feature-building step in every saved Pipeline
CLASSIFIER_STEP = "classifier"   # name of the classifier step
DEFAULT_THRESHOLD = 0.5          # probability above which an ad is flagged


def model_path(featureset: str, algo: str) -> Path:
    """Where a trained model lives, e.g. models/text_logreg.joblib."""
    return MODELS_DIR / f"{featureset}_{algo}.joblib"
