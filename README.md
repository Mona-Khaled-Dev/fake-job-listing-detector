# Fake Job Posting Detector

Flags online job ads for further checking using patterns learned from historical postings (EMSCAD dataset).
It does NOT establish whether an employer is trustworthy; it only raises a risk flag.

## Setup

    pip install -r requirements.txt

Download fake_job_postings.csv from
https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
and place it in data/raw/. Data and models are not committed to git.

## Pipeline (run from the repo root)

    python -m src.clean                  # sanity check of cleaning
    python -m src.prepare                # split -> data/processed/train.csv, test.csv
    python -m src.train                  # 4 algorithms x 2 feature sets -> models/
    python -m src.test                   # evaluate all models -> reports/results.csv + figures
    python -m src.find_fraud_patterns    # clusters + topics -> reports/figures
    streamlit run app/web_app.py         # interactive app

## Ownership (nobody edits another person's file; ask the owner)

- M: src/settings.py, src/clean.py, src/prepare.py, src/find_fraud_patterns.py
- A: src/train.py, src/test.py
- K: src/why_flagged.py, src/predict.py, app/web_app.py

## Contracts

- prepare.py writes train.csv / test.csv with columns: text, settings.METADATA_COLS, fraudulent.
- Every saved model is an sklearn Pipeline with steps named settings.FEATURE_STEP and settings.CLASSIFIER_STEP,
  saved as models/<featureset>_<algo>.joblib (e.g. models/text_logreg.joblib).
- predict(text) -> (probability, label, top_factors).
