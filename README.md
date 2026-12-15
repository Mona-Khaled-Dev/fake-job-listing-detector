# Fake Job Listing Detector

CS366 Introduction to AI course project. We train machine learning models to tell real job postings from fake (scam) ones, compare them, and use them in a small web app.

## Dataset

[Real or Fake Job Posting Prediction (EMSCAD)](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) from Kaggle. It has 17,880 job postings, and 866 of them (4.8%) are labelled fake in the `fraudulent` column. Each posting has free text (title, company profile, description, requirements, benefits), categories (employment type, experience, education, industry, function, location) and yes/no flags (remote, company logo, screening questions).

Put the CSV at `data/raw/fake_job_postings.csv`.

## Project structure

```
fake-job-listing-detector/
├── app/web_app.py            Streamlit web app (check a job, data charts, model comparison)
├── data/
│   ├── raw/                  original dataset
│   └── processed/            output of clean.py (x/y train and test CSVs)
├── models/
│   ├── decision_tree/        train.py, test.py, predict.py
│   ├── k_means/              train.py, test.py, predict.py
│   ├── naive_bayes/          train.py, test.py, predict.py
│   ├── neural_network/       train.py, test.py, predict.py
│   └── compare.py            scores every model on the same test set -> models/comparison.csv
├── src/
│   ├── clean.py              cleans the dataset and splits it into train and test
│   └── clean_job.py          cleans a single posting the same way, for predict.py
├── run_all.py                runs every step in order
└── requirements.txt
```

## Setup

```
python -m venv .venv
.venv\Scripts\activate        (Windows)   or   source .venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
```

## How to run

Run everything (clean the data, train and test every model, then compare them):

```
python run_all.py
```

Each script uses paths relative to its own folder, so to run a single step, run it from that folder (for example `cd models/naive_bayes` then `python train.py`). `run_all.py` does this for you. The `test.py` files open charts in a window, so close each one to let the next step continue.

Start the web app:

```
python app/web_app.py
```

To rescore all models after retraining one, run `python compare.py` from the `models` folder. The web app reads its output.

## Preprocessing (src/clean.py)

1. Drop `job_id`, plus `salary_range` and `department` because most of their values are missing.
2. Drop duplicate rows.
3. Add `has_company_profile` (1 if the posting has a company profile).
4. Fill missing categories with `Unknown`, and keep only the country from `location`.
5. Join title, company profile, description, requirements and benefits into one `text` column.
6. Split into 80% train and 20% test (`random_state=0`, stratified so both parts have the same share of fake postings).

The models turn `text` into numbers with TF-IDF and the categories with one-hot encoding.

## Models

| Model | Features | Tuning |
|---|---|---|
| Decision tree | text + categories + yes/no flags | grid search over depth, split and leaf size, 3-fold CV |
| Neural network (MLP) | text + categories + yes/no flags | hidden layer sizes, 3-fold CV |
| Naive Bayes (multinomial) | text only (single words and word pairs) | none yet |
| K-Means (2 clusters) | text only | none yet (unsupervised) |

## Results

From `models/compare.py` on the same test set (3,518 postings):

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Neural network | 0.983 | 0.878 | 0.754 | **0.811** | **0.985** |
| Decision tree | 0.969 | 0.674 | 0.702 | 0.688 | 0.842 |
| Naive Bayes | 0.840 | 0.210 | 0.830 | 0.335 | 0.930 |
| K-Means | 0.837 | 0.144 | 0.474 | 0.221 | 0.730 |
| Always "real" (baseline) | 0.951 | 0.000 | 0.000 | 0.000 | 0.500 |

Only about 5% of postings are fake, so a model that always says "real" is already 95% accurate. That is why F1 and ROC AUC matter more than accuracy here. The neural network does best. Naive Bayes catches the most fake postings (highest recall) but also flags many real ones.

K-Means currently trains on data that includes the test rows, so its score is not a fair test yet.

## Web app

Start it with `python app/web_app.py`. It opens in the browser with three tabs:

- **Check a job**: fill in a posting (or load the scam or real example). Every trained model gives its verdict and its chance of fake, the majority decides the overall verdict, and common warning signs are listed (for example no company profile or no logo).
- **Data charts**: total postings and the fake share, then the fake rate by warning sign, by employment type and by country (bars above the 4.8% average are red), and the missing values per column, with the columns clean.py drops marked.
- **Model comparison**: the scores from `models/comparison.csv` in one table with the best score per column marked, the best model by F1, an F1 chart, and what each metric means.

The sidebar has a light/dark mode switch, which keeps you on the tab you were on. A model whose `.joblib` files are missing shows as "not ready" and is skipped, so the app runs even before every model is trained.

## References

- Vidros, S., Kolias, C., Kambourakis, G., & Akoglu, L. (2017). Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset. *Future Internet*, 9(1), 6.
- Kaggle dataset: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- scikit-learn: https://scikit-learn.org
- Streamlit: https://streamlit.io
