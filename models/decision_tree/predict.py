import os
import sys

import joblib

project_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_folder)

from src.clean_job import clean_job

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.joblib")
model = joblib.load(MODEL_PATH)


def predict_job(job):
    job_table = clean_job(job)

    # Make sure the columns match what the model was trained on (same names, same order)
    job_table = job_table.reindex(columns=model.feature_names_in_, fill_value=0)

    label = int(model.predict(job_table)[0])
    probability_fake = float(model.predict_proba(job_table)[0][1])

    return label, probability_fake


if __name__ == "__main__":
    # Quick manual test: replace with a real example in whatever format clean_job expects
    sample_job = {"title": "Data Entry Clerk", "description": "Earn $5000 weekly from home, no experience needed"}
    label, probability_fake = predict_job(sample_job)
    print("Label:", label, "| Probability fake:", round(probability_fake, 4))
