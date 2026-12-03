import os
import sys

project_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_folder)

from src.clean_job import clean_job


def predict_job(job):
    job_table = clean_job(job)

    return label, probability_fake