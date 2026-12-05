import os
import sys
import joblib
import pandas as pd

project_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
model_folder = os.path.join(project_folder, 'models', 'naive_bayes')
sys.path.append(model_folder)

from src.clean_job import clean_job

naive_bayes = joblib.load(os.path.join(model_folder, 'nb_model.joblib'))
vectorizer = joblib.load(os.path.join(model_folder, 'nb_vectorizer.joblib'))

def predict_job(job_dict):

    # Combine them just like clean.py did to ensure consistency with the training data
    combined_text = (
        str(job_dict.get('title', '')) + ' ' +
        str(job_dict.get('company_profile', '')) + ' ' +
        str(job_dict.get('description', '')) + ' ' +
        str(job_dict.get('requirements', '')) + ' ' +
        str(job_dict.get('benefits', ''))
            
        )
    
    # Vectorize
    new_job_vec = vectorizer.transform([combined_text])
    
    # Predict
    prediction = naive_bayes.predict(new_job_vec)[0]
    probability = naive_bayes.predict_proba(new_job_vec)[0][1] # Probability of being fake
    
    # Convert 0/1 to text
    label = 'fake' if prediction == 1 else 'real'
    
    return label, probability