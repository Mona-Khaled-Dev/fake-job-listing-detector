import os
import sys
import joblib
from scipy.sparse import hstack

project_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_folder)

from src.clean_job import clean_job


this_folder = os.path.dirname(os.path.abspath(__file__))
models_folder = os.path.dirname(this_folder)


def load_file(name):
    """Look for a saved file here first, then in the other model folders."""
    candidates = [os.path.join(this_folder, name)]
    for folder in ['neural_network', 'naive_bayes']:
        candidates.append(os.path.join(models_folder, folder, name))
    for path in candidates:
        if os.path.exists(path):
            return joblib.load(path)
    raise FileNotFoundError(f'{name} not found. Looked in: {candidates}')


tree = joblib.load(os.path.join(this_folder, 'model.joblib'))
text_encoder = load_file('text_encoder.joblib')
category_encoder = load_file('category_encoder.joblib')

category_columns = ['employment_type', 'required_experience', 'required_education',
                    'industry', 'function', 'country']
binary_columns = ['telecommuting', 'has_company_logo', 'has_questions', 'has_company_profile']


def predict_job(job):
    job_table = clean_job(job)

    job_text = text_encoder.transform(job_table['text'])
    job_categories = category_encoder.transform(job_table[category_columns])
    job_binary = job_table[binary_columns].values
    job_encoded = hstack([job_text, job_categories, job_binary], format='csr')

    prediction = tree.predict(job_encoded)[0]
    probability_fake = tree.predict_proba(job_encoded)[0, 1]

    if prediction == 1:
        label = 'fake'
    else:
        label = 'real'
    return label, round(float(probability_fake), 3)


if __name__ == '__main__':
    suspicious_job = {
        'title': 'Data Entry Clerk - Work From Home - Earn $5000/week',
        'description': 'No experience needed! Earn money fast from home. '
                       'Send your bank details and a small registration fee to get started.',
        'location': 'US, TX, Houston',
        'telecommuting': 1,
        'has_company_logo': 0,
        'has_questions': 0,
    }

    normal_job = {
        'title': 'Junior Software Engineer',
        'company_profile': 'We are a 200-person fintech company building payment systems for banks in Europe.',
        'description': 'You will join the backend team working on our Python and PostgreSQL services, '
                       'write tests and take part in code reviews.',
        'requirements': 'BSc in Computer Science or similar. Experience with Python and SQL.',
        'benefits': 'Private health insurance, 25 days holiday, learning budget.',
        'location': 'GB, LND, London',
        'employment_type': 'Full-time',
        'required_experience': 'Entry level',
        'required_education': "Bachelor's Degree",
        'industry': 'Financial Services',
        'function': 'Engineering',
        'telecommuting': 0,
        'has_company_logo': 1,
        'has_questions': 1,
    }

    print('suspicious job:', predict_job(suspicious_job))
    print('normal job    :', predict_job(normal_job))
