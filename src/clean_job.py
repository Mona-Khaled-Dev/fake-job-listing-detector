import pandas as pd


def clean_job(job):
    company_profile = job.get('company_profile') or ''

    text = ((job.get('title') or '') + ' ' + company_profile + ' '
            + (job.get('description') or '') + ' ' + (job.get('requirements') or '') + ' '
            + (job.get('benefits') or ''))

    location = job.get('location') or 'Unknown'
    country = location.split(',')[0]

    cleaned_job = {
        'telecommuting': int(job.get('telecommuting') or 0),
        'has_company_logo': int(job.get('has_company_logo') or 0),
        'has_questions': int(job.get('has_questions') or 0),
        'has_company_profile': 1 if company_profile != '' else 0,
        'employment_type': job.get('employment_type') or 'Unknown',
        'required_experience': job.get('required_experience') or 'Unknown',
        'required_education': job.get('required_education') or 'Unknown',
        'industry': job.get('industry') or 'Unknown',
        'function': job.get('function') or 'Unknown',
        'country': country,
        'text': text,
    }
    return pd.DataFrame([cleaned_job])