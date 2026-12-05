import os
import joblib

project_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
model_folder = os.path.join(project_folder, 'models', 'k_means')

kmeans = joblib.load(os.path.join(model_folder, 'kmeans_model.joblib'))
vectorizer = joblib.load(os.path.join(model_folder, 'kmeans_vectorizer.joblib'))
pca = joblib.load(os.path.join(model_folder, 'kmeans_pca.joblib'))

def predict_job(job_dict):

    # Combine text fields just like clean.py did for consistency with the training data
    combined_text = (
        str(job_dict.get('title', '')) + ' ' +
        str(job_dict.get('company_profile', '')) + ' ' +
        str(job_dict.get('description', '')) + ' ' +
        str(job_dict.get('requirements', '')) + ' ' +
        str(job_dict.get('benefits', ''))
    )
    
    # Vectorize and apply PCA
    vec = vectorizer.transform([combined_text])
    vec_pca = pca.transform(vec.toarray())
    
    # Predict
    prediction = kmeans.predict(vec_pca)[0]

    if prediction == 1:
        return 'fake', 1.0 # We return 1.0 because we can't get a probability
    else:
        return 'real', 0.0