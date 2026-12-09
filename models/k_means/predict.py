import os
import joblib

project_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
model_folder = os.path.join(project_folder, 'models', 'k_means')

kmeans = joblib.load(os.path.join(model_folder, 'kmeans_model.joblib'))
vectorizer = joblib.load(os.path.join(model_folder, 'kmeans_vectorizer.joblib'))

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

    # Calculates distances to cluster centers
    distances = kmeans.transform(vec)[0]
    # The closer to Cluster 1 (Fake), the higher the probability
    dist_to_real = distances[0]
    dist_to_fake = distances[1]

    # If the distance to the fake cluster is 0, it's definitely fake. Otherwise, we calculate a probability based on the distances
    if dist_to_fake == 0:
        probability = 1.0
    else:
        # This formula turns distances into a 0.0 - 1.0 score
        probability = dist_to_real / (dist_to_real + dist_to_fake)

    # Determines the label based on the closest cluster
    prediction = kmeans.predict(vec)[0]
    label = 'fake' if prediction == 1 else 'real'

    if label == 'real' and probability > 0.5:
        label = 'fake'
    elif label == 'fake' and probability < 0.5:
        label = 'real'

    return label, float(probability)