import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv('../../data/processed/clean_data.csv')

real_jobs = df[df['fraudulent'] == 0]
fake_jobs = df[df['fraudulent'] == 1]

real_jobs_sampled = real_jobs.sample(n=len(fake_jobs), random_state=42)
# Combine them back
balanced_df = pd.concat([real_jobs_sampled, fake_jobs])

X = balanced_df.drop('fraudulent', axis=1) # We drop Y because K-Means is unsupervised and doesn't use labels for training

vectorizer = TfidfVectorizer(max_features=2000) # 2000 features to reduce noise
X_vectorized = vectorizer.fit_transform(X['text'].fillna(''))

kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X_vectorized)

joblib.dump(kmeans, 'kmeans_model.joblib')
joblib.dump(vectorizer, 'kmeans_vectorizer.joblib')
print("K-Means trained and saved!")