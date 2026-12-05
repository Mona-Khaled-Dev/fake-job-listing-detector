import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA

df = pd.read_csv('../../data/processed/clean_data.csv')

real_jobs = df[df['fraudulent'] == 0]
fake_jobs = df[df['fraudulent'] == 1]

real_jobs_sampled = real_jobs.sample(n=len(fake_jobs), random_state=42)
# Combine them back
balanced_df = pd.concat([real_jobs_sampled, fake_jobs])

X = balanced_df.drop('fraudulent', axis=1) # We drop Y because K-Means is unsupervised and doesn't use labels for training

vectorizer = TfidfVectorizer(max_features=2000) # 2000 features to reduce noise
X_vectorized = vectorizer.fit_transform(X['text'].fillna(''))

# let's say we want 2 clusters: fraudulent vs legit
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_vectorized.toarray())

kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X_pca)

joblib.dump(kmeans, 'kmeans_model.joblib')
joblib.dump(vectorizer, 'kmeans_vectorizer.joblib')
joblib.dump(pca, 'kmeans_pca.joblib')
print("K-Means trained and saved!")