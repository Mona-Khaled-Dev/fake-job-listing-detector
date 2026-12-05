import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

df = pd.read_csv('../../data/processed/clean_data.csv')
X_train = pd.read_csv('../../data/processed/X_train.csv')
X_test = pd.read_csv('../../data/processed/X_test.csv')
y_test = pd.read_csv('../../data/processed/y_test.csv')['fraudulent']
vectorizer = joblib.load('kmeans_vectorizer.joblib')

kmeans = joblib.load('kmeans_model.joblib')
X_test_vec = vectorizer.transform(X_test['text'].fillna(''))

pca = joblib.load('kmeans_pca.joblib')
X_test_pca = pca.transform(X_test_vec.toarray())
cluster = kmeans.predict(X_test_pca)

if cluster[0] != y_test[0]:
    cluster = 1 - cluster

print("\nK-Means Accuracy:", accuracy_score(y_test, cluster))
print("\nK-Means Classification Report:\n", classification_report(y_test, cluster, zero_division=0))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, cluster))

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_test_vec.toarray())
plt.figure(figsize=(8,6))
plt.scatter(X_pca[cluster == 0, 0], X_pca[cluster == 0, 1], label='Real', alpha=0.5, color='green')
plt.scatter(X_pca[cluster == 1, 0], X_pca[cluster == 1, 1], label='Fake', alpha=0.5, color='red')
plt.title('K-Means Clusters of Job Descriptions (PCA)')
plt.legend()
plt.show()