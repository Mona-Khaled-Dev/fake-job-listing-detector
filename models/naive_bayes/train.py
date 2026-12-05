import pandas as pd
import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer

x_train = pd.read_csv('../../data/processed/x_train.csv')
y_train = pd.read_csv('../../data/processed/y_train.csv')['fraudulent'].values
print(x_train.shape, y_train.shape)

vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
X_vectorized = vectorizer.fit_transform(x_train['text'].fillna(''))

model = MultinomialNB(class_prior=[0.5, 0.5])
model.fit(X_vectorized, y_train)

joblib.dump(model, 'nb_model.joblib')
joblib.dump(vectorizer, 'nb_vectorizer.joblib')