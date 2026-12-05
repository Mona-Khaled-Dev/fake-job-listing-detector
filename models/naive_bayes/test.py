import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score


x_test = pd.read_csv('../../data/processed/x_test.csv')
y_test = pd.read_csv('../../data/processed/y_test.csv')['fraudulent'].values
print(x_test.shape, y_test.shape)

naive_bayes = joblib.load('nb_model.joblib')
vectorizer = joblib.load('nb_vectorizer.joblib')

X_test_vec = vectorizer.transform(x_test['text'].fillna(''))
y_pred = naive_bayes.predict(X_test_vec)
probabilities = naive_bayes.predict_proba(X_test_vec)[:, 1]
predictions = (probabilities >= 0.30).astype(int)

print("Naive Bayes Accuracy:", accuracy_score(y_test, y_pred)) # (TP + TN) / (TP + TN + FP + FN)
print("\nNaive Bayes Classification Report:\n", classification_report(y_test, y_pred))
# Precision = TP / (TP + FP) = How many of the predicted positives are actually positive
# Recall = TP / (TP + FN) = How many of the actual positives are correctly predicted
# F1-Score = 2 * (Precision * Recall) / (Precision + Recall)
print("\nNaive Bayes ROC AUC Score:", roc_auc_score(y_test, probabilities))
# Shows how many true positives, false positives, true negatives, and false negatives
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

#      predicted     predicted
#      positive      negative
#    |            |            |
# AP |     TP     |     FN     |
#    |------------|------------|
# AN |     FP     |     TN     |
#    |            |            | 