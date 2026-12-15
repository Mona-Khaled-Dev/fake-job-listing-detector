import pandas as pd
import joblib
from scipy.sparse import hstack
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# All four models are tested on the same test set from clean.py
x_test = pd.read_csv('../data/processed/x_test.csv')
y_test = pd.read_csv('../data/processed/y_test.csv')['fraudulent'].values
x_test['text'] = x_test['text'].fillna('')
print(x_test.shape, y_test.shape)

category_columns = ['employment_type', 'required_experience', 'required_education',
                    'industry', 'function', 'country']
binary_columns = ['telecommuting', 'has_company_logo', 'has_questions', 'has_company_profile']

rows = []


def add_row(model_name, y_pred, probability_fake):
    rows.append({
        'model': model_name,
        'accuracy': round(accuracy_score(y_test, y_pred), 3),
        'precision': round(precision_score(y_test, y_pred, zero_division=0), 3),
        'recall': round(recall_score(y_test, y_pred), 3),
        'f1': round(f1_score(y_test, y_pred), 3),
        'roc_auc': round(roc_auc_score(y_test, probability_fake), 3),
    })


# Decision tree and neural network: text + categories + yes/no columns, like their test.py
for model_name, folder, model_file in [('Decision tree', 'decision_tree', 'model.joblib'),
                                       ('Neural network', 'neural_network', 'mlp_model.joblib')]:
    model = joblib.load(folder + '/' + model_file)
    text_encoder = joblib.load(folder + '/text_encoder.joblib')
    category_encoder = joblib.load(folder + '/category_encoder.joblib')

    x_test_encoded = hstack([text_encoder.transform(x_test['text']),
                             category_encoder.transform(x_test[category_columns]),
                             x_test[binary_columns].values], format='csr')
    add_row(model_name, model.predict(x_test_encoded), model.predict_proba(x_test_encoded)[:, 1])


# Naive Bayes: text only, like its test.py
naive_bayes = joblib.load('naive_bayes/nb_model.joblib')
nb_vectorizer = joblib.load('naive_bayes/nb_vectorizer.joblib')
x_test_vec = nb_vectorizer.transform(x_test['text'])
add_row('Naive Bayes', naive_bayes.predict(x_test_vec), naive_bayes.predict_proba(x_test_vec)[:, 1])


# K-Means: text only. Cluster 1 means fake, the same as k_means/predict.py
kmeans = joblib.load('k_means/kmeans_model.joblib')
kmeans_vectorizer = joblib.load('k_means/kmeans_vectorizer.joblib')
x_test_vec = kmeans_vectorizer.transform(x_test['text'])
distances = kmeans.transform(x_test_vec)
probability_fake = distances[:, 0] / (distances[:, 0] + distances[:, 1])
add_row('K-Means', kmeans.predict(x_test_vec), probability_fake)


# Baseline to beat: always say "real"
always_real = [0] * len(y_test)
add_row('Always real (baseline)', always_real, always_real)


comparison = pd.DataFrame(rows)
print(comparison.to_string(index=False))
comparison.to_csv('comparison.csv', index=False)
print('saved models/comparison.csv')
