import pandas as pd
import joblib
import matplotlib.pyplot as plt
from scipy.sparse import hstack
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, confusion_matrix, ConfusionMatrixDisplay


x_test = pd.read_csv('../../data/processed/x_test.csv')
y_test = pd.read_csv('../../data/processed/y_test.csv')['fraudulent'].values

mlp = joblib.load('mlp_model.joblib')
text_encoder = joblib.load('text_encoder.joblib')
category_encoder = joblib.load('category_encoder.joblib')


category_columns = ['employment_type', 'required_experience', 'required_education',
                    'industry', 'function', 'country']
binary_columns = ['telecommuting', 'has_company_logo', 'has_questions', 'has_company_profile']

x_test_text = text_encoder.transform(x_test['text'])
x_test_categories = category_encoder.transform(x_test[category_columns])
x_test_binary = x_test[binary_columns].values
x_test_encoded = hstack([x_test_text, x_test_categories, x_test_binary], format='csr')


y_pred = mlp.predict(x_test_encoded)
y_pred_probability = mlp.predict_proba(x_test_encoded)[:, 1]


print('accuracy :', round(accuracy_score(y_test, y_pred), 3))
print('precision:', round(precision_score(y_test, y_pred), 3))
print('recall   :', round(recall_score(y_test, y_pred), 3))
print('f1       :', round(f1_score(y_test, y_pred), 3))
print('roc auc  :', round(roc_auc_score(y_test, y_pred_probability), 3))
print('accuracy if we always say real:', round((y_test == 0).mean(), 3))


matrix = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(matrix, display_labels=['real', 'fake']).plot(cmap='Blues')
plt.title('Neural network - confusion matrix')
plt.show()