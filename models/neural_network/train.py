import pandas as pd
import joblib
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier


x_train = pd.read_csv('../../data/processed/x_train.csv')
y_train = pd.read_csv('../../data/processed/y_train.csv')['fraudulent'].values
print(x_train.shape, y_train.shape)


text_encoder = TfidfVectorizer(max_features=3000, stop_words='english')
x_train_text = text_encoder.fit_transform(x_train['text'])

category_columns = ['employment_type', 'required_experience', 'required_education',
                    'industry', 'function', 'country']
category_encoder = OneHotEncoder(handle_unknown='ignore')
x_train_categories = category_encoder.fit_transform(x_train[category_columns])

binary_columns = ['telecommuting', 'has_company_logo', 'has_questions', 'has_company_profile']
x_train_binary = x_train[binary_columns].values

x_train_encoded = hstack([x_train_text, x_train_categories, x_train_binary], format='csr')
print('encoded training data:', x_train_encoded.shape)


layer_options = [(32,), (64,), (128,), (64, 32)]
best_score = 0
best_layers = None

for hidden_layers in layer_options:
    mlp = MLPClassifier(hidden_layer_sizes=hidden_layers, early_stopping=True, random_state=0)
    scores = cross_val_score(mlp, x_train_encoded, y_train, cv=3, scoring='f1')
    print('hidden layers:', hidden_layers, ' average F1:', round(scores.mean(), 3))
    if scores.mean() > best_score:
        best_score = scores.mean()
        best_layers = hidden_layers

print('best hidden layers:', best_layers)


mlp = MLPClassifier(hidden_layer_sizes=best_layers, early_stopping=True, random_state=0)
mlp.fit(x_train_encoded, y_train)


joblib.dump(mlp, 'mlp_model.joblib')
joblib.dump(text_encoder, 'text_encoder.joblib')
joblib.dump(category_encoder, 'category_encoder.joblib')
print('model and encoders saved')