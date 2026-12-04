import os

import joblib
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

this_folder = os.path.dirname(os.path.abspath(__file__))
data_folder = os.path.join(os.path.dirname(os.path.dirname(this_folder)), 'data', 'processed')

category_columns = ['employment_type', 'required_experience', 'required_education',
                    'industry', 'function', 'country']
binary_columns = ['telecommuting', 'has_company_logo', 'has_questions', 'has_company_profile']


def main():
    x_train = pd.read_csv(os.path.join(data_folder, 'x_train.csv'))
    y_train = pd.read_csv(os.path.join(data_folder, 'y_train.csv'))['fraudulent']

    # Fill gaps so the encoders never see missing values
    text = x_train['text'].fillna('')
    categories = x_train[category_columns].fillna('unknown').astype(str)
    binary = x_train[binary_columns].fillna(0).values

    # Fit the encoders on the training data only, then save them for test/predict
    text_encoder = TfidfVectorizer(max_features=5000, stop_words='english')
    category_encoder = OneHotEncoder(handle_unknown='ignore')

    x_text = text_encoder.fit_transform(text)
    x_categories = category_encoder.fit_transform(categories)
    x_encoded = hstack([x_text, x_categories, binary], format='csr')
    print('Encoded training shape:', x_encoded.shape)

    # class_weight='balanced' because fake jobs are the minority class
    param_grid = {
        'criterion': ['gini', 'entropy'],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 10],
        'min_samples_leaf': [1, 5],
    }
    grid = GridSearchCV(
        DecisionTreeClassifier(class_weight='balanced', random_state=42),
        param_grid,
        cv=3,
        scoring='f1',
        n_jobs=-1,
        error_score='raise',
    )
    grid.fit(x_encoded, y_train)

    tree = grid.best_estimator_
    print('Best parameters:', grid.best_params_)
    print('Best CV F1:', round(grid.best_score_, 4))
    print('Train F1:', round(f1_score(y_train, tree.predict(x_encoded)), 4))

    joblib.dump(tree, os.path.join(this_folder, 'model.joblib'))
    joblib.dump(text_encoder, os.path.join(this_folder, 'text_encoder.joblib'))
    joblib.dump(category_encoder, os.path.join(this_folder, 'category_encoder.joblib'))
    print('Saved model.joblib, text_encoder.joblib, category_encoder.joblib')


if __name__ == '__main__':
    main()
