import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.tree import plot_tree

this_folder = os.path.dirname(os.path.abspath(__file__))
data_folder = os.path.join(os.path.dirname(os.path.dirname(this_folder)), 'data', 'processed')

category_columns = ['employment_type', 'required_experience', 'required_education',
                    'industry', 'function', 'country']
binary_columns = ['telecommuting', 'has_company_logo', 'has_questions', 'has_company_profile']


def main():
    x_test = pd.read_csv(os.path.join(data_folder, 'x_test.csv'))
    y_test = pd.read_csv(os.path.join(data_folder, 'y_test.csv'))['fraudulent']

    tree = joblib.load(os.path.join(this_folder, 'model.joblib'))
    text_encoder = joblib.load(os.path.join(this_folder, 'text_encoder.joblib'))
    category_encoder = joblib.load(os.path.join(this_folder, 'category_encoder.joblib'))

    text = x_test['text'].fillna('')
    categories = x_test[category_columns].fillna('unknown').astype(str)
    binary = x_test[binary_columns].fillna(0).values
    x_encoded = hstack([text_encoder.transform(text),
                        category_encoder.transform(categories),
                        binary], format='csr')

    y_pred = tree.predict(x_encoded)
    print('Test accuracy:', round(accuracy_score(y_test, y_pred), 4))
    print(classification_report(y_test, y_pred, target_names=['real', 'fake']))

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=['real', 'fake'], cmap='Blues')
    plt.title('Decision Tree - Confusion Matrix')
    plt.show()

    # Feature names in the same order as the encoded columns
    feature_names = np.concatenate([
        text_encoder.get_feature_names_out(),
        category_encoder.get_feature_names_out(category_columns),
        binary_columns,
    ])

    importances = pd.Series(tree.feature_importances_, index=feature_names)
    top = importances.sort_values(ascending=False).head(15)
    print('\nTop features:\n', top)

    top.plot(kind='barh', title='Top 15 feature importances').invert_yaxis()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(20, 10))
    plot_tree(tree, max_depth=3, feature_names=feature_names,
              class_names=['real', 'fake'], filled=True, fontsize=8)
    plt.show()


if __name__ == '__main__':
    main()
