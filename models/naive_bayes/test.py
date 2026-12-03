import pandas as pd


x_test = pd.read_csv('../../data/processed/x_test.csv')
y_test = pd.read_csv('../../data/processed/y_test.csv')['fraudulent'].values
print(x_test.shape, y_test.shape)