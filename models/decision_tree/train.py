import pandas as pd

x_train = pd.read_csv('../../data/processed/x_train.csv').values
x_test = pd.read_csv('../../data/processed/x_test.csv').values
y_train = pd.read_csv('../../data/processed/y_train.csv')['fraudulent'].values
y_test = pd.read_csv('../../data/processed/y_test.csv')['fraudulent'].values
print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)