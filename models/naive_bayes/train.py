import pandas as pd


x_train = pd.read_csv('../../data/processed/x_train.csv')
y_train = pd.read_csv('../../data/processed/y_train.csv')['fraudulent'].values
print(x_train.shape, y_train.shape)