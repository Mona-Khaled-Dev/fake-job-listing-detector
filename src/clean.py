
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split


dataset=pd.read_csv('../data/raw/fake_job_postings.csv')
print(dataset.shape)
print(dataset.head(2))
print(dataset.isna().sum())


dataset = dataset.drop(columns=['job_id', 'title', 'company_profile', 'description',
                                'requirements', 'benefits', 'salary_range', 'department'], errors='ignore')
print(dataset.shape)
print(dataset.head(2))


X = dataset.iloc[:, dataset.columns != 'fraudulent'].values
Y = dataset.loc[:, 'fraudulent'].values
print(X.shape)
print(X)
print(Y.shape)
print(Y)




LabelEncoder_Y = LabelEncoder()
Y = LabelEncoder_Y.fit_transform(Y)
print(Y)




imputer = SimpleImputer(strategy='most_frequent')
X = imputer.fit_transform(X)


LabelEncoder_X = LabelEncoder()
for i in range(X.shape[1]):
    X[:, i] = LabelEncoder_X.fit_transform(X[:, i])
print(X)



x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)


pd.DataFrame(x_train).to_csv('../data/processed/x_train.csv', index=False)
pd.DataFrame(x_test).to_csv('../data/processed/x_test.csv', index=False)
pd.DataFrame(y_train, columns=['fraudulent']).to_csv('../data/processed/y_train.csv', index=False)
pd.DataFrame(y_test, columns=['fraudulent']).to_csv('../data/processed/y_test.csv', index=False)
print('clean data saved in data/processed')
