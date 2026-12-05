import pandas as pd
from sklearn.model_selection import train_test_split

dataset = pd.read_csv('../data/raw/fake_job_postings.csv')
print(dataset.shape)
print(dataset.head(2))
print(dataset['fraudulent'].value_counts())
print(dataset.isna().sum())

dataset = dataset.drop(columns=['job_id', 'salary_range', 'department'])
dataset = dataset.drop_duplicates()
print(dataset.shape)

dataset['has_company_profile'] = dataset['company_profile'].notna().astype(int)

category_columns = ['employment_type', 'required_experience', 'required_education',
                    'industry', 'function']
for column in category_columns:
    dataset[column] = dataset[column].fillna('Unknown')

dataset['location'] = dataset['location'].fillna('Unknown')
dataset['country'] = dataset['location'].str.split(',').str[0]
dataset = dataset.drop(columns=['location'])

text_columns = ['title', 'company_profile', 'description', 'requirements', 'benefits']
for column in text_columns:
    dataset[column] = dataset[column].fillna('')

dataset['text'] = (dataset['title'] + ' ' + dataset['company_profile'] + ' '
                   + dataset['description'] + ' ' + dataset['requirements'] + ' '
                   + dataset['benefits'])
dataset = dataset.drop(columns=text_columns)

print(dataset.isna().sum())

X = dataset.drop(columns=['fraudulent'])
Y = dataset['fraudulent']
print(X.shape)
print(Y.shape)

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0, stratify=Y)

x_train.to_csv('../data/processed/x_train.csv', index=False)
x_test.to_csv('../data/processed/x_test.csv', index=False)
y_train.to_csv('../data/processed/y_train.csv', index=False)
y_test.to_csv('../data/processed/y_test.csv', index=False)
dataset.to_csv('../data/processed/clean_data.csv', index=False)
print('clean data saved in data/processed')