import pandas as pd
df = pd.read_csv("data/student-mat.csv", sep=";")
print(df.head())

print("Dataset Shape:",df.shape)
print("Column Names:", df.columns)
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")   # MISSING VALUES = 0
print(df.isnull().sum())

print("\nduplicate Records:")
print(df.duplicated().sum())

