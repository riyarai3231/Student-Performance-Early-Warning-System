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
print(df.duplicated().sum())   # Duplicate records = 0

print(df["G3"].describe())

print("\n Categorical column values:")

categorical_columns = [
    "school", "sex", "address", "famsize",
    "Pstatus", "Mjob", "Fjob", "reason",
    "guardian", "schoolsup", "famsup", "paid",
    "activities", "nursery", "higher",
    "internet", "romantic"
]

for col in categorical_columns:
    print(f"\n{col}:")
    print(df[col].value_counts())

# Stage 2

