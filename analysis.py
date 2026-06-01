import pandas as pd

df = pd.read_csv("data/loan.csv")

print(df.head())
print(df.info())
print(df.isnull().sum())
