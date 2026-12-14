"""Exploración local de datos (única parte fuera de Docker)."""
import pandas as pd
from sklearn.datasets import load_breast_cancer

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

ds = load_breast_cancer(as_frame=True)
df = ds.frame
print(df.shape)
print(df.head())
print(df.describe().T)
print("\nBalance de clases:\n", df["target"].value_counts(normalize=True))
print("\nNulos:", int(df.isna().sum().sum()))
