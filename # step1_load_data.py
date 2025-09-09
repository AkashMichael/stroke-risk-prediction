# step1_load_data.py
import pandas as pd

# Load dataset
df = pd.read_csv("healthcare-dataset-stroke-data.csv")

# Preview
print(df.head())
print(df.info())
print(df.isnull().sum())  # missing values check
print(df['stroke'].value_counts())  # class imbalance check
