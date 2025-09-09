import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from exception import CustomException


class DataIngestion:
    def __init__(self, raw_data_path="data/healthcare-dataset-stroke-data.csv"):
        self.raw_data_path = raw_data_path
        self.artifacts_dir = "artifacts"
        os.makedirs(self.artifacts_dir, exist_ok=True)

    def initiate_data_ingestion(self):
        try:
            print("📥 Starting Data Ingestion...")

            # 🔹 Step 1: Read raw data
            df = pd.read_csv(self.raw_data_path)
            print(f"✅ Raw data loaded: {df.shape} rows, {df.shape[1]} columns")

            # 🔹 Step 2: Train-test split
            train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["stroke"])

            # 🔹 Step 3: Save train & test sets
            train_path = os.path.join(self.artifacts_dir, "train.csv")
            test_path = os.path.join(self.artifacts_dir, "test.csv")

            train_df.to_csv(train_path, index=False)
            test_df.to_csv(test_path, index=False)

            print("✅ Data Ingestion completed successfully.")
            print(f"📂 Train saved at: {train_path}")
            print(f"📂 Test saved at: {test_path}")

            return train_path, test_path

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    try:
        ingestion = DataIngestion()
        train_path, test_path = ingestion.initiate_data_ingestion()
    except Exception as e:
        print("❌ Error in Data Ingestion:", e)
