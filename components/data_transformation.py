import os
import sys
import pandas as pd
from exception import CustomException

class DataTransformation:
    def __init__(self):
        pass

    def initiate_data_transformation(self, train_path, test_path):
        try:
            # ✅ Load train and test data
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            # ✅ Separate features and target
            target_column = "stroke"

            if target_column not in train_df.columns:
                raise ValueError(f"Target column '{target_column}' not found in training data")

            if target_column not in test_df.columns:
                raise ValueError(f"Target column '{target_column}' not found in test data")

            X_train = train_df.drop(columns=[target_column])
            y_train = train_df[target_column]

            X_test = test_df.drop(columns=[target_column])
            y_test = test_df[target_column]

            print("✅ Data Transformation completed successfully.")
            print(f"Training shape: {X_train.shape}, Testing shape: {X_test.shape}")

            # 🔑 FIX: Return 4 values
            return X_train, X_test, y_train, y_test

        except Exception as e:
            raise CustomException(e, sys)
