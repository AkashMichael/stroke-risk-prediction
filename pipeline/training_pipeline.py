import os
import sys
from exception import CustomException
from components.data_ingestion import DataIngestion
from components.data_transformation import DataTransformation
from components.model_trainer import ModelTrainer


def run_pipeline():
    try:
        # 🔹 Step 1: Data Ingestion
        ingestion = DataIngestion()
        train_path, test_path = ingestion.initiate_data_ingestion()

        # 🔹 Step 2: Data Transformation
        transformation = DataTransformation()
        X_train, X_test, y_train, y_test = transformation.initiate_data_transformation(train_path, test_path)

        # 🔹 Step 3: Model Training + Hyperparameter Tuning
        trainer = ModelTrainer(X_train, X_test, y_train, y_test)
        best_model, scores = trainer.train_and_tune()

        print("\n🎉 Training Pipeline Completed Successfully!")

    except Exception as e:
        raise CustomException(e, sys)


if __name__ == "__main__":
    run_pipeline()
