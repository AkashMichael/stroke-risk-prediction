import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from exception import CustomException


class ModelTrainer:
    def __init__(self, X_train, X_test, y_train, y_test):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        # Separate categorical and numeric columns
        self.categorical_cols = X_train.select_dtypes(include=["object"]).columns
        self.numeric_cols = X_train.select_dtypes(exclude=["object"]).columns

    def build_pipeline(self, model):
        """
        Build preprocessing + model pipeline
        """
        # Numeric transformer
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        # Categorical transformer
        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])

        # Column transformer
        preprocessor = ColumnTransformer(transformers=[
            ("num", numeric_transformer, self.numeric_cols),
            ("cat", categorical_transformer, self.categorical_cols)
        ])

        # Full pipeline
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        return pipeline

    def train_and_tune(self):
        try:
            models = {
                "LogisticRegression": LogisticRegression(max_iter=500),
                "RandomForest": RandomForestClassifier()
            }

            param_grid = {
                "LogisticRegression": {
                    "model__C": [0.01, 0.1, 1, 10],
                    "model__solver": ["liblinear", "lbfgs"]
                },
                "RandomForest": {
                    "model__n_estimators": [50, 100],
                    "model__max_depth": [5, 10, None]
                }
            }

            best_model = None
            best_score = -np.inf
            best_model_name = None

            for name, model in models.items():
                print(f"\n🔍 Training {name}...")

                pipeline = self.build_pipeline(model)
                grid = GridSearchCV(
                    pipeline,
                    param_grid[name],
                    cv=3,
                    scoring="accuracy",
                    n_jobs=-1
                )
                grid.fit(self.X_train, self.y_train)

                print(f"✅ {name} best score: {grid.best_score_:.4f}")
                print(f"✅ {name} best params: {grid.best_params_}")

                if grid.best_score_ > best_score:
                    best_score = grid.best_score_
                    best_model = grid.best_estimator_
                    best_model_name = name

            if best_model is None:
                raise CustomException("No valid model found!", sys)

            # Save best model
            model_path = os.path.join("artifacts", "best_model.pkl")
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            joblib.dump(best_model, model_path)

            print(f"\n🎯 Best model: {best_model_name} with score {best_score:.4f}")
            print(f"📂 Saved at: {model_path}")

            return best_model, best_score

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    print("❌ Run this via training_pipeline.py, not directly.")
