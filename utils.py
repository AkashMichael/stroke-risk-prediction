import os
import sys
import dill
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from logger import logger
from exception import CustomException

def save_object(file_path, obj):
    """
    Save Python object using dill
    """
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
        logger.info(f"Object saved at {file_path}")
    except Exception as e:
        raise CustomException(e, sys)

def load_object(file_path):
    """
    Load Python object from disk
    """
    try:
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)
    except Exception as e:
        raise CustomException(e, sys)

def evaluate_models(X_train, y_train, X_test, y_test, models: dict, params: dict):
    """
    Train multiple models with GridSearchCV and evaluate on test set.
    Returns a dict with model_name -> metrics.
    """
    try:
        report = {}
        for model_name, model in models.items():
            try:
                logger.info(f"🔍 Training model: {model_name}")
                hyperparams = params.get(model_name, {})

                grid = GridSearchCV(
                    model,
                    hyperparams,
                    cv=3,
                    scoring='roc_auc',  # best for imbalanced binary classification
                    n_jobs=-1,
                    verbose=0
                )
                grid.fit(X_train, y_train)

                best_model = grid.best_estimator_
                y_pred = best_model.predict(X_test)
                y_prob = best_model.predict_proba(X_test)[:, 1]

                # Metrics
                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred, zero_division=0)
                rec = recall_score(y_test, y_pred, zero_division=0)
                f1 = f1_score(y_test, y_pred, zero_division=0)
                auc = roc_auc_score(y_test, y_prob)

                # Print & log metrics
                metrics_msg = (
                    f"✅ {model_name} Evaluation:\n"
                    f"Accuracy : {acc:.4f}\n"
                    f"Precision: {prec:.4f}\n"
                    f"Recall   : {rec:.4f}\n"
                    f"F1 Score : {f1:.4f}\n"
                    f"ROC AUC  : {auc:.4f}\n"
                )
                print(metrics_msg)
                logger.info(metrics_msg)

                report[model_name] = {
                    "best_model": best_model,
                    "accuracy": acc,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                    "roc_auc": auc
                }

            except Exception as model_err:
                logger.error(f"❌ Skipping {model_name} due to error: {model_err}")
                continue

        return report

    except Exception as e:
        raise CustomException(e, sys)
