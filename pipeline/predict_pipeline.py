import os
import sys
import joblib
import pandas as pd
from exception import CustomException


def run_prediction():
    try:
        # ✅ Path to best model
        model_path = os.path.join("artifacts", "best_model.pkl")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"⚠️ Trained model not found at {model_path}. "
                                    f"Please run training_pipeline.py first.")

        # ✅ Load model
        model = joblib.load(model_path)

        # ✅ Example input (must include ALL columns used during training, even 'id')
        input_data = pd.DataFrame([{
            "id": 12345,   # dummy ID (model ignores it, but required for schema)
            "gender": "Male",
            "age": 67,
            "hypertension": 0,
            "heart_disease": 1,
            "ever_married": "Yes",
            "work_type": "Private",
            "Residence_type": "Urban",
            "avg_glucose_level": 228.69,
            "bmi": 36.6,
            "smoking_status": "formerly smoked"
        }])

        # ✅ Make prediction
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[:, 1]

        print("\n📌 Prediction Pipeline Output")
        print(f"Prediction: {prediction[0]} (1 = Stroke, 0 = No Stroke)")
        print(f"Probability of Stroke: {probability[0]:.4f}")

    except Exception as e:
        raise CustomException(e, sys)


if __name__ == "__main__":
    try:
        run_prediction()
    except Exception as e:
        print(f"❌ Error in prediction: {e}")
