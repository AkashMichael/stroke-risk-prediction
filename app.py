import os
import sys
import joblib
import pandas as pd
import gradio as gr
from exception import CustomException

MODEL_PATH = os.path.join("artifacts", "best_model.pkl")

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise CustomException(e, sys)

def predict_stroke(gender, age, hypertension, heart_disease, ever_married, work_type, residence_type, avg_glucose_level, bmi, smoking_status):
    try:
        # Create DataFrame from inputs
        input_df = pd.DataFrame([{
            "gender": gender,
            "age": float(age),
            "hypertension": int(hypertension),
            "heart_disease": int(heart_disease),
            "ever_married": ever_married,
            "work_type": work_type,
            "Residence_type": residence_type,
            "avg_glucose_level": float(avg_glucose_level),
            "bmi": float(bmi),
            "smoking_status": smoking_status
        }])

        # Ensure only columns used during training are passed (drop id if required)
        expected_cols = model.feature_names_in_
        input_df = input_df.reindex(columns=expected_cols, fill_value=0)

        prediction = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]

        result = "HIGH RISK ⚠️" if prediction == 1 else "LOW RISK ✅"
        return result, round(prob, 2)

    except Exception as e:
        return f"❌ Error: {str(e)}", None

# Gradio UI
with gr.Blocks() as demo:
    gr.Markdown("## 🧠 Stroke Risk Prediction Dashboard")

    with gr.Row():
        gender = gr.Dropdown(["Male", "Female", "Other"], label="Gender")
        age = gr.Number(label="Age")

    with gr.Row():
        hypertension = gr.Dropdown([0, 1], label="Hypertension (0 = No, 1 = Yes)")
        heart_disease = gr.Dropdown([0, 1], label="Heart Disease (0 = No, 1 = Yes)")

    with gr.Row():
        ever_married = gr.Dropdown(["Yes", "No"], label="Ever Married")
        work_type = gr.Dropdown(["Private", "Self-employed", "Govt_job", "children", "Never_worked"], label="Work Type")
        residence_type = gr.Dropdown(["Urban", "Rural"], label="Residence Type")

    with gr.Row():
        avg_glucose_level = gr.Number(label="Avg Glucose Level")
        bmi = gr.Number(label="BMI")
        smoking_status = gr.Dropdown(["formerly smoked", "never smoked", "smokes", "Unknown"], label="Smoking Status")

    predict_btn = gr.Button("🔍 Predict Stroke Risk")

    result = gr.Textbox(label="Prediction Result")
    probability = gr.Textbox(label="Stroke Probability")

    predict_btn.click(
        predict_stroke,
        inputs=[gender, age, hypertension, heart_disease, ever_married, work_type, residence_type, avg_glucose_level, bmi, smoking_status],
        outputs=[result, probability]
    )

if __name__ == "__main__":
    demo.launch()
