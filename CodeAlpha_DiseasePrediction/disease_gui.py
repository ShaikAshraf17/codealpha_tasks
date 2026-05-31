import tkinter as tk
from tkinter import messagebox
from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "saved_model" / "disease_model.pkl"
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\nRun disease_prediction.py first to train and save the model."
        )
    return joblib.load(MODEL_PATH)


def predict_disease():
    try:
        values = [
            float(pregnancies.get()),
            float(glucose.get()),
            float(bp.get()),
            float(skin.get()),
            float(insulin.get()),
            float(bmi.get()),
            float(dpf.get()),
            float(age.get()),
        ]

        model = load_model()
        data = np.array(values, dtype=float).reshape(1, -1)
        prediction = model.predict(data)

        if prediction[0] == 1:
            result_label.config(text="⚠️ Diabetic", fg="red")
        else:
            result_label.config(text="✅ Not Diabetic", fg="green")

    except ValueError:
        messagebox.showerror("Input Error", "Please enter valid numeric values for all fields.")
    except FileNotFoundError as exc:
        messagebox.showerror("Model not found", str(exc))
    except Exception as exc:
        messagebox.showerror("Error", f"Unexpected error: {exc}")


root = tk.Tk()
root.title("Disease Prediction System")
root.geometry("450x600")
root.resizable(False, False)

# Title
label = tk.Label(
    root,
    text="Diabetes Prediction",
    font=("Arial", 18, "bold"),
)
label.pack(pady=10)

# Input Fields
labels = [
    "Pregnancies",
    "Glucose",
    "Blood Pressure",
    "Skin Thickness",
    "Insulin",
    "BMI",
    "Diabetes Pedigree Function",
    "Age",
]

entries = []
for label_text in labels:
    tk.Label(root, text=label_text).pack()
    entry = tk.Entry(root, width=30)
    entry.pack(pady=3)
    entries.append(entry)

pregnancies, glucose, bp, skin, insulin, bmi, dpf, age = entries

# Predict Button
predict_button = tk.Button(
    root,
    text="Predict",
    command=predict_disease,
    bg="green",
    fg="white",
    font=("Arial", 12),
)
predict_button.pack(pady=15)

# Result Label
result_label = tk.Label(root, text="Enter Values Above", font=("Arial", 16))
result_label.pack(pady=20)

root.mainloop()
