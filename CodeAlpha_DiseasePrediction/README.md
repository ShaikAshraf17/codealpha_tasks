# Disease Prediction

A simple diabetes prediction project using Python and scikit-learn.

## Files

- `disease_prediction.py` — training and prediction script.
- `disease_gui.py` — Tkinter GUI for model prediction.
- `diabetes.csv` — dataset file used for training.
- `requirements.txt` — Python dependencies.
- `saved_model/` — generated model artifacts.

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Place the `diabetes.csv` dataset in the project root.

3. Train the model:

```bash
python disease_prediction.py --train
```

4. Run a prediction from the command line:

```bash
python disease_prediction.py --predict 6 148 72 35 0 33.6 0.627 50
```

5. Run the GUI:

```bash
python disease_gui.py
```

## Notes

- The training script saves the model to `saved_model/disease_model.pkl`.
- If you already have a full `diabetes.csv` dataset, use that file.
- The included sample data is a small placeholder; replace it with the full dataset for best results.
