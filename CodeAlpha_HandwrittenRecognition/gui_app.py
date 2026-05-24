import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("saved_model/handwritten_model.h5")
# Create main window
root = tk.Tk()
root.title("AI Digit Recognizer")
root.geometry("400x600")
root.configure(bg="white")

# Create drawing canvas
canvas = tk.Canvas(root, width=300, height=300, bg="black")
canvas.pack(pady=20)

# Create PIL image
image = Image.new("L", (300, 300), color=0)
draw = ImageDraw.Draw(image)

# Draw on canvas
def paint(event):
    x1, y1 = (event.x - 10), (event.y - 10)
    x2, y2 = (event.x + 10), (event.y + 10)

    canvas.create_oval(x1, y1, x2, y2, fill="white", outline="white")
    draw.ellipse([x1, y1, x2, y2], fill=255)

canvas.bind("<B1-Motion>", paint)

# Predict digit
def predict_digit():
    img = image.resize((28, 28)).convert('L')
    img = ImageOps.invert(img)

    img = np.array(img)
    img = 255 - img 
    img = img / 255.0

    img = img.reshape(1, 28, 28, 1)

    prediction = model.predict(img)

    digit = np.argmax(prediction)

    result_label.config(text=f"Predicted Digit: {digit}")

# Clear canvas
def clear_canvas():
    canvas.delete("all")
    draw.rectangle([0, 0, 300, 300], fill=0)

    result_label.config(text="Draw a Digit")

# Predict Button
predict_button = tk.Button(
    root,
    text="Predict",
    command=predict_digit,
    font=("Arial", 14),
    bg="green",
    fg="white"
)

predict_button.pack(pady=10)

# Clear Button
clear_button = tk.Button(
    root,
    text="Clear",
    command=clear_canvas,
    font=("Arial", 14),
    bg="red",
    fg="white"
)

clear_button.pack(pady=10)

# Result Label
result_label = tk.Label(
    root,
    text="Draw a Digit",
    font=("Arial", 18),
    bg="white"
)

result_label.pack(pady=20)
result_label = tk.Label(
    root,
    text="Draw a Digit",
    font=("Arial", 18),
    bg="white"
)

result_label.pack(pady=20)
# Run GUI
root.mainloop()