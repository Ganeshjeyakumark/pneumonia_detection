import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load your saved model
model = load_model("pneumonia_model.h5")

# GUI setup
window = tk.Tk()
window.title("Pneumonia Detector")
window.geometry("400x500")

label = tk.Label(window, text="Pneumonia Detection", font=("Arial", 16))
label.pack(pady=10)

img_label = tk.Label(window)
img_label.pack()

result_label = tk.Label(window, text="", font=("Arial", 14))
result_label.pack(pady=10)

def classify_image(img_path):
    img = image.load_img(img_path, target_size=(150, 150))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]
    if prediction > 0.5:
        result = "Normal"
    else:
        result = "Pneumonia"

    result_label.config(text=f"Prediction: {result}")

def upload_image():
    file_path = filedialog.askopenfilename()
    if file_path:
        # Display image
        img = Image.open(file_path)
        img = img.resize((200, 200))
        img_tk = ImageTk.PhotoImage(img)
        img_label.config(image=img_tk)
        img_label.image = img_tk

        # Predict
        classify_image(file_path)

upload_btn = tk.Button(window, text="Upload X-RAY Image", command=upload_image)
upload_btn.pack(pady=20)

window.mainloop()
