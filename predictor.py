import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model('thermal_fatigue_model.h5')

def predict_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return "Image not found!"
    
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_thermal = cv2.applyColorMap(img_gray, cv2.COLORMAP_JET)
    img_resized = cv2.resize(img_thermal, (224, 224))
    img_normalized = img_resized / 255.0

    img_input = np.expand_dims(img_normalized, axis=0)

    pred = model.predict(img_input)[0][0]

    label = "Drowsy" if pred < 0.5 else "Non-Drowsy"
    return label
