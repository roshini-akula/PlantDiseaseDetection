from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import os
from PIL import Image

app = Flask(__name__)

# Upload folder
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load trained model
model = tf.keras.models.load_model("model/model.h5")
print("Model output classes:", model.output_shape)

# Class names
class_names = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two-spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato__Tomato_mosaic_virus"
]

# Function to predict disease
def predict_disease(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((128, 128))

    img_array = np.array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction)

    print("Predicted class =", predicted_class)
    print("Total class names =", len(class_names))
    if predicted_class >= len(class_names): 
        return "Unknown", 0
    disease = class_names[predicted_class]
    return disease, confidence

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    confidence = ""

    if request.method == "POST":

        if "file" not in request.files:
            return render_template(
                "index.html",
                prediction="No file selected!",
                confidence=""
            )

        file = request.files["file"]

        if file.filename == "":
            return render_template(
                "index.html",
                prediction="Please choose an image!",
                confidence=""
            )

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        prediction, confidence = predict_disease(filepath)
        confidence = round(confidence * 100, 2)

        solutions = {
            "Pepper__bell___Bacterial_spot": "Remove infected leaves and spray a copper-based fungicide.",
            "Pepper__bell___healthy": "Your plant is healthy. Continue regular watering and care.",
            "Potato___Early_blight": "Apply fungicide and remove infected leaves.",
            "Potato___healthy": "Your potato plant is healthy. Maintain proper care.",
            "Potato___Late_blight": "Remove infected plants immediately and use fungicide.",
            "Tomato_Bacterial_spot": "Use copper-based sprays and avoid overhead watering.",
            "Tomato_Early_blight": "Apply fungicide and improve air circulation around the plant.",
            "Tomato_healthy": "Your tomato plant is healthy. Keep watering and fertilizing regularly.",
            "Tomato_Late_blight": "Remove infected leaves and spray a recommended fungicide.",
            "Tomato_Leaf_Mold": "Improve ventilation and apply fungicide if needed.",
            "Tomato_Septoria_leaf_spot": "Remove affected leaves and avoid watering the leaves directly.",
            "Tomato_Spider_mites_Two-spotted_spider_mite": "Spray neem oil or insecticidal soap to control spider mites.",
            "Tomato__Target_Spot": "Apply fungicide and remove infected leaves.",
            "Tomato__Tomato_Yellow_Leaf_Curl_Virus": "Control whiteflies and remove infected plants.",
            "Tomato__Tomato_mosaic_virus": "Remove infected plants immediately. Disinfect gardening tools and avoid handling healthy plants after infected ones."
        }

        solution = solutions.get(prediction, "No recommendation available.")

        return render_template(
            "index.html",
            prediction=prediction,
            confidence=confidence,
            solution=solution,
            image=file.filename
        )

    return render_template(
        "index.html",
        prediction="",
        confidence="",
        solution=""
    )


if __name__ == "__main__":
    app.run(debug=True)