
from flask import Flask, render_template, request
import tensorflow as tf
from database import save_prediction, get_history
import numpy as np
from PIL import Image
import os

app = Flask(__name__)

model = tf.keras.models.load_model("model/waste_model.keras")

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

categories = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

suggestions = {
    "cardboard": "Recycle cardboard after keeping it clean and dry.",
    "glass": "Put glass bottles and jars in glass recycling.",
    "metal": "Recycle metal cans and containers.",
    "paper": "Keep paper dry and send it for recycling.",
    "plastic": "Clean plastic containers before recycling.",
    "trash": "Dispose of non-recyclable waste responsibly."
}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]

    if file.filename == "":
        return "Please select an image."

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    image = Image.open(filepath).convert("RGB")
    image = image.resize((128, 128))

    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(image_array)

    index = np.argmax(prediction)
    waste_type = categories[index]
    confidence = round(float(prediction[0][index]) * 100, 2)
    save_prediction(file.filename, waste_type, confidence)

    return render_template(
        "result.html",
        waste_type=waste_type,
        confidence=confidence,
        suggestion=suggestions[waste_type],
        image_path=filepath
    )
@app.route("/history")
def history():
    records = get_history()
    return render_template("history.html", records=records)
if __name__ == "__main__":
    app.run(debug=True)
