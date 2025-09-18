from flask import Flask, render_template, request
import numpy as np
import joblib
import json
from tensorflow.keras.models import load_model
from tensorflow.keras.losses import MeanSquaredError

app = Flask(__name__)

# ============================
# Load Model & Scalers
# ============================
try:
    model = load_model("models/asteroid_lstm_model.h5", compile=False)
    model.compile(optimizer="adam", loss=MeanSquaredError(), metrics=["mae"])
    print("✅ Model loaded successfully")
except Exception as e:
    print("❌ Failed to load model:", e)
    model = None

# Load scalers
scaler_X = joblib.load("models/scaler_X.pkl")
scaler_y = joblib.load("models/scaler_y.pkl")

# Load feature order
with open("models/feature_order.json", "r") as f:
    feature_columns = json.load(f)

# ============================
# Flask Routes
# ============================
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST" and model:
        try:
            # Collect user input
            user_input = {
                "diameter": float(request.form["diameter"]),
                "eccentricity": float(request.form["eccentricity"]),
                "semiMajorAxis": float(request.form["semiMajorAxis"]),
                "perihelionDistance": float(request.form["perihelionDistance"]),
                "inclination": float(request.form["inclination"]),
            }

            # Ensure correct feature order
            features = np.array([[user_input[feat] for feat in feature_columns]])

            # Scale features
            features_scaled = scaler_X.transform(features)
            features_scaled = np.reshape(features_scaled, (features_scaled.shape[0], 1, features_scaled.shape[1]))

            # Predict
            pred_scaled = model.predict(features_scaled)
            prediction = scaler_y.inverse_transform(pred_scaled)[0][0]  # inverse scaling
            prediction = round(float(prediction), 2)

        except Exception as e:
            prediction = f"Error: {e}"

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)
