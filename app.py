from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

with open("model/breast_cancer_model.pkl", "rb") as f:
    model, scaler = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        features = np.array([[
            float(request.form["radius_mean"]),
            float(request.form["texture_mean"]),
            float(request.form["perimeter_mean"]),
            float(request.form["area_mean"]),
            float(request.form["smoothness_mean"])
        ]])
        scaled_features = scaler.transform(features)
        prediction = model.predict(scaled_features)[0]
        result = "Malignant" if prediction == 1 else "Benign"
    return render_template("index.html", result=result)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
