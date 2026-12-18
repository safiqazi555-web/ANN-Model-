from datetime import datetime
import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)
model = joblib.load("holidays_ann_model.pkl")
preprocessor = joblib.load("holidays_preprocessor.pkl")


def prepare_features(data):
    data = data.copy()
    dates = pd.to_datetime(data["date"], errors="coerce")
    data["year"] = dates.dt.year
    data["month"] = dates.dt.month
    data["day"] = dates.dt.day
    data["day_of_week"] = dates.dt.dayofweek
    return data[["year", "month", "day", "day_of_week", "type", "locale", "locale_name", "description"]]


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    probability = None
    error = None
    if request.method == "POST":
        try:
            record = pd.DataFrame([{
                "date": request.form["date"],
                "type": request.form["type"],
                "locale": request.form["locale"],
                "locale_name": request.form["locale_name"],
                "description": request.form["description"]
            }])
            features = prepare_features(record)
            transformed = preprocessor.transform(features)
            prediction = bool(model.predict(transformed)[0])
            result = "Transferred" if prediction else "Not Transferred"
            if hasattr(model, "predict_proba"):
                probability = round(float(model.predict_proba(transformed)[0][1]) * 100, 2)
        except Exception as exc:
            error = f"Prediction error: {exc}"
    return render_template("index.html", result=result, probability=probability, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
