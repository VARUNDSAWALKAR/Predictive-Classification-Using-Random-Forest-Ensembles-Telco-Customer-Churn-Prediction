"""Vercel Python Serverless Function for Telco Customer Churn Prediction."""
import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "random_forest_churn_model.joblib"
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = joblib.load(MODEL_PATH)
    return _MODEL


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))

            row = {
                "gender": payload.get("gender", "Female"),
                "SeniorCitizen": int(payload.get("SeniorCitizen", 0)),
                "Partner": payload.get("Partner", "No"),
                "Dependents": payload.get("Dependents", "No"),
                "tenure": int(payload.get("tenure", 12)),
                "PhoneService": payload.get("PhoneService", "Yes"),
                "MultipleLines": payload.get("MultipleLines", "No"),
                "InternetService": payload.get("InternetService", "Fiber optic"),
                "OnlineSecurity": payload.get("OnlineSecurity", "No"),
                "OnlineBackup": payload.get("OnlineBackup", "No"),
                "DeviceProtection": payload.get("DeviceProtection", "No"),
                "TechSupport": payload.get("TechSupport", "No"),
                "StreamingTV": payload.get("StreamingTV", "No"),
                "StreamingMovies": payload.get("StreamingMovies", "No"),
                "Contract": payload.get("Contract", "Month-to-month"),
                "PaperlessBilling": payload.get("PaperlessBilling", "Yes"),
                "PaymentMethod": payload.get("PaymentMethod", "Electronic check"),
                "MonthlyCharges": float(payload.get("MonthlyCharges", 75.0)),
                "TotalCharges": float(payload.get("TotalCharges", 900.0)),
            }

            model = get_model()
            df = pd.DataFrame([row])
            prob = float(model.predict_proba(df)[0, 1])
            pred = int(prob >= 0.5)

            response = {
                "prediction": "Churn" if pred == 1 else "No Churn",
                "churn_probability": round(prob * 100, 2),
                "risk_tier": "High Risk" if prob >= 0.65 else ("Moderate Risk" if prob >= 0.40 else "Low Risk"),
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode("utf-8"))
        except Exception as exc:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
