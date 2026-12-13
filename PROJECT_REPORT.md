# Project Report: Predictive Maintenance Dashboard with Real-Time Alerts

## 1. Objective
Build an end-to-end predictive maintenance prototype that consumes sensor readings, estimates whether equipment may fail within 24 hours, displays live information and triggers alerts when risk exceeds a configurable threshold.

## 2. Architecture
A simulated sensor generator creates five metrics: temperature, vibration, pressure, RPM and electrical current. A trained Random Forest model estimates failure probability. FastAPI exposes prediction and telemetry endpoints. A Streamlit dashboard displays live sensor values, probability, trends and alert state. Docker Compose runs the API and dashboard in separate containers.

## 3. Dataset
The project generates synthetic historical sensor data with a binary `failure_24h` label. This makes the project runnable without downloading a private industrial dataset. The label is generated from a designed risk relationship and is intended for demonstration, not as a validated real-world failure model.

## 4. Machine Learning
A Random Forest classifier is trained using a scikit-learn Pipeline. Median imputation handles missing sensor values. Data is split into training and test sets using stratification. Evaluation includes precision, recall, F1-score, confusion matrix and ROC-AUC, saved to `reports/evaluation.txt`.

## 5. Streaming and API
A background simulated stream emits a new reading every two seconds. FastAPI provides `/health`, `/latest`, `/history` and `/predict` endpoints. The architecture can later be extended with Apache Kafka or an industrial IoT gateway.

## 6. Dashboard and Alerts
The Streamlit dashboard displays all five sensor metrics, predicted failure probability, recent trends and recent alerts. When probability reaches the default threshold of 0.70, the API attempts to send a JSON webhook notification. If no webhook is configured, the alert is still shown on the dashboard.

## 7. Containerization
Dockerfile builds the Python application and trains the model during image build. Docker Compose starts the API on port 8000 and dashboard on port 8501.

## 8. How to Run
Run `docker compose up --build`, then open `http://localhost:8501`. Refer to `RUNBOOK.md` for deployment and troubleshooting.

## 9. Limitations and Future Scope
The current dataset and live stream are synthetic. Real deployment requires validated failure labels, equipment-specific calibration, Kafka or a secure sensor gateway, data drift monitoring, persistent storage, authentication, alert escalation and operational testing. Model predictions must not be used as the sole basis for safety-critical maintenance decisions.

## 10. Conclusion
This prototype demonstrates sensor data simulation, supervised failure prediction, a real-time dashboard, threshold-based webhook alerts and Docker deployment in a single reproducible project.
