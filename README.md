# Predictive Maintenance Dashboard with Real-Time Alerts

End-to-end educational prototype using Python, scikit-learn, FastAPI, Streamlit and Docker Compose.

## Features
- Five sensor metrics: temperature, vibration, pressure, RPM and current
- Synthetic historical dataset with `failure_24h` labels
- Random Forest binary classifier with missing-value imputation
- Live simulated sensor stream (new reading every 2 seconds)
- Failure probability and configurable 0.70 alert threshold
- Streamlit dashboard with sensor metrics, trends and alert table
- Optional JSON webhook alert delivery
- Dockerized API and dashboard

## Quick start (Docker)
```bash
docker compose up --build
```
Dashboard: http://localhost:8501  
API health: http://localhost:8000/health  
API docs: http://localhost:8000/docs

## Local setup
Use Python 3.11:
```bash
pip install -r requirements.txt
python generate_data.py
python train_model.py
uvicorn app:app --reload
```
In another terminal:
```bash
streamlit run dashboard.py
```

## Alert webhook
Set `ALERT_WEBHOOK_URL` in the environment or in a `.env` file based on `.env.example`. When predicted probability is at least `ALERT_THRESHOLD`, the API sends a JSON POST request. Without a webhook URL, alerts remain visible in the dashboard.

## Important
This project uses synthetic data to demonstrate the complete workflow. Do not use its predictions for actual industrial maintenance or safety decisions. See `RUNBOOK.md` and `PROJECT_REPORT.md`.
