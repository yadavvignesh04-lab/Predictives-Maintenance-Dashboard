# Deployment Runbook

## Prerequisites
- Docker Desktop or Docker Engine with the Compose plugin
- Internet access for the initial image and Python package downloads

## Start the application
1. Extract the project ZIP.
2. Open a terminal in the project directory.
3. Optional: copy `.env.example` to `.env` and set `ALERT_WEBHOOK_URL` to an incoming webhook URL.
4. Build and start both containers:

```bash
docker compose up --build
```

5. Open the dashboard at `http://localhost:8501`.
6. API health check: `http://localhost:8000/health`.
7. Latest sensor prediction: `http://localhost:8000/latest`.
8. Interactive API documentation: `http://localhost:8000/docs`.

## Stop
```bash
docker compose down
```

## Local run without Docker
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

## Alert behavior
The API compares the predicted probability with `ALERT_THRESHOLD` (default 0.70). When the threshold is reached, it posts a JSON alert to `ALERT_WEBHOOK_URL`. If no webhook URL is configured, the alert remains visible on the dashboard and the API reports `not_configured`.

## Troubleshooting
- If the dashboard cannot connect, confirm the API health endpoint responds.
- If the model is missing during local execution, run `python train_model.py`.
- If package installation fails, use Python 3.11 and recreate the virtual environment.
- Synthetic sensor values and labels are for demonstration only, not for real industrial safety decisions.

## Production considerations
Replace the simulated generator with an authenticated Kafka consumer or real sensor gateway; validate sensor units and timestamps; monitor data drift; secure secrets; add persistent storage, authentication, observability, retries and escalation policies; retrain and validate the model on real labeled equipment data.
