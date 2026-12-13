"""Generate labeled synthetic industrial sensor history for model training."""
import numpy as np
import pandas as pd

def make_dataset(rows=12000, seed=42):
    rng = np.random.default_rng(seed)
    temperature = rng.normal(70, 12, rows).clip(30, 125)
    vibration = rng.normal(4.0, 1.8, rows).clip(0.1, 12)
    pressure = rng.normal(100, 15, rows).clip(40, 160)
    rpm = rng.normal(1500, 220, rows).clip(700, 2300)
    current = rng.normal(18, 5, rows).clip(3, 40)

    # Synthetic failure risk: higher temperature/vibration/current and abnormal
    # pressure/RPM increase the chance of a failure label within 24 hours.
    risk_score = (
        0.055 * (temperature - 70)
        + 0.52 * (vibration - 4)
        + 0.025 * (current - 18)
        + 0.018 * np.abs(pressure - 100)
        + 0.006 * np.abs(rpm - 1500)
        - 1.8
    )
    probability = 1 / (1 + np.exp(-risk_score))
    failure_24h = rng.binomial(1, probability)

    df = pd.DataFrame({
        "temperature": temperature,
        "vibration": vibration,
        "pressure": pressure,
        "rpm": rpm,
        "current": current,
        "failure_24h": failure_24h
    })
    # Add a small amount of missing sensor data to exercise preprocessing.
    for col in ["temperature", "vibration", "pressure", "rpm", "current"]:
        mask = rng.random(rows) < 0.01
        df.loc[mask, col] = np.nan
    return df

if __name__ == "__main__":
    data = make_dataset()
    data.to_csv("data/historical_sensor_data.csv", index=False)
    print(f"Saved {len(data)} synthetic records to data/historical_sensor_data.csv")
