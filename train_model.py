"""Train and persist a Random Forest model for 24-hour failure prediction."""
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

FEATURES = ["temperature", "vibration", "pressure", "rpm", "current"]
TARGET = "failure_24h"

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    data_path = "data/historical_sensor_data.csv"
    if not os.path.exists(data_path):
        from generate_data import make_dataset
        os.makedirs("data", exist_ok=True)
        make_dataset().to_csv(data_path, index=False)

    df = pd.read_csv(data_path)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        ))
    ])
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    report = classification_report(y_test, predictions, digits=4)
    matrix = confusion_matrix(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)
    with open("reports/evaluation.txt", "w") as f:
        f.write("Classification report\n")
        f.write(report)
        f.write(f"\nROC-AUC: {auc:.4f}\n")
        f.write(f"Confusion matrix:\n{matrix}\n")

    joblib.dump({"model": model, "features": FEATURES}, "models/failure_model.joblib")
    print(report)
    print(f"ROC-AUC: {auc:.4f}")
    print("Saved models/failure_model.joblib")

if __name__ == "__main__":
    main()
