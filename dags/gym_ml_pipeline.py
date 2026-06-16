from datetime import datetime
from pathlib import Path
import json
import joblib

import pandas as pd
from airflow import DAG
from airflow.operators.python import PythonOperator
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

RAW_DATA_PATH = DATA_DIR / "clean_gym_data.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed_gym_data.csv"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def load_data():
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"Loaded dataset: {df.shape}")
    print(df.head())
    return True


def preprocess_data():
    df = pd.read_csv(RAW_DATA_PATH)

    df = df.dropna()

    target = "gym_memberships"

    X = df.drop(columns=[target])
    y = df[target]

    X = pd.get_dummies(X, columns=["country", "region"], drop_first=True)

    processed_df = X.copy()
    processed_df[target] = y.values

    processed_df.to_csv(PROCESSED_DATA_PATH, index=False)

    print(f"Processed dataset saved: {PROCESSED_DATA_PATH}")
    print(f"Processed shape: {processed_df.shape}")
    return True


def train_model():
    df = pd.read_csv(PROCESSED_DATA_PATH)

    target = "gym_memberships"

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "columns": X.columns.tolist(),
            "X_test": X_test,
            "y_test": y_test,
        },
        MODEL_PATH
    )

    print(f"Model saved: {MODEL_PATH}")
    return True


def validate_model():
    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    X_test = artifact["X_test"]
    y_test = artifact["y_test"]

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("Validation metrics:")
    print(metrics)
    print(f"Metrics saved: {METRICS_PATH}")
    return True


def save_artifacts():
    print("Artifacts created:")
    print(MODEL_PATH)
    print(METRICS_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model artifact was not created")

    if not METRICS_PATH.exists():
        raise FileNotFoundError("Metrics artifact was not created")

    return True


with DAG(
    dag_id="gym_ml_pipeline",
    start_date=datetime(2025, 1, 1),
    schedule_interval=None,
    catchup=False,
    tags=["mlops", "airflow", "gym"],
) as dag:

    load_data_task = PythonOperator(
        task_id="load_data",
        python_callable=load_data,
    )

    preprocess_data_task = PythonOperator(
        task_id="preprocess_data",
        python_callable=preprocess_data,
    )

    train_model_task = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
    )

    validate_model_task = PythonOperator(
        task_id="validate_model",
        python_callable=validate_model,
    )

    save_artifacts_task = PythonOperator(
        task_id="save_artifacts",
        python_callable=save_artifacts,
    )

    load_data_task >> preprocess_data_task >> train_model_task >> validate_model_task >> save_artifacts_task