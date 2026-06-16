"""Train an Iris classifier and register it in the MLflow model registry.

Run inside the cluster (see manifests/serving/train-job.yaml) or locally with:
    MLFLOW_TRACKING_URI=http://mlflow.mlops.local python train.py --n-estimators 100 --max-depth 5
"""
import argparse
import os

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from preprocess import load_data

MODEL_NAME = "iris-classifier"


def main(n_estimators: int, max_depth: int):
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow.mlops.local"))
    mlflow.set_experiment("iris-classification")

    X_train, X_test, y_train, y_test = load_data()

    with mlflow.start_run():
        mlflow.log_params({"n_estimators": n_estimators, "max_depth": max_depth})

        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        mlflow.log_metrics({
            "accuracy": accuracy_score(y_test, preds),
            "f1_macro": f1_score(y_test, preds, average="macro"),
        })

        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            input_example=X_train.head(2),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=5)
    args = parser.parse_args()
    main(args.n_estimators, args.max_depth)
