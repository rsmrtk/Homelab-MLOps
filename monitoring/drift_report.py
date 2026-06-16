"""Generate a data-drift report comparing the training reference set against
a batch of new production requests, using Evidently AI.

Usage:
    python drift_report.py --current production_requests.csv --output drift_report.html

production_requests.csv is expected to have the same columns as the Iris
feature set and can be built by logging incoming /predict payloads.
"""
import argparse

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from sklearn.datasets import load_iris


def reference_data() -> pd.DataFrame:
    return load_iris(as_frame=True).data


def main(current_path: str, output_path: str):
    reference = reference_data()
    current = pd.read_csv(current_path)

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    report.save_html(output_path)
    print(f"Drift report written to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", required=True, help="CSV of recent production feature values")
    parser.add_argument("--output", default="drift_report.html")
    args = parser.parse_args()
    main(args.current, args.output)
