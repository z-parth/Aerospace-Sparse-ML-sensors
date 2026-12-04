
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path.cwd()

# Load held-out test predictions
df = pd.read_csv(ROOT / "outputs/model2/test_predictions.csv")

# Selected original port numbers
selected_ports = [3, 4, 5, 6, 8, 18, 17, 13]

# Evaluate the same experimental condition
df = df[
    (df["aoa_deg"] == 0) &
    (df["frame"] == 42)
].copy()

if df.empty:
    raise ValueError("No matching test observation found.")

df["is_sensor"] = df["target_port"].isin(selected_ports)


def calculate_metrics(data):
    actual = data["pressure_true"]
    predicted = data["pressure_pred"]

    return {
        "number_of_ports": len(data),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R2": r2_score(actual, predicted)
    }


results = {}

results["all_20_ports"] = calculate_metrics(df)

unmeasured = df[~df["is_sensor"]]

results["unmeasured_12_ports"] = calculate_metrics(unmeasured)

for surface in ["Upper", "Lower"]:
    subset = unmeasured[
        unmeasured["surface"].str.lower() == surface.lower()
    ]

    results[f"{surface.lower()}_unmeasured"] = (
        calculate_metrics(subset)
    )

print("\nRECONSTRUCTION METRICS")
print(json.dumps(results, indent=4))

# Save results
output = ROOT / "outputs/model2/frame_42_metrics.json"

with open(output, "w") as f:
    json.dump(results, f, indent=4)

print(f"\nSaved metrics to: {output}")
