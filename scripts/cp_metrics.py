
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------------------
# 1. Settings
# -----------------------------------------

Q_INF = 235.74  # Pa
FRAME = 1

original_file = Path("data/raw/angle_zero.xlsx")
prediction_file = Path("outputs/predicted_distribution_new.csv")

# -----------------------------------------
# 2. Load datasets
# -----------------------------------------

original = pd.read_excel(original_file)
predicted = pd.read_csv(prediction_file)

original_row = original[original["Frame"] == FRAME]

if original_row.empty:
    raise ValueError(f"Frame {FRAME} not found in original data.")

predicted = predicted[
    predicted["aoa_deg"].round(6) == 0.0
].copy()

if predicted.empty:
    raise ValueError("No predictions found for AoA = 0 degrees.")

# -----------------------------------------
# 3. Original port coordinates
# -----------------------------------------

upper_ports = {
    1: 0.00, 2: 0.05, 3: 0.10, 4: 0.15,
    5: 0.25, 6: 0.35, 7: 0.45, 8: 0.55,
    9: 0.65, 10: 0.75, 11: 0.85, 12: 0.95
}

lower_ports = {
    13: 0.05, 14: 0.15, 15: 0.25, 16: 0.40,
    17: 0.55, 18: 0.70, 19: 0.85, 20: 0.95
}

def get_pressure(row, port):
    for col in row.index:
        if str(col).strip() == str(port):
            return float(row[col])
    raise ValueError(f"Port {port} not found.")

# -----------------------------------------
# 4. Convert original pressures to Cp
# -----------------------------------------

actual_upper = np.array([
    get_pressure(original_row.iloc[0], p) / Q_INF
    for p in upper_ports
])

actual_lower = np.array([
    get_pressure(original_row.iloc[0], p) / Q_INF
    for p in lower_ports
])

# -----------------------------------------
# 5. Convert Model 2 predictions to Cp
# -----------------------------------------

if "pressure_pred" not in predicted.columns:
    raise ValueError(
        f"Missing pressure_pred column. Found: {list(predicted.columns)}"
    )

if not {"surface", "x_c"}.issubset(predicted.columns):
    raise ValueError("Prediction file must contain surface and x_c columns.")

upper_pred = predicted[
    predicted["surface"].str.lower() == "upper"
].sort_values("x_c")

lower_pred = predicted[
    predicted["surface"].str.lower() == "lower"
].sort_values("x_c")

upper_x_pred = upper_pred["x_c"].to_numpy()
lower_x_pred = lower_pred["x_c"].to_numpy()

upper_cp_pred = upper_pred["pressure_pred"].to_numpy() / Q_INF
lower_cp_pred = lower_pred["pressure_pred"].to_numpy() / Q_INF

# -----------------------------------------
# 6. Interpolate at original port locations
# -----------------------------------------

upper_x_actual = np.array(list(upper_ports.values()))
lower_x_actual = np.array(list(lower_ports.values()))

pred_upper_at_ports = np.interp(
    upper_x_actual, upper_x_pred, upper_cp_pred
)

pred_lower_at_ports = np.interp(
    lower_x_actual, lower_x_pred, lower_cp_pred
)

# -----------------------------------------
# 7. Calculate metrics
# -----------------------------------------

def calculate_metrics(actual, prediction, label):
    mse = mean_squared_error(actual, prediction)
    r2 = r2_score(actual, prediction)
    rmse = np.sqrt(mse)

    print(f"\n{label}")
    print("-" * 40)
    print(f"MSE  : {mse:.6f}")
    print(f"RMSE : {rmse:.6f}")
    print(f"R2   : {r2:.6f}")

    return mse, rmse, r2


print("\nMODEL 2: Cp RECONSTRUCTION METRICS")
print("AoA = 0 degrees | Original Frame =", FRAME)

upper_metrics = calculate_metrics(
    actual_upper, pred_upper_at_ports, "UPPER SURFACE"
)

lower_metrics = calculate_metrics(
    actual_lower, pred_lower_at_ports, "LOWER SURFACE"
)

all_actual = np.concatenate([actual_upper, actual_lower])
all_predicted = np.concatenate([
    pred_upper_at_ports, pred_lower_at_ports
])

overall_metrics = calculate_metrics(
    all_actual, all_predicted, "ALL 20 PORTS"
)

# -----------------------------------------
# 8. Save point-by-point comparison
# -----------------------------------------

comparison = pd.DataFrame({
    "surface": (
        ["upper"] * len(upper_x_actual)
        + ["lower"] * len(lower_x_actual)
    ),
    "x_c": np.concatenate([upper_x_actual, lower_x_actual]),
    "Cp_actual": all_actual,
    "Cp_predicted": all_predicted,
    "error": all_actual - all_predicted
})

comparison.to_csv(
    "outputs/cp_metrics_comparison.csv",
    index=False
)

print("\nSaved point-wise comparison to:")
print("outputs/cp_metrics_comparison.csv")
