
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------------------
# 1. Settings
# -----------------------------------------

Q_INF = 235.74  # Pa
AOA = 0.0
FRAME = 1

original_file = Path("data/raw/angle_zero.xlsx")
prediction_file = Path("outputs/predicted_distribution_new.csv")

# -----------------------------------------
# 2. Load datasets
# -----------------------------------------

original = pd.read_excel(original_file)
predicted = pd.read_csv(prediction_file)

# Select original experimental frame
original_row = original[original["Frame"] == FRAME]

if original_row.empty:
    raise ValueError(f"Original Frame {FRAME} not found.")

# Select matching prediction
predicted = predicted[
    predicted["aoa_deg"].round(6) == AOA
]

if predicted.empty:
    raise ValueError(f"No predictions found for AoA={AOA}.")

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

# Handle Excel headers whether they are integers or strings
def get_port_value(row, port):
    for col in row.index:
        if str(col).strip() == str(port):
            return float(row[col])
    raise ValueError(f"Port {port} not found in original Excel file.")

# Original experimental Cp
upper_x = list(upper_ports.values())
upper_cp = [
    get_port_value(original_row.iloc[0], p) / Q_INF
    for p in upper_ports
]

lower_x = list(lower_ports.values())
lower_cp = [
    get_port_value(original_row.iloc[0], p) / Q_INF
    for p in lower_ports
]

# -----------------------------------------
# 4. Model 2 predicted Cp
# -----------------------------------------

if "pressure_pred" not in predicted.columns:
    raise ValueError(
        f"Expected pressure_pred column. Found: {list(predicted.columns)}"
    )

upper_pred = predicted[
    predicted["surface"].str.lower() == "upper"
].sort_values("x_c").copy()

lower_pred = predicted[
    predicted["surface"].str.lower() == "lower"
].sort_values("x_c").copy()

upper_pred["Cp"] = upper_pred["pressure_pred"] / Q_INF
lower_pred["Cp"] = lower_pred["pressure_pred"] / Q_INF

# -----------------------------------------
# 5. Plot Cp distributions
# -----------------------------------------

fig, axes = plt.subplots(2, 1, figsize=(11, 9))

# Upper surface
axes[0].scatter(
    upper_x, upper_cp,
    color="red", marker="o", s=55,
    label="Original experimental Cp"
)

axes[0].plot(
    upper_pred["x_c"], upper_pred["Cp"],
    color="blue", linewidth=2,
    label="Model 2 predicted Cp"
)

axes[0].set_title("Upper Surface")
axes[0].set_ylabel("$C_p$")
axes[0].set_xlabel("x/c")
axes[0].invert_yaxis()
axes[0].grid(True)
axes[0].legend()

# Lower surface
axes[1].scatter(
    lower_x, lower_cp,
    color="red", marker="o", s=55,
    label="Original experimental Cp"
)

axes[1].plot(
    lower_pred["x_c"], lower_pred["Cp"],
    color="blue", linewidth=2,
    label="Model 2 predicted Cp"
)

axes[1].set_title("Lower Surface")
axes[1].set_ylabel("$C_p$")
axes[1].set_xlabel("x/c")
axes[1].invert_yaxis()
axes[1].grid(True)
axes[1].legend()

fig.suptitle(
    "Original Experimental vs Model 2 | AoA = 0°",
    fontsize=14
)

plt.tight_layout()

# -----------------------------------------
# 6. Save graph
# -----------------------------------------

output = Path("outputs/original_vs_model2_cp_aoa0.png")
plt.savefig(output, dpi=300, bbox_inches="tight")

print("Graph saved:", output)

plt.show()
