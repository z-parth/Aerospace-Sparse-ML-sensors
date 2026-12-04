from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from mh70_reconstruction.config import load_config
from mh70_reconstruction.model import PressureMLP


# ---------------------------------------------------------
# 1. LOAD NEW 8-PORT EXPERIMENTAL DATA
# ---------------------------------------------------------

NEW_PORT_COLUMNS = [
    "New_Port_1_Old_Port_3",
    "New_Port_2_Old_Port_4",
    "New_Port_3_Old_Port_5",
    "New_Port_4_Old_Port_6",
    "New_Port_5_Old_Port_8",
    "New_Port_6_Old_Port_18",
    "New_Port_7_Old_Port_17",
    "New_Port_8_Old_Port_13",
]


def load_new_data(path):

    if path.suffix.lower() == ".csv":
        raw = pd.read_csv(path)

    elif path.suffix.lower() in [".xlsx", ".xls"]:
        raw = pd.read_excel(path)

    else:
        raise ValueError("Unsupported file format")

    required = ["AoA_deg", "Frame"] + NEW_PORT_COLUMNS

    missing = [c for c in required if c not in raw.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = raw[required].copy()

    data = data.rename(columns={
        "AoA_deg": "aoa_deg",
        "Frame": "frame"
    })

    data = data.apply(pd.to_numeric, errors="coerce")
    data = data.dropna().reset_index(drop=True)

    data = data.rename(columns={
        name: f"sensor_{i}"
        for i, name in enumerate(NEW_PORT_COLUMNS, 1)
    })

    return data


# ---------------------------------------------------------
# 2. LOAD OLD 20-PORT EXPERIMENTAL DATA
# ---------------------------------------------------------

def load_old_data(path):

    raw = pd.read_excel(path, sheet_name=0)

    port_columns = {}

    for port in range(1, 21):

        matches = [
            col for col in raw.columns
            if str(col).strip() == str(port)
        ]

        if not matches:
            raise ValueError(
                f"Could not find pressure column for port {port}"
            )

        port_columns[port] = matches[0]

    old = pd.DataFrame({
        f"port_{port}": pd.to_numeric(
            raw[column], errors="coerce"
        )
        for port, column in port_columns.items()
    })

    old = old.dropna().reset_index(drop=True)

    return old


# ---------------------------------------------------------
# 3. LOAD TRAINED MODEL AND SCALERS
# ---------------------------------------------------------

def load_model(model_dir, device_name=None):

    device = torch.device(
        device_name or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    )

    checkpoint = torch.load(
        model_dir / "model.pt",
        map_location=device,
        weights_only=True
    )

    model = PressureMLP(
        checkpoint["input_dim"],
        tuple(checkpoint["hidden_dims"])
    ).to(device)

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    x_scaler = joblib.load(model_dir / "x_scaler.joblib")
    y_scaler = joblib.load(model_dir / "y_scaler.joblib")

    return model, x_scaler, y_scaler, device


# ---------------------------------------------------------
# 4. RECONSTRUCT PRESSURE AT ALL 20 ORIGINAL PORTS
# ---------------------------------------------------------

def predict_all_frames(
    new_data,
    config,
    model,
    x_scaler,
    y_scaler,
    device,
    batch_size=8192
):

    port_info = {
        int(p["port"]): p
        for p in config["ports"]
    }

    sensor_matrix = new_data[
        [f"sensor_{i}" for i in range(1, 9)]
    ].to_numpy(dtype=float)

    n_frames = len(new_data)

    sensor_repeated = np.repeat(
        sensor_matrix, 20, axis=0
    )

    aoa_repeated = np.repeat(
        new_data["aoa_deg"].to_numpy(dtype=float), 20
    )

    x_coordinates = np.tile(
        [
            float(port_info[p]["x_c"])
            for p in range(1, 21)
        ],
        n_frames
    )

    surface_codes = np.tile(
        [
            1.0 if str(port_info[p]["surface"]).lower() == "upper"
            else -1.0
            for p in range(1, 21)
        ],
        n_frames
    )

    model_inputs = np.column_stack([
        sensor_repeated,
        aoa_repeated,
        x_coordinates,
        surface_codes
    ]).astype(np.float32)

    scaled_inputs = x_scaler.transform(
        model_inputs
    ).astype(np.float32)

    predictions = []

    with torch.no_grad():

        for start in range(0, len(scaled_inputs), batch_size):

            batch = torch.tensor(
                scaled_inputs[start:start + batch_size],
                dtype=torch.float32,
                device=device
            )

            output = model(batch).cpu().numpy()

            predictions.append(output)

    scaled_predictions = np.vstack(predictions)

    pressure_predictions = y_scaler.inverse_transform(
        scaled_predictions
    )

    return pressure_predictions.reshape(n_frames, 20)


# ---------------------------------------------------------
# 5. CALCULATE METRICS
# ---------------------------------------------------------

def calculate_metrics(reference, predicted):

    error = predicted - reference

    mae = np.mean(np.abs(error))
    mse = np.mean(error ** 2)
    rmse = np.sqrt(mse)

    denominator = np.sum(
        (reference - np.mean(reference)) ** 2
    )

    r2 = (
        1 - np.sum(error ** 2) / denominator
        if denominator > 0 else None
    )

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2": float(r2) if r2 is not None else None
    }


# ---------------------------------------------------------
# 6. MAIN COMPARISON
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/ports.json"
    )

    parser.add_argument(
        "--new-file",
        default="data/raw/new_8port_data.csv"
    )

    parser.add_argument(
        "--old-file",
        default="data/raw/angle_zero.xlsx"
    )

    parser.add_argument(
        "--model-dir",
        default="outputs/model2"
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/experimental_cp_comparison"
    )

    parser.add_argument(
        "--aoa",
        type=float,
        default=0.0
    )

    parser.add_argument(
        "--q-inf",
        type=float,
        default=235.74
    )

    args = parser.parse_args()

    if args.q_inf <= 0:
        raise ValueError("q_inf must be positive")

    config = load_config(args.config)

    # Load datasets
    new_data = load_new_data(Path(args.new_file))
    old_data = load_old_data(Path(args.old_file))

    # Select new experimental frames at requested AoA
    new_selected = new_data[
        np.isclose(new_data["aoa_deg"], args.aoa)
    ].copy()

    if new_selected.empty:
        raise ValueError(
            f"No new experimental frames found at AoA {args.aoa}"
        )

    # Load trained model
    model, x_scaler, y_scaler, device = load_model(
        Path(args.model_dir)
    )

    # Reconstruct pressure at all 20 ports
    predicted_pressure = predict_all_frames(
        new_selected,
        config,
        model,
        x_scaler,
        y_scaler,
        device
    )

    old_pressure = old_data[
        [f"port_{i}" for i in range(1, 21)]
    ].to_numpy(dtype=float)

    # Cp conversion: measured values are already differential pressure
    predicted_cp = predicted_pressure / args.q_inf
    old_cp = old_pressure / args.q_inf

    # Mean and standard deviation across independent runs
    predicted_mean = np.mean(predicted_cp, axis=0)
    predicted_std = np.std(predicted_cp, axis=0, ddof=1)

    old_mean = np.mean(old_cp, axis=0)
    old_std = np.std(old_cp, axis=0, ddof=1)

    selected_ports = set(
        int(p) for p in config["selected_sensor_ports"]
    )

    # Port-wise results
    rows = []

    for port in range(1, 21):

        info = next(
            p for p in config["ports"]
            if int(p["port"]) == port
        )

        rows.append({
            "port": port,
            "surface": info["surface"],
            "x_c": float(info["x_c"]),
            "is_sensor_port": port in selected_ports,
            "old_mean_Cp": old_mean[port - 1],
            "old_std_Cp": old_std[port - 1],
            "new_reconstructed_mean_Cp": predicted_mean[port - 1],
            "new_reconstructed_std_Cp": predicted_std[port - 1],
            "mean_Cp_error": (
                predicted_mean[port - 1] - old_mean[port - 1]
            )
        })

    comparison = pd.DataFrame(rows)

    # Metrics across all 20 spatial port means
    all_metrics = calculate_metrics(
        old_mean, predicted_mean
    )

    # Metrics across only the 12 unmeasured ports
    unmeasured_indices = [
        port - 1
        for port in range(1, 21)
        if port not in selected_ports
    ]

    unmeasured_metrics = calculate_metrics(
        old_mean[unmeasured_indices],
        predicted_mean[unmeasured_indices]
    )

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        output_dir / "mean_cp_by_port.csv",
        index=False
    )

    # Save every reconstructed frame
    frame_results = pd.DataFrame(
        predicted_cp,
        columns=[
            f"port_{i}_Cp_pred"
            for i in range(1, 21)
        ]
    )

    frame_results.insert(
        0, "frame", new_selected["frame"].to_numpy()
    )

    frame_results.insert(
        0, "aoa_deg", new_selected["aoa_deg"].to_numpy()
    )

    frame_results.to_csv(
        output_dir / "new_run_reconstructed_cp_by_frame.csv",
        index=False
    )

    # Save metrics
    report = {
        "AoA_deg": args.aoa,
        "q_inf": args.q_inf,
        "new_experimental_frames": len(new_selected),
        "old_experimental_frames": len(old_pressure),
        "all_20_ports": all_metrics,
        "unmeasured_12_ports": unmeasured_metrics,
        "comparison_type": (
            "Comparison of mean distributions from two independent "
            "experimental runs. No frame-wise pairing is assumed."
        )
    }

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(report, f, indent=4)

    # -----------------------------------------------------
    # 7. PLOT MEAN Cp DISTRIBUTIONS
    # -----------------------------------------------------

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
        sharey=True
    )

    for ax, surface in zip(
        axes, ["upper", "lower"]
    ):

        part = comparison[
            comparison["surface"].str.lower() == surface
        ].sort_values("x_c")

        ax.plot(
            part["x_c"],
            part["old_mean_Cp"],
            marker="o",
            label="Old experiment"
        )

        ax.plot(
            part["x_c"],
            part["new_reconstructed_mean_Cp"],
            marker="s",
            linestyle="--",
            label="New experiment: reconstructed"
        )

        ax.set_title(surface.capitalize() + " surface")
        ax.set_xlabel("x/c")
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[0].set_ylabel("Mean Cp")

    fig.suptitle(
        f"MH70 Mean Cp Comparison at AoA = {args.aoa}°"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "mean_cp_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # -----------------------------------------------------
    # 8. PRINT RESULTS
    # -----------------------------------------------------

    print("\n========== EXPERIMENTAL Cp COMPARISON ==========")

    print(f"AoA: {args.aoa} degrees")
    print(f"New experimental frames: {len(new_selected)}")
    print(f"Old experimental frames: {len(old_pressure)}")
    print(f"Dynamic pressure: {args.q_inf} Pa")

    print("\n--- All 20 ports ---")
    print(json.dumps(all_metrics, indent=4))

    print("\n--- 12 unmeasured ports ---")
    print(json.dumps(unmeasured_metrics, indent=4))

    print("\nResults saved to:")
    print(output_dir.resolve())


if __name__ == "__main__":
    main()