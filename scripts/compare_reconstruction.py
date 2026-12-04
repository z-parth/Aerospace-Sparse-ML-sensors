
import argparse
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from mh70_reconstruction.config import load_config
from mh70_reconstruction.predict import (
    load_trained_model,
    predict_distribution,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--aoa", type=float, default=0)
    parser.add_argument("--frame", type=int, default=42)

    args = parser.parse_args()

    # Project paths
    root = Path.cwd()

    predictions_file = root / "outputs/model2/test_predictions.csv"
    config_file = root / "configs/ports.json"
    model_dir = root / "outputs/model2"

    # Load configuration and held-out experimental data
    config = load_config(config_file)
    test_data = pd.read_csv(predictions_file)

    # Select one held-out experimental snapshot
    snapshot = test_data[
        (test_data["aoa_deg"] == args.aoa)
        & (test_data["frame"] == args.frame)
    ].copy()

    if len(snapshot) != 20:
        raise ValueError(
            f"Expected 20 port measurements, found {len(snapshot)}. "
            "Check the AoA and frame."
        )

    # Extract the eight sensor measurements ONLY
    pressure_by_port = dict(
        zip(snapshot["target_port"], snapshot["pressure_true"])
    )

    selected_ports = config["selected_sensor_ports"]

    sensor_values = [
        float(pressure_by_port[p])
        for p in selected_ports
    ]

    # Load trained Model 2
    model, xs, ys, device = load_trained_model(model_dir)

    # Reconstruct the continuous pressure distribution
    reconstructed = predict_distribution(
        sensor_values=sensor_values,
        aoa_deg=args.aoa,
        n_points=100,
        model=model,
        x_scaler=xs,
        y_scaler=ys,
        device=device,
        port_config=config,
    )

    # Plot comparison
    fig, ax = plt.subplots(figsize=(11, 6))

    for surface in ["upper", "lower"]:

        actual = snapshot[
            snapshot["surface"].str.lower() == surface
        ].sort_values("x_c")

        predicted = reconstructed[
            reconstructed["surface"] == surface
        ].sort_values("x_c")

        # Reconstructed continuous curve
        ax.plot(
            predicted["x_c"],
            predicted["pressure_pred"],
            linewidth=2,
            label=f"{surface.title()} predicted"
        )

        # All actual experimental pressure measurements
        ax.scatter(
            actual["x_c"],
            actual["pressure_true"],
            marker="o",
            s=55,
            label=f"{surface.title()} actual"
        )

        # Highlight the eight selected sensor positions
        sensor_actual = actual[
            actual["target_port"].isin(selected_ports)
        ]

        ax.scatter(
            sensor_actual["x_c"],
            sensor_actual["pressure_true"],
            marker="s",
            s=100,
            edgecolors="black",
            linewidths=1,
            label=f"{surface.title()} selected sensors"
        )

    ax.set_xlabel("x/c")
    ax.set_ylabel("Pressure (source units)")

    ax.set_title(
        f"MH70: Actual vs Reconstructed Pressure "
        f"(AoA = {args.aoa}°, Frame = {args.frame})"
    )

    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    # Save figure
    output_path = root / "outputs/model2/actual_vs_predicted.png"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output_path, dpi=300)
    plt.show()

    print(f"Saved comparison plot: {output_path}")


if __name__ == "__main__":
    main()
