from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .config import load_config
from .data import load_new_eight_port_data
from .model import PressureMLP


def load_trained_model(model_dir: str | Path, device: str | None = None):
    model_dir = Path(model_dir)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(model_dir / "model.pt", map_location=device, weights_only=True)
    model = PressureMLP(checkpoint["input_dim"], tuple(checkpoint["hidden_dims"])).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    x_scaler = joblib.load(model_dir / "x_scaler.joblib")
    y_scaler = joblib.load(model_dir / "y_scaler.joblib")
    return model, x_scaler, y_scaler, device


def predict_distribution(
    sensor_values: list[float] | np.ndarray,
    aoa_deg: float,
    n_points: int,
    model,
    x_scaler,
    y_scaler,
    device,
    port_config: dict,
) -> pd.DataFrame:
    """Predict upper/lower pressure along a uniform x/c grid using eight readings."""
    sensor_values = np.asarray(sensor_values, dtype=float).reshape(-1)
    if sensor_values.size != 8:
        raise ValueError(f"Expected 8 sensor values, received {sensor_values.size}.")
    if n_points < 2:
        raise ValueError("n_points must be at least 2")

    result = []
    for surface in ("upper", "lower"):
        surface_code = 1.0 if surface == "upper" else -1.0
        surface_ports = [p for p in port_config["ports"] if p["surface"].lower() == surface]
        x_min = min(float(p["x_c"]) for p in surface_ports)
        x_max = max(float(p["x_c"]) for p in surface_ports)
        x_grid = np.linspace(x_min, x_max, n_points)
        X = np.column_stack([
            np.tile(sensor_values, (n_points, 1)),
            np.full(n_points, float(aoa_deg)),
            x_grid,
            np.full(n_points, surface_code)
        ]).astype(np.float32)
        Xs = x_scaler.transform(X).astype(np.float32)
        with torch.no_grad():
            pred_scaled = model(torch.tensor(Xs, dtype=torch.float32).to(device)).cpu().numpy()
        pressure = y_scaler.inverse_transform(pred_scaled).reshape(-1)
        for x_c, p in zip(x_grid, pressure):
            result.append({"aoa_deg": float(aoa_deg), "surface": surface, "x_c": float(x_c), "pressure_pred": float(p)})
    return pd.DataFrame(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct MH70 pressure distribution from one 8-port row")
    parser.add_argument("--config", default="configs/ports.json")
    parser.add_argument("--input-file", default="data/raw/new_8port_data.xlsx")
    parser.add_argument("--model-dir", default="outputs/model2")
    parser.add_argument("--row-index", type=int, default=0, help="Zero-based row index in the new 8-port Excel file")
    parser.add_argument("--points", type=int, default=100, help="Number of x/c points per surface")
    parser.add_argument("--output", default="outputs/predicted_distribution.csv")
    args = parser.parse_args()

    config = load_config(args.config)
    data = load_new_eight_port_data(args.input_file)
    if not 0 <= args.row_index < len(data):
        raise IndexError(f"row-index must be between 0 and {len(data)-1}")
    row = data.iloc[args.row_index]
    sensors = [float(row[f"sensor_{i}"]) for i in range(1, 9)]
    model, xs, ys, device = load_trained_model(args.model_dir)
    prediction = predict_distribution(sensors, float(row.aoa_deg), args.points, model, xs, ys, device, config)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    prediction.to_csv(output, index=False)
    print(f"Input row={args.row_index}, AoA={row.aoa_deg} deg, Frame={row.frame}")
    print(f"Saved {len(prediction)} predictions ({args.points} per surface) to {output}")


if __name__ == "__main__":
    main()
