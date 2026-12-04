from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import load_config
from .data import build_coordinate_samples, load_old_experiments, make_snapshot_splits
from .metrics import regression_metrics
from .model import PressureMLP


def _to_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    config = load_config(args.config)
    old = load_old_experiments(args.data_dir, config)
    train_snap, val_snap, test_snap = make_snapshot_splits(old)
    print(f"Snapshots: train={len(train_snap)}, val={len(val_snap)}, test={len(test_snap)}")

    X_train, y_train, _ = build_coordinate_samples(train_snap, config)
    X_val, y_val, _ = build_coordinate_samples(val_snap, config)
    X_test, y_test, test_meta = build_coordinate_samples(test_snap, config)

    x_scaler, y_scaler = StandardScaler(), StandardScaler()
    X_train_s = x_scaler.fit_transform(X_train).astype(np.float32)
    X_val_s = x_scaler.transform(X_val).astype(np.float32)
    X_test_s = x_scaler.transform(X_test).astype(np.float32)
    y_train_s = y_scaler.fit_transform(y_train).astype(np.float32)
    y_val_s = y_scaler.transform(y_val).astype(np.float32)

    train_loader = _to_loader(X_train_s, y_train_s, args.batch_size, True)
    val_loader = _to_loader(X_val_s, y_val_s, args.batch_size, False)

    model = PressureMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    best_val, best_state, patience_left = float("inf"), None, args.patience
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_losses.append(float(loss_fn(model(xb), yb).item()))
        train_loss, val_loss = float(np.mean(train_losses)), float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_scaled_mse": train_loss, "val_scaled_mse": val_loss})

        if val_loss < best_val - args.min_delta:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
        if epoch == 1 or epoch % 50 == 0:
            print(f"Epoch {epoch:4d} | train={train_loss:.6f} | val={val_loss:.6f}")
        if patience_left <= 0:
            print(f"Early stopping at epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model state.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.tensor(X_test_s, dtype=torch.float32).to(device)).cpu().numpy()
    y_pred = y_scaler.inverse_transform(pred_scaled)
    test_out = test_meta.copy()
    test_out["pressure_true"] = y_test.reshape(-1)
    test_out["pressure_pred"] = y_pred.reshape(-1)
    all_metrics = regression_metrics(y_test, y_pred)
    unmeasured_mask = ~test_out["is_sensor_port"].to_numpy(dtype=bool)
    unmeasured_metrics = regression_metrics(y_test[unmeasured_mask], y_pred[unmeasured_mask])
    metrics = {"all_20_ports": all_metrics, "unmeasured_12_ports_only": unmeasured_metrics}
    print("Held-out test metrics (source pressure units):", json.dumps(metrics, indent=2))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "input_dim": 11, "hidden_dims": [128, 128, 64, 32]}, out_dir / "model.pt")
    joblib.dump(x_scaler, out_dir / "x_scaler.joblib")
    joblib.dump(y_scaler, out_dir / "y_scaler.joblib")
    with (out_dir / "training_metadata.json").open("w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "device": str(device), "best_validation_scaled_mse": best_val,
                   "train_snapshots": len(train_snap), "validation_snapshots": len(val_snap),
                   "test_snapshots": len(test_snap), "selected_sensor_ports": config["selected_sensor_ports"],
                   "target": "raw measured pressure; Cp conversion not configured"}, f, indent=2)
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    test_out.to_csv(out_dir / "test_predictions.csv", index=False)
    print(f"Saved model and reports to: {out_dir.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train coordinate-conditioned MH70 pressure reconstruction MLP")
    p.add_argument("--config", default="configs/ports.json")
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--output-dir", default="outputs/model2")
    p.add_argument("--epochs", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=120)
    p.add_argument("--min-delta", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
