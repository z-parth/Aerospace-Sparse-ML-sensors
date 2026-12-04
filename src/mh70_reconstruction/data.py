
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _find_port_column(columns: pd.Index, port: int) -> Any:
    """Find a pressure column named by its integer port number."""
    for col in columns:
        if str(col).strip() == str(port):
            return col
    raise ValueError(
        f"Could not find pressure column for port {port}. "
        f"Available: {list(columns)}"
    )


def load_old_experiments(data_dir: str | Path, config: dict) -> pd.DataFrame:
    """Load five old 20-port experiments into one tidy snapshot-level table."""
    data_dir = Path(data_dir)
    frames: list[pd.DataFrame] = []

    for item in config["old_experiments"]:
        path = data_dir / item["file"]

        if not path.exists():
            raise FileNotFoundError(f"Missing old experiment file: {path}")

        if path.suffix.lower() == ".csv":
            raw = pd.read_csv(path)
        else:
            raw = pd.read_excel(path, sheet_name=0)

        port_columns = [_find_port_column(raw.columns, p) for p in range(1, 21)]
        out = raw[port_columns].copy()
        out.columns = [f"port_{p}" for p in range(1, 21)]

        out.insert(
            0, "frame",
            raw["Frame"].to_numpy() if "Frame" in raw else np.arange(len(raw))
        )
        out.insert(0, "aoa_deg", float(item["aoa_deg"]))
        out["experiment_file"] = item["file"]

        # Preserve source row order as a chronology key; split by this key later.
        out["row_order"] = np.arange(len(out))
        frames.append(out)

    data = pd.concat(frames, ignore_index=True)
    pressure_cols = [f"port_{p}" for p in range(1, 21)]

    data[pressure_cols] = data[pressure_cols].apply(
        pd.to_numeric, errors="coerce"
    )

    before = len(data)
    data = data.dropna(
        subset=pressure_cols + ["aoa_deg"]
    ).reset_index(drop=True)

    if len(data) != before:
        print(
            f"Dropped {before-len(data)} old-experiment rows "
            "with missing pressure values."
        )

    if data.empty:
        raise ValueError("No valid rows found in old experimental files.")

    return data


def load_new_eight_port_data(path: str | Path) -> pd.DataFrame:
    """Load the new 8-port CSV/Excel data and standardize sensor column names."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    # Detect file format from its extension.
    if path.suffix.lower() == ".csv":
        raw = pd.read_csv(path)
    elif path.suffix.lower() in [".xlsx", ".xls"]:
        raw = pd.read_excel(path, sheet_name=0)
    else:
        raise ValueError(
            f"Unsupported file format: {path.suffix}. "
            "Please provide a CSV or Excel file."
        )

    expected = [
        "New_Port_1_Old_Port_3",
        "New_Port_2_Old_Port_4",
        "New_Port_3_Old_Port_5",
        "New_Port_4_Old_Port_6",
        "New_Port_5_Old_Port_8",
        "New_Port_6_Old_Port_18",
        "New_Port_7_Old_Port_17",
        "New_Port_8_Old_Port_13"
    ]

    required_columns = ["AoA_deg", "Frame", *expected]
    missing = [c for c in required_columns if c not in raw.columns]

    if missing:
        raise ValueError(
            f"New 8-port file is missing columns: {missing}"
        )

    out = raw[required_columns].copy()

    out = out.rename(
        columns={
            "AoA_deg": "aoa_deg",
            "Frame": "frame"
        }
    )

    out.columns = [
        "aoa_deg",
        "frame",
        *[f"sensor_{i}" for i in range(1, 9)]
    ]

    out = out.apply(
        pd.to_numeric, errors="coerce"
    ).dropna().reset_index(drop=True)

    if out.empty:
        raise ValueError("No valid rows found in the new 8-port data.")

    return out


def make_snapshot_splits(
    data: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split within each AoA; all 20 targets from a snapshot stay together."""
    train_parts, val_parts, test_parts = [], [], []

    for _, group in data.groupby("aoa_deg", sort=True):
        group = group.sort_values("row_order").reset_index(drop=True)
        n = len(group)

        n_train = int(np.floor(0.70 * n))
        n_val = int(np.floor(0.15 * n))

        if (
            n_train < 1
            or n_val < 1
            or n - n_train - n_val < 1
        ):
            raise ValueError(
                f"Not enough snapshots at AoA={group.aoa_deg.iloc[0]} "
                "for train/val/test split."
            )

        train_parts.append(group.iloc[:n_train])
        val_parts.append(group.iloc[n_train:n_train+n_val])
        test_parts.append(group.iloc[n_train+n_val:])

    return tuple(
        pd.concat(parts, ignore_index=True)
        for parts in (train_parts, val_parts, test_parts)
    )


def build_coordinate_samples(
    snapshots: pd.DataFrame, config: dict
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Expand each snapshot into 20 (8 sensors + AoA + coordinate + surface) samples."""
    selected_ports = config["selected_sensor_ports"]

    if len(selected_ports) != 8:
        raise ValueError(
            "Expected exactly eight selected sensor ports in ports.json"
        )

    port_info = {
        int(p["port"]): p for p in config["ports"]
    }

    rows, targets, metadata = [], [], []

    for _, snapshot in snapshots.iterrows():
        sensor_values = [
            float(snapshot[f"port_{p}"])
            for p in selected_ports
        ]

        for target_port in range(1, 21):
            info = port_info[target_port]
            surface_code = (
                1.0 if info["surface"].lower() == "upper" else -1.0
            )

            rows.append(
                sensor_values
                + [
                    float(snapshot["aoa_deg"]),
                    float(info["x_c"]),
                    surface_code
                ]
            )

            targets.append(
                float(snapshot[f"port_{target_port}"])
            )

            metadata.append({
                "aoa_deg": float(snapshot["aoa_deg"]),
                "frame": snapshot["frame"],
                "target_port": target_port,
                "is_sensor_port": target_port in selected_ports,
                "surface": info["surface"],
                "x_c": float(info["x_c"])
            })

    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(targets, dtype=np.float32).reshape(-1, 1),
        pd.DataFrame(metadata)
    )
