from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import regression_metrics


def evaluate_file(path: str | Path, output_dir: str | Path) -> dict:
    data = pd.read_csv(path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reports: dict[str, object] = {}
    for label, subset in {
        "all_20_ports": data,
        "unmeasured_12_ports_only": data.loc[~data["is_sensor_port"].astype(bool)]
    }.items():
        reports[label] = regression_metrics(subset.pressure_true, subset.pressure_pred)

    by_aoa = []
    for aoa, group in data.groupby("aoa_deg"):
        withheld = group.loc[~group["is_sensor_port"].astype(bool)]
        row = {"aoa_deg": float(aoa), "n_unmeasured_targets": len(withheld)}
        if len(withheld):
            row.update(regression_metrics(withheld.pressure_true, withheld.pressure_pred))
        by_aoa.append(row)
    by_port = []
    for port, group in data.loc[~data["is_sensor_port"].astype(bool)].groupby("target_port"):
        row = {"target_port": int(port), "surface": group.surface.iloc[0], "x_c": float(group.x_c.iloc[0])}
        row.update(regression_metrics(group.pressure_true, group.pressure_pred))
        by_port.append(row)

    reports["by_aoa_unmeasured_only"] = by_aoa
    reports["by_unmeasured_port"] = by_port
    with (output_dir / "evaluation_report.json").open("w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)
    pd.DataFrame(by_aoa).to_csv(output_dir / "metrics_by_aoa.csv", index=False)
    pd.DataFrame(by_port).to_csv(output_dir / "metrics_by_unmeasured_port.csv", index=False)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Report Model 2 reconstruction metrics")
    parser.add_argument("--predictions", default="outputs/model2/test_predictions.csv")
    parser.add_argument("--output-dir", default="outputs/model2")
    args = parser.parse_args()
    print(json.dumps(evaluate_file(args.predictions, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
