from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_distribution(predictions: pd.DataFrame, output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for surface, group in predictions.groupby("surface"):
        group = group.sort_values("x_c")
        ax.plot(group["x_c"], group["pressure_pred"], label=f"{surface.title()} surface")
    ax.set_xlabel("x/c")
    ax.set_ylabel("Predicted pressure (source units)")
    ax.set_title(f"MH70 reconstructed pressure distribution — AoA {predictions.aoa_deg.iloc[0]:g}°")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
