from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mh70_reconstruction.plotting import plot_distribution

pred = pd.read_csv(ROOT / "outputs/predicted_distribution.csv")
plot_distribution(pred, ROOT / "outputs/predicted_distribution.png")
print("Saved outputs/predicted_distribution.png")
