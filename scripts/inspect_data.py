from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mh70_reconstruction.config import load_config
from mh70_reconstruction.data import load_old_experiments, load_new_eight_port_data

config = load_config(ROOT / "configs/ports.json")
old = load_old_experiments(ROOT / "data/raw", config)
new = load_new_eight_port_data(ROOT / "data/raw/new_8port_data.xlsx")
print("OLD 20-PORT DATA")
print(old.groupby("aoa_deg").size())
print("Old shape:", old.shape)
print("NEW 8-PORT DATA")
print(new.groupby("aoa_deg").size())
print("New shape:", new.shape)
print("Selected sensor ports:", config["selected_sensor_ports"])
