from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mh70_reconstruction.config import load_config
from mh70_reconstruction.data import load_old_experiments, build_coordinate_samples, make_snapshot_splits


def test_old_data_and_sample_dimensions():
    config = load_config(ROOT / "configs/ports.json")
    data = load_old_experiments(ROOT / "data/raw", config)
    assert len(data) == 250
    tr, va, te = make_snapshot_splits(data)
    X, y, meta = build_coordinate_samples(tr, config)
    assert X.shape[1] == 11
    assert y.shape[1] == 1
    assert len(X) == len(tr) * 20
    assert len(meta) == len(y)
