# MH70 Model 2 — Sparse-Pressure Reconstruction

A GitHub-ready Python project for reconstructing the MH70 airfoil surface-pressure distribution from eight optimally selected pressure taps.

## Research objective

Given eight measured pressures and an angle of attack, estimate pressure at a requested chordwise coordinate on either the upper or lower surface:

\[
\widehat p = f_\theta(P_1,\ldots,P_8,\alpha,x/c,s)
\]

where `s = +1` for the upper surface and `s = -1` for the lower surface. Querying the trained model over a grid produces a continuous-looking reconstructed distribution at any chosen resolution.

**Important:** The current implementation predicts the same raw pressure quantity/units stored in the Excel files. It does not label the result as pressure coefficient `Cp`, because the uploaded sheets do not identify the freestream static pressure and dynamic pressure needed for

\[
C_p = \frac{p-p_\infty}{q_\infty},\qquad q_\infty=\tfrac12\rho U_\infty^2.
\]

Once those reference quantities and the pressure units are confirmed, a documented conversion can be added. Do not compare raw pressure values from different operating conditions as Cp without this conversion.

## Repository layout

```text
mh70-model2/
├── configs/
│   └── ports.json                 # Actual 20-port geometry and selected sensors
├── data/
│   └── raw/                       # Supplied original and new Excel files
├── outputs/                       # Trained weights, metrics, predictions, plots
├── scripts/
│   ├── inspect_data.py
│   └── plot_prediction.py
├── src/mh70_reconstruction/
│   ├── config.py                  # Configuration loader
│   ├── data.py                    # Excel ingestion, split, training samples
│   ├── model.py                   # Coordinate-conditioned PyTorch MLP
│   ├── train.py                   # Training and held-out evaluation
│   ├── evaluate.py                # Metrics by AoA and unmeasured port
│   ├── predict.py                 # Eight-sensor inference at arbitrary x/c grid
│   ├── metrics.py
│   └── plotting.py
├── tests/
├── requirements.txt
└── pyproject.toml
```

## Sensor mapping

The eight input sensors are kept in this exact order throughout training and inference:

| Input feature | Original port | Surface | Physical x/c |
|---|---:|---|---:|
| sensor_1 | 3 | Upper | 0.10 |
| sensor_2 | 4 | Upper | 0.15 |
| sensor_3 | 5 | Upper | 0.25 |
| sensor_4 | 6 | Upper | 0.35 |
| sensor_5 | 8 | Upper | 0.55 |
| sensor_6 | 18 | Lower | 0.70 |
| sensor_7 | 17 | Lower | 0.55 |
| sensor_8 | 13 | Lower | 0.05 |

The physical port coordinates in `configs/ports.json` are taken from the user's 20-port coordinate table, not the estimated coordinates displayed by the Model 1 selection output.

## Method

1. Read the five original 20-port experiment workbooks (50 observations per AoA in the supplied files).
2. Extract the eight selected sensor pressures from the corresponding 20-port rows. The same eight readings form the sparse input for all target-coordinate samples from that snapshot.
3. Expand each snapshot into 20 supervised coordinate samples, one for each measured pressure port. Each feature row has 11 values: eight sensor pressures, AoA, target `x/c`, and surface code. The target is the measured pressure at that port.
4. Split snapshots chronologically within each AoA into 70% training, 15% validation, and 15% test. The 20 coordinate rows derived from a snapshot always stay in the same split. This reduces leakage between related rows.
5. Standardize features and target using training data only. Train an MLP with hidden widths 128-128-64-32 and early stopping based on validation loss.
6. Evaluate on held-out original experimental snapshots at the measured port coordinates.
7. At inference, read one eight-port row and query the trained model over a uniform `x/c` grid on both surfaces.

## Setup (Windows PowerShell)

```powershell
cd mh70-model2
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Run

Inspect the files and row counts:

```powershell
python scripts/inspect_data.py
```

Train Model 2:

```powershell
python -m mh70_reconstruction.train --epochs 1500
```

Generate 100 points per surface from row 0 of the new eight-port workbook:

```powershell
python -m mh70_reconstruction.predict --row-index 0 --points 100
```

Recompute evaluation tables (including the 12 unmeasured target ports only):

```powershell
python -m mh70_reconstruction.evaluate
```

Plot the generated distribution:

```powershell
python scripts/plot_prediction.py
```

Run tests:

```powershell
pytest
```

## Outputs

- `outputs/model2/model.pt`: trained PyTorch model weights
- `outputs/model2/x_scaler.joblib`, `y_scaler.joblib`: fitted training scalers
- `outputs/model2/training_metadata.json`: test metrics and training metadata
- `outputs/model2/training_history.csv`: training/validation loss history
- `outputs/model2/test_predictions.csv`: held-out test predictions at the 20 taps, marked as selected-sensor or unmeasured target
- `outputs/model2/evaluation_report.json`: overall and unmeasured-port-only metrics
- `outputs/model2/metrics_by_aoa.csv`, `metrics_by_unmeasured_port.csv`: detailed metrics
- `outputs/predicted_distribution.csv`: requested upper/lower surface predictions
- `outputs/predicted_distribution.png`: reconstructed distribution plot

## Scientific limitations to state in the report

- There are 250 original experimental snapshots total (50 at each of five AoAs), not thousands of independent full-field labels. The 10,000-row new workbook is an eight-sensor input dataset and does not contain full-distribution labels.
- The training target exists only at the 20 original pressure-tap coordinates. A query between taps is a model-based interpolation; it is not a directly measured value. Predictions outside the span of the tap coordinates are extrapolations and should be treated cautiously.
- The eight selected sensor-port targets are included in the 20-port training target vector, but they are also present in the input. Therefore, report reconstruction accuracy on the 12 unmeasured ports separately; do not use the all-port score alone to claim sparse reconstruction performance.
- The original and new datasets have different sample counts. Their row numbers/frames are not assumed to correspond. The new data is used for inference, not as paired 20-port ground truth.
- The model is trained and tested on the five supplied AoAs. A 12-degree query is an interpolation in AoA, not an independently validated result unless actual 12-degree reference measurements are obtained.
- The model currently predicts raw pressure in source units. Convert to Cp only after confirming the measurement unit, static-pressure reference, density and freestream velocity/dynamic pressure.
- A 70/15/15 chronological split is used within each AoA. With only 50 observations per AoA, uncertainty in reported performance remains substantial. Repeated frames may be temporally correlated.

## Next research improvements

1. Compare this coordinate-conditioned MLP against a direct 20-output MLP and a POD/autoencoder latent reconstruction baseline.
2. Report metrics separately by AoA, surface and chordwise region.
3. Quantify uncertainty (e.g., ensembles or Monte Carlo dropout) before making claims about reliability.
4. Obtain a reference distribution at a held-out AoA such as 12 degrees for a genuinely independent unseen-AoA validation.
