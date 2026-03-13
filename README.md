# Machine Failure Detection — Hydraulic Accumulator Health Monitoring

## Project Overview

This project builds a **predictive maintenance system** for a hydro turbine's hydraulic governor. The specific problem being solved is:

> **Predict nitrogen leakage in the hydraulic accumulator before it causes a machine failure**, so maintenance can be scheduled proactively rather than reactively after a breakdown.

The hydraulic accumulator stores pressurised oil and nitrogen gas. When nitrogen slowly leaks out, the accumulator loses its buffering capacity — the pump has to work harder and more frequently, pressure decays faster, and eventually the system fails entirely. Since there are **no labelled failure events** in the data, this is a fully **unsupervised anomaly detection** problem.

The approach is inspired by a **Physics-Guided Variational Autoencoder (VAE)** framework, combining domain physics (how the pump and accumulator should behave when healthy) with a deep generative model that learns what "normal" looks like.

---

## Folder Structure

```
Machine Failure Detection/
│
├── data/                                  ← Raw input data (read-only)
│   ├── u2_pressure_train.xlsx             ← Training data (10,529 rows)
│   ├── u2_pressure_test_full.xlsx         ← Full test data (14,341 rows)
│   ├── u2_pressure_test_nominal.xlsx      ← Healthy reference data (2,543 rows)
│   └── u2_pressure_test_input.xlsx        ← Additional test input (1,877 rows)
│
├── outputs/                               ← All generated outputs
│   ├── full_transformed_train.csv         ← All 10,529 training rows + cycle features
│   ├── full_transformed_test.csv          ← All 14,341 test rows + cycle features
│   ├── vae_model.pth                      ← Saved VAE model weights (PyTorch)
│   ├── scaler.pkl                         ← Saved StandardScaler (scikit-learn)
│   ├── nominal_reference.json             ← Reference values & thresholds
│   ├── viz_vnh_leakage_risk.png           ← Plot: VNH & Leakage Risk over cycles
│   ├── viz_3d_manifold.png                ← Plot: 3D degradation manifold
│   ├── viz_vae_latent_space.png           ← Plot: VAE latent space clusters
│   ├── viz_recon_mahal.png                ← Plot: Reconstruction error & Mahalanobis
│   └── viz_future_trajectory.png          ← Plot: Forecasted future VNH trajectory
│
├── output_health_predictions.csv          ← Cycle-level health predictions (test)
├── output_future_trajectory.csv           ← 5-step future forecast
│
├── Model.ipynb                            ← Main pipeline notebook (19 cells)
├── EDA_Train.ipynb                        ← Exploratory data analysis notebook
├── requirements.txt                       ← Python dependencies
└── README.md                              ← This file
```

---

## The Data

### What does the data represent?

The sensors are measuring a **hydro turbine's hydraulic governor system** once every second. Think of it like a car's suspension system — the hydraulic accumulator absorbs shocks and keeps pressure stable. When it degrades (nitrogen leaks), the pump has to activate more often and pressure regulation becomes unstable.

### Columns in the raw data

| Column | Description |
|---|---|
| Time | Timestamp (1-second resolution) |
| Turbine Speed | RPM of the turbine |
| Adjustable Wing Spacing | Position of guide vanes |
| Adjustment Wing Difference | Asymmetry in vane positions |
| Active Power (MW) | Electrical power being generated |
| Active Power (Norm) | Normalised active power |
| Oil Pressure | Hydraulic oil pressure in the accumulator (bar) — **key signal** |
| Oil Temperature | Temperature of the hydraulic oil (°C) |
| Oil Level | Volume of oil in the system |
| Servo Position | Servo valve position |
| Servo Difference | Asymmetry in servo positions |
| Pump Downtime | Time the pump has been off |
| Pump Enabled Information | 1 = pump is ON, 0 = pump is OFF (train & test_full) |
| Pump Operation Time | How long the pump has been running (nominal data) |

### The four datasets

| File | Rows | Role |
|---|---|---|
| `u2_pressure_train.xlsx` | 10,529 | Model training — historical operation data |
| `u2_pressure_test_nominal.xlsx` | 2,543 | **Healthy reference baseline** — known-good operation, used to define "normal" |
| `u2_pressure_test_full.xlsx` | 14,341 | Test data — classify health and detect anomalies |
| `u2_pressure_test_input.xlsx` | 1,877 | Additional test input for future inference |

---

## How the Pipeline Works

The entire pipeline is in `Model.ipynb`. Here is a plain-English walkthrough of each step.

### Step 1 — Load Data (Cell 2)

All three main Excel files are loaded and timestamps are parsed and sorted. The shapes are printed to confirm the data loaded correctly.

### Step 2 — Extract Pump Cycles (Cell 3 & 4)

**Why cycles?** The pump doesn't run continuously — it switches ON to recharge the accumulator, then switches OFF and lets the stored pressure do the work. One complete ON→OFF cycle tells us a lot about system health:

- A **healthy** accumulator holds pressure for a long time (the pump doesn't need to switch ON again very soon).
- A **leaking** accumulator loses pressure quickly, forcing the pump to restart sooner.

The `extract_cycles()` function detects each ON/OFF transition by looking at when `Pump Enabled Information` changes, then extracts these features per cycle:

| Feature | Meaning |
|---|---|
| `Charge_Duration` | How many seconds the pump was ON (shorter = pump had to work harder) |
| `Retention_Duration` | How many seconds pressure was held after pump OFF (shorter = nitrogen leaking) |
| `P_min` | Pressure at the start of charging |
| `P_max` | Peak pressure reached (end of charging) |
| `Recharge_Efficiency` | Rate of pressure rise: (P_max − P_min) / Charge_Duration (bar/sec) |
| `Pressure_Decay` | Total pressure lost during retention: P_max − pressure just before next ON |
| `Pressure_Variation` | Standard deviation of pressure across the full cycle |
| `Oil_Temp_avg` | Average oil temperature during the cycle |

### Step 3 — Compute Physics-Based Health Index: X, Y, Z, VNH (Cell 5)

The **nominal (healthy) dataset** defines what normal looks like:

- `X_nom` = average retention duration in healthy operation
- `Y_nom` = average recharge efficiency in healthy operation
- `Z_nom` = average pressure decay in healthy operation

For every cycle in every dataset, three normalised ratios are computed:

| Variable | Formula | Interpretation |
|---|---|---|
| **X** | Retention_Duration / X_nom | > 1 means holding pressure longer than normal (good) |
| **Y** | Recharge_Efficiency / Y_nom | > 1 means recharging faster than normal (good) |
| **Z** | Pressure_Decay / Z_nom | > 1 means losing pressure faster than normal (bad) |

These are combined into the **VNH (Virtual Nitrogen Health) index**:

$$\text{VNH} = \frac{X \times Y}{Z}$$

- **VNH ≈ 1.0** → the system behaves exactly like the healthy reference (good)
- **VNH < 1.0** → something is degrading
- **VNH → 0** → severe degradation

`Leakage_Risk = 1 / VNH` is the inverse — higher means more risk.

### Step 4 — Mahalanobis Distance from Healthy Cluster (Cell 6)

VNH gives a single number, but the 3D point (X, Y, Z) carries more information about *how* the system is degrading. The **Mahalanobis distance** measures how far a cycle's (X, Y, Z) point is from the cluster of healthy points in the nominal data — it accounts for the natural spread and correlation of healthy behaviour.

- **Low distance** → cycle looks like healthy operation
- **High distance** → cycle is statistically different from healthy

Threshold is set at the 95th percentile of distances seen in the nominal data.

### Step 5 — Train a VAE on Healthy Cycles (Cells 7 & 8)

A **Variational Autoencoder (VAE)** is a neural network that learns a compact representation of normal data and can reconstruct it. It is trained **only on the nominal (healthy) cycles** so it learns what "normal" means.

The VAE has two parts:
- **Encoder**: compresses 6 cycle features into a 2D "latent space" point
- **Decoder**: reconstructs the original 6 features from that 2D point

When shown a healthy cycle, the VAE reconstructs it well (low error). When shown an anomalous cycle, the reconstruction is poor (high error) — the VAE has never seen that pattern before.

The 6 features used for VAE training:
`Charge_Duration`, `Retention_Duration`, `Recharge_Efficiency`, `Pressure_Decay`, `Pressure_Variation`, `Oil_Temp_avg`

Training is done for 1,000 epochs on the nominal cycles only.

### Step 6 — Compute Reconstruction Error & Flag Anomalies (Cell 9)

For every cycle (nominal, train, test), the trained VAE encodes and decodes it, then the **mean squared error** between the input and reconstruction is the anomaly score.

- `Recon_Error` = average squared difference per feature
- `VAE_Anomaly` = 1 if `Recon_Error` exceeds the 95th percentile of nominal reconstruction errors

### Step 7 — Counterfactual Future Trajectory (Cell 10)

This step answers: *"If the current degradation trend continues, what will the system look like in the next 5 pump cycles?"*

In the 2D latent space:
1. The healthy centroid is the average latent position of all nominal cycles.
2. The current position is the latent encoding of the last test cycle.
3. The **drift direction** — from healthy centroid toward the current position — represents the direction of degradation.
4. Future points are projected 0.5 steps further along this drift direction for each horizon.
5. The VAE Decoder converts each future latent point back into physical features, from which future VNH is computed.

### Step 8 — Classify Health State & Generate Alert (Cell 11)

| VNH Range | Health State | Alert |
|---|---|---|
| ≥ 0.90 | Healthy | No Action |
| 0.75 – 0.90 | Early Degradation | Watch |
| 0.55 – 0.75 | Moderate Degradation | Schedule Maintenance |
| < 0.55 | Severe Degradation | Urgent Maintenance |

### Steps 9–13 — Save Outputs (Cells 12–13)

- Cycle-level CSVs (one row per pump cycle) for train, nominal, and test
- Full-resolution CSVs (one row per raw 1-second measurement) with cycle features attached
- VAE model weights, scaler, and reference thresholds saved for future inference

### Steps 14–18 — Visualisations (Cells 14–18)

| Plot | What it shows |
|---|---|
| `viz_vnh_leakage_risk.png` | VNH and Leakage Risk trend across all test pump cycles with threshold bands |
| `viz_3d_manifold.png` | 3D scatter of X/Y/Z for nominal vs. test cycles, coloured by health state |
| `viz_vae_latent_space.png` | 2D latent space showing nominal, train, and test clusters + future trajectory arrow |
| `viz_recon_mahal.png` | Bar charts of reconstruction error and Mahalanobis distance per cycle |
| `viz_future_trajectory.png` | Historical VNH + 5-step future forecast connected by dotted line |

### Step 19 — Map Features Back to Every Raw Row (Cell 19)

The cycle-level results are projected back onto every original 1-second row. Each row gets the features of whichever pump cycle its timestamp falls within. Rows that fall outside any detected cycle (e.g., turbine idle periods) get `NaN` for cycle columns. This produces the full-resolution output files.

---

## Output Files Explained

### `outputs/full_transformed_train.csv` & `outputs/full_transformed_test.csv`

These are the most important output files. They contain **every original raw row** (10,529 for train, 14,341 for test) plus the following new columns:

| New Column | Type | Description |
|---|---|---|
| `Cycle` | int / NaN | Which pump cycle number this row belongs to |
| `Charge_Duration` | float | Duration of the charging (pump ON) phase in seconds |
| `Retention_Duration` | float | Duration of the retention (pump OFF) phase in seconds |
| `Recharge_Efficiency` | float | Rate of pressure rise during charging (bar/sec) |
| `Pressure_Decay` | float | Total pressure drop during retention (bar) |
| `X` | float | Normalised retention ratio vs. healthy reference |
| `Y` | float | Normalised recharge efficiency ratio vs. healthy reference |
| `Z` | float | Normalised pressure decay ratio vs. healthy reference |
| `VNH` | float | Virtual Nitrogen Health index (1.0 = fully healthy) |
| `Leakage_Risk` | float | Inverse of VNH (higher = more risk) |
| `Mahalanobis_Dist` | float | Statistical distance from the healthy cluster |
| `Recon_Error` | float | VAE reconstruction error (anomaly score) |
| `VAE_Anomaly` | int | 1 = anomaly detected by VAE, 0 = normal |
| `Health_State` | str | One of: Healthy / Early Degradation / Moderate Degradation / Severe Degradation |
| `Alert` | str | One of: No Action / Watch / Schedule Maintenance / Urgent Maintenance |

Rows outside any pump cycle have `NaN` for all new columns — the original sensor readings are always preserved.

### `outputs/vae_model.pth`

The trained VAE model weights saved in PyTorch format. To reload:

```python
import torch
vae = VAE(input_dim=6, latent_dim=2)
vae.load_state_dict(torch.load('outputs/vae_model.pth'))
vae.eval()
```

### `outputs/scaler.pkl`

The `StandardScaler` fitted on the nominal cycles. Must be applied to any new data before passing it through the VAE:

```python
import pickle
with open('outputs/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
new_data_scaled = scaler.transform(new_data[FEATURES])
```

### `outputs/nominal_reference.json`

Contains the reference values used to compute X, Y, Z, and the anomaly thresholds:

```json
{
  "X_nom": <nominal retention duration mean>,
  "Y_nom": <nominal recharge efficiency mean>,
  "Z_nom": <nominal pressure decay mean>,
  "mahal_threshold": <95th pct of Mahalanobis distances on nominal>,
  "recon_threshold": <95th pct of VAE reconstruction errors on nominal>,
  "FEATURES": [...],
  "LATENT_DIM": 2
}
```

---

## Setup & Running the Notebook

### Requirements

- Python 3.11+
- A virtual environment is already set up in `venv/`

### Install dependencies

```bash
# From the project root
.\venv\Scripts\activate
pip install -r requirements.txt
```

### `requirements.txt`

```
numpy
pandas
scipy
scikit-learn
torch
openpyxl
matplotlib
```

### Run the pipeline

Open `Model.ipynb` in VS Code or Jupyter and run all 19 cells in order (Kernel → Run All). The full pipeline takes about 1–2 minutes — most of the time is spent loading the Excel files and training the VAE for 1,000 epochs.

---

## Key Concepts Explained Simply

### What is a Variational Autoencoder (VAE)?

Imagine teaching someone by only showing them examples of **perfect, healthy** pump cycles until they deeply understand what "normal" looks like. Now when you show them a faulty cycle, they immediately notice something is off because it doesn't match their experience of normal. The VAE works the same way — it's trained exclusively on healthy data, so anything unusual produces a high reconstruction error.

### Why use pump cycles instead of raw time-series?

Raw sensor readings are just 1-second snapshots. A single pressure reading of 150 bar doesn't tell you much — is that normal? Depends on what the pump was doing. A **pump cycle** gives context: how long did it take to reach that pressure, how quickly is it leaking, how efficiently did the pump charge it? These contextual features make patterns much clearer.

### Why Mahalanobis distance instead of simple Euclidean distance?

Euclidean distance treats all directions equally. If the healthy cluster is naturally elongated in one direction (e.g., retention duration varies a lot in normal operation but recharge efficiency barely changes), then a simple Euclidean distance would flag normal variation as anomalous. Mahalanobis distance compensates for this by accounting for the natural shape and spread of the healthy cluster.

### Why is the VNH threshold 0.90 / 0.75 / 0.55?

These are physics-informed heuristic thresholds: a VNH of 0.90 means the system retains ~90% of healthy performance; 0.75 means noticeable degradation is occurring; below 0.55 means the system is in severe distress. These can be tuned based on domain expert knowledge or calibrated against known failure events if labels become available in the future.

---

## Limitations & Future Work

- **No ground truth labels** — the health state thresholds (0.90, 0.75, 0.55) are physics-informed estimates, not calibrated against confirmed failures. If historical failure timestamps become available, these thresholds can be optimised.
- **Small number of cycles** — the nominal dataset contains only 4 healthy cycles, which limits the robustness of the Mahalanobis covariance estimation and VAE training.
- **VAE trained on few samples** — 4 nominal cycles is a very small training set. The model is regularised (KL divergence term in the loss) to prevent overfitting, but more nominal data would improve reliability.
- **`u2_pressure_test_input.xlsx`** — this file (1,877 rows) has no pump enabled column and has not been processed through the pipeline yet. It can be added with minor modifications to the cycle extraction logic.
- **Real-time inference** — the saved `vae_model.pth`, `scaler.pkl`, and `nominal_reference.json` are everything needed to run inference on new data without re-training.
