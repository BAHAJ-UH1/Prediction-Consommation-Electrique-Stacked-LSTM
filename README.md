# ⚡ Prédiction de la Consommation Électrique — Stacked LSTM (Multivarié)

Predict household electricity consumption using a **3-layer Stacked LSTM** with multivariate time-series features, powered by PyTorch.

---

## 📖 Overview

This project trains a deep LSTM model on the [UCI Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) dataset (~2M minute-level readings from a single French household over 4 years).

The model takes a **60-step sliding window** of 9 features and predicts the next `Global_active_power` value.

---

## 🧠 Model Architecture

```
StackedLSTM(
  input_size  = 9 features
  hidden_size = 128
  num_layers  = 3   ← stacked
  dropout     = 0.3
  → Linear(128 → 1)
)
```

---

## 📊 Features Used

| Feature | Description |
|---|---|
| `Global_active_power` | **Target** — active power (kW) |
| `Global_reactive_power` | Reactive power (kW) |
| `Voltage` | Line voltage (V) |
| `Global_intensity` | Current intensity (A) |
| `Sub_metering_1` | Kitchen appliances |
| `Sub_metering_2` | Laundry appliances |
| `Sub_metering_3` | Water heater / AC |
| `hour` | Hour of the day (0–23) |
| `is_weekend` | Weekend flag (0/1) |

---

## 🗂️ Pipeline

```
1. Load data via kagglehub (auto-download)
2. Parse dates efficiently (post-load)
3. Feature Engineering (hour, dayofweek, is_weekend)
4. Normalise with MinMaxScaler → float32
5. Create sliding-window sequences (SEQ_LENGTH=60)
6. 80/20 train/test split with zero-copy torch.from_numpy()
7. Train StackedLSTM (GPU if available, tqdm progress bar)
8. Predict & inverse-transform
9. Evaluate — MAE & RMSE
```

---

## 🚀 Getting Started (Google Colab)

1. Open [Google Colab](https://colab.research.google.com/) and upload the notebook, or open it directly from GitHub.
2. Enable a GPU runtime: **Runtime → Change runtime type → T4 GPU**
3. Add your Kaggle credentials so `kagglehub` can download the dataset automatically:

```python
import os
os.environ["KAGGLE_USERNAME"] = "your_kaggle_username"
os.environ["KAGGLE_KEY"] = "your_kaggle_api_key"
```

> You can find your API key at [kaggle.com/settings](https://www.kaggle.com/settings) → **API → Create New Token**.

4. Run all cells top-to-bottom (**Runtime → Run all**). The dataset downloads automatically on first run — no manual file upload needed.

## 📦 Dependencies

All required libraries come pre-installed on Colab. `kagglehub` is the only extra install and is handled inside the notebook:

```python
!pip install -q kagglehub
```

---

## 📈 Evaluation Metrics

| Metric | Description |
|---|---|
| **MAE** | Mean Absolute Error (kW) |
| **RMSE** | Root Mean Squared Error (kW) |

---

## 🔑 Key Improvements (v2)

- **Memory-efficient data loading**: explicit `float32` dtypes + post-load date parsing
- **Pre-allocated NumPy arrays** in `create_sequences()` — avoids repeated list appending
- **Zero-copy tensor conversion** via `torch.from_numpy()` + manual `del X, y; gc.collect()`
- **GPU support**: model and batches automatically move to CUDA when available
- **Larger batch size** (4096 vs 64) for faster GPU throughput
- **`tqdm` progress bar** per epoch with live batch-loss display
- **Bug fix**: model `input_size` now correctly derived from `X_train` (post-split), not the deleted `X`
- **Auto dataset download** via `kagglehub` — no manual file upload needed

---

## 📁 Project Structure

```
.
├── README.md
└── Prédiction de la Consommation Électrique.ipynb   # main notebook
```