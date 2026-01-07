# main_eval.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from sklearn.metrics import mean_absolute_error

from pytorch_forecasting.models import RecurrentNetwork
from pytorch_forecasting import TimeSeriesDataSet

from lstm_flood_forecasting.utils.data_loader import LSTMDataModule
from lstm_flood_forecasting.utils.metrics import compute_kge


def main():
    best_ckpt = "lstm_best.ckpt"
    csv_path = "TX_Gauges_FloodSegments_TFT_Input_NOV23.csv"

    if not os.path.exists(best_ckpt):
        raise FileNotFoundError("No checkpoint found. Run main_train.py first.")

    # ---- Data module ----
    data = LSTMDataModule(
        csv_path=csv_path,
        group_col="STAID",
        target_col="Streamflow",
        max_encoder_length=5 * 24,
        max_prediction_length=24,
        train_fraction=0.7,
        sample_frac=1.0,
        seed=42,
    )

    data.load_data()
    data.filter_low_variance_gauges()
    data.train_val_split()
    train_ds, val_ds = data.build_datasets()
    train_loader, val_loader = data.dataloaders()

    group_col = data.group_col
    target_col = data.target_col
    max_encoder_length = data.max_encoder_length
    max_prediction_length = data.max_prediction_length
    val_df = data.val_df

    # ---- Load checkpoint ----
    print("Loading best model:", best_ckpt)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = RecurrentNetwork.load_from_checkpoint(best_ckpt)
    model.to(device)
    model.eval()

    # ---- Predict globally ----
    with torch.no_grad():
        preds = model.predict(val_loader)

    if isinstance(preds, torch.Tensor):
        preds = preds.cpu().numpy()

    # Collect true and baseline
    all_true, all_base = [], []

    for x, y in val_loader:
        y_np = y[0].cpu().numpy() if isinstance(y, (tuple, list)) else y.cpu().numpy()
        all_true.append(y_np)

        last_obs = x["encoder_target"][:, -1].cpu().numpy()[:, None]
        baseline = np.repeat(last_obs, y_np.shape[1], axis=1)
        all_base.append(baseline)

    y_true = np.vstack(all_true)
    baseline_preds = np.vstack(all_base)

    n = min(preds.shape[0], y_true.shape[0])
    preds = preds[:n]
    y_true = y_true[:n]
    baseline_preds = baseline_preds[:n]

    print("\nGlobal Metrics:")
    print("MAE (LSTM):", mean_absolute_error(y_true.flatten(), preds.flatten()))
    print("KGE (LSTM):", compute_kge(y_true, preds))
    print("MAE (Baseline):", mean_absolute_error(y_true.flatten(), baseline_preds.flatten()))
    print("KGE (Baseline):", compute_kge(y_true, baseline_preds))

    # ---- Per-gauge KGE ----
    results = []
    unique_staids = val_df[group_col].unique()

    print(f"\nEvaluating per-gauge ({len(unique_staids)})...")

    for sta in unique_staids:
        val_g = val_df[val_df[group_col] == sta]
        if len(val_g) < (max_encoder_length + max_prediction_length):
            continue

        subset_ds = TimeSeriesDataSet.from_dataset(
            train_ds,
            val_g,
            predict=True,
            stop_randomization=True
        )
        loader = subset_ds.to_dataloader(batch_size=1, train=False, num_workers=0)

        with torch.no_grad():
            raw = model.predict(loader, mode="raw", return_x=True)

        preds_arr = raw.output["prediction"][0].squeeze(-1).cpu().numpy()
        obs_future = raw.x["decoder_target"][0].cpu().numpy()

        kge_sta = compute_kge(obs_future, preds_arr)
        mae_sta = mean_absolute_error(obs_future.flatten(), preds_arr.flatten())

        results.append({group_col: sta, "KGE": kge_sta, "MAE": mae_sta})

    results_df = pd.DataFrame(results)
    print("\nPer-gauge results head:")
    print(results_df.head())

    # ---- Plot KGE ----
    plt.figure(figsize=(14, 4))
    plt.subplot(1, 2, 1)
    plt.hist(results_df["KGE"], bins=40, edgecolor="black")
    plt.title("KGE per Gauge")

    plt.subplot(1, 2, 2)
    plt.boxplot(results_df["KGE"].dropna(), vert=False)
    plt.title("KGE Distribution")

    plt.tight_layout()
    plt.savefig("lstm_kge_per_gauge.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
