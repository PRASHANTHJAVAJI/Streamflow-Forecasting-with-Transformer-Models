# main_train.py

import logging
import torch

from lstm_flood_forecasting.utils.data_loader import LSTMDataModule
from lstm_flood_forecasting.models.lstm_model import LSTMModelWrapper

logging.basicConfig(level=logging.INFO)


def main():
    # ---- Data module ----
    data = LSTMDataModule(
        csv_path="TX_Gauges_FloodSegments_TFT_Input_NOV23.csv",
        group_col="STAID",
        target_col="Streamflow",
        max_encoder_length=5 * 24,
        max_prediction_length=24,
        train_fraction=0.7,
        sample_frac=1.0,
        seed=42,
    )

    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    data.load_data()
    data.filter_low_variance_gauges()
    data.train_val_split()
    data.optional_downsample()
    train_ds, val_ds = data.build_datasets()
    train_loader, val_loader = data.dataloaders()

    # ---- Model ----
    lstm = LSTMModelWrapper(
        train_ds=train_ds,
        learning_rate=5e-4,
        hidden_size=64,
        rnn_layers=1,
        dropout=0.3,
        max_epochs=40,
    )

    # Train & save best checkpoint
    best_ckpt = "lstm_best.ckpt"
    lstm.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        save_best_checkpoint_path=best_ckpt,
    )

    print(f"\nTraining complete. Best model saved at: {best_ckpt}")


if __name__ == "__main__":
    main()
