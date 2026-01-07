import time
import shutil
import torch
import lightning.pytorch as pl

from lightning.pytorch.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
)
from lightning.pytorch.loggers import TensorBoardLogger

from pytorch_forecasting.models import RecurrentNetwork
from pytorch_forecasting.metrics import MAE


class LSTMModelWrapper:
    """
    Wrapper class for training and evaluating a RecurrentNetwork (LSTM)
    using your existing hyperparameters.
    """

    def __init__(
        self,
        train_ds,
        learning_rate=5e-4,
        hidden_size=64,
        rnn_layers=1,
        dropout=0.3,
        max_epochs=40,
    ):
        self.train_ds = train_ds
        self.learning_rate = learning_rate
        self.hidden_size = hidden_size
        self.rnn_layers = rnn_layers
        self.dropout = dropout
        self.max_epochs = max_epochs

        # Build model from dataset
        self.model = RecurrentNetwork.from_dataset(
            train_ds,
            # optimization
            learning_rate=self.learning_rate,
            optimizer="adam",
            reduce_on_plateau_patience=5,
            # capacity / regularization
            hidden_size=self.hidden_size,
            rnn_layers=self.rnn_layers,
            dropout=self.dropout,
            # loss / output
            loss=MAE(),
            output_size=1,
            log_interval=20,
        )

    def fit(self, train_loader, val_loader, save_best_checkpoint_path=None):
        """
        Train the model and optionally copy the best checkpoint to a known path.
        """
        epochs = self.max_epochs

        checkpoint_callback = ModelCheckpoint(
            monitor="val_loss",
            save_top_k=1,
            mode="min",
        )

        early_stop_callback = EarlyStopping(
            monitor="val_loss",
            patience=10,
            min_delta=1e-4,
            mode="min",
        )

        lr_monitor = LearningRateMonitor(logging_interval="epoch")
        logger = TensorBoardLogger("lightning_logs", name="lstm_run")

        accelerator = "gpu" if torch.cuda.is_available() else "cpu"

        trainer = pl.Trainer(
            max_epochs=epochs,
            accelerator=accelerator,
            devices=1,
            precision=32,
            gradient_clip_val=0.1,
            callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
            logger=logger,
            enable_checkpointing=True,
        )

        start_time = time.time()
        trainer.fit(self.model, train_dataloaders=train_loader, val_dataloaders=val_loader)
        elapsed = time.time() - start_time

        h = int(elapsed // 3600)
        m = int((elapsed % 3600) // 60)
        s = int(elapsed % 60)
        print(f"\nTraining completed in {h}h {m}m {s}s ({elapsed:.2f} seconds).")

        best_path = checkpoint_callback.best_model_path
        if best_path:
            print("Best checkpoint:", best_path)
            # Optionally copy best checkpoint to a fixed path
            if save_best_checkpoint_path is not None:
                shutil.copy(best_path, save_best_checkpoint_path)
                print(f"Best checkpoint copied to: {save_best_checkpoint_path}")
        else:
            print("No checkpoint found.")

        return trainer

    def predict(self, dataloader, **kwargs):
        """
        Simple wrapper around model.predict.
        """
        self.model.eval()
        return self.model.predict(dataloader, **kwargs)
