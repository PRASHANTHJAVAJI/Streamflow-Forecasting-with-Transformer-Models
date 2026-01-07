import logging
import numpy as np
import pandas as pd

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer


class LSTMDataModule:
    """
    Handles:
      - Data loading
      - Low-variance gauge filtering
      - Train/val splitting per gauge
      - Optional downsampling
      - TimeSeriesDataSet construction
      - Dataloaders
    """

    def __init__(
        self,
        csv_path,
        group_col="STAID",
        target_col="Streamflow",
        max_encoder_length=5 * 24,
        max_prediction_length=24,
        train_fraction=0.7,
        sample_frac=1.0,
        seed=42,
    ):
        self.csv_path = csv_path
        self.group_col = group_col
        self.target_col = target_col
        self.max_encoder_length = max_encoder_length
        self.max_prediction_length = max_prediction_length
        self.train_fraction = train_fraction
        self.sample_frac = sample_frac
        self.seed = seed

        self.df = None
        self.train_df = None
        self.val_df = None
        self.train_ds = None
        self.val_ds = None

    # ---- Data steps ----
    def load_data(self):
        """Load and basic preprocess of the dataset."""
        df = pd.read_csv(self.csv_path)

        df = df.rename(
            columns={
                "timestamp": "DateTime",
                "streamflow": self.target_col,
            }
        )

        df["DateTime"] = pd.to_datetime(df["DateTime"])
        df[self.group_col] = df[self.group_col].astype(str)

        df = df.sort_values([self.group_col, "DateTime"])

        # per-gauge index
        df["time_idx_group"] = df.groupby(self.group_col).cumcount()

        # global time index in hours
        df["time_idx"] = (
            (df["DateTime"] - df["DateTime"].min()) / pd.Timedelta(hours=1)
        ).astype(int)

        self.df = df
        logging.info(f"Loaded data with {len(df)} rows.")
        return df

    def filter_low_variance_gauges(self, quantile_cutoff=0.15):
        """Remove very low-variance gauges (as in your original script)."""
        df = self.df.copy()
        gauge_stats = df.groupby(self.group_col)[self.target_col].std().fillna(0)
        cutoff = gauge_stats.quantile(quantile_cutoff)
        remove_ids = gauge_stats[gauge_stats <= cutoff].index.tolist()

        df = df[~df[self.group_col].isin(remove_ids)].copy()
        self.df = df
        logging.info(
            f"Filtered low-variance gauges. Kept {df[self.group_col].nunique()} gauges."
        )
        return df

    def train_val_split(self):
        """Per-gauge split with encoder overlap, mirroring your original logic."""
        df = self.df.copy()
        df["split"] = "Validation"

        for sta, g in df.groupby(self.group_col):
            n = len(g)
            if n < (self.max_encoder_length + self.max_prediction_length):
                continue

            cutoff_idx = int(n * self.train_fraction)
            adjusted_cutoff = max(cutoff_idx - self.max_encoder_length, 0)
            mask = (df[self.group_col] == sta) & (
                df["time_idx_group"] <= adjusted_cutoff
            )
            df.loc[mask, "split"] = "Train"

        training = df[df["split"] == "Train"].copy()
        validation = df[df["split"] == "Validation"].copy()

        # Drop gauges without training samples
        valid_staids = training[self.group_col].unique()
        validation = validation[validation[self.group_col].isin(valid_staids)].copy()

        self.train_df = training.reset_index(drop=True)
        self.val_df = validation.reset_index(drop=True)

        logging.info(
            f"Train rows: {len(self.train_df)}, Val rows: {len(self.val_df)} "
            f"| Train gauges: {self.train_df[self.group_col].nunique()}, "
            f"Val gauges: {self.val_df[self.group_col].nunique()}"
        )

        return self.train_df, self.val_df

    def optional_downsample(self):
        """Optional per-gauge downsampling (as in your original script)."""
        if self.sample_frac >= 1.0:
            return self.train_df, self.val_df

        rng = np.random.RandomState(self.seed)

        def _sample_group(g):
            return g.sample(frac=self.sample_frac, random_state=rng)

        train_subset = (
            self.train_df.groupby(self.group_col, group_keys=False)
            .apply(_sample_group)
            .reset_index(drop=True)
        )
        val_subset = (
            self.val_df.groupby(self.group_col, group_keys=False)
            .apply(_sample_group)
            .reset_index(drop=True)
        )

        self.train_df = train_subset
        self.val_df = val_subset

        logging.info(
            f"Downsampled: Train rows={len(self.train_df)}, Val rows={len(self.val_df)}"
        )
        return self.train_df, self.val_df

    # ---- Dataset & dataloaders ----
    def build_datasets(self):
        """Create TimeSeriesDataSet for LSTM."""
        static_features = ["BFI_AVE", "ELEV_MEAN_M_BASIN", "SLOPE_PCT", "PERMAVE"]
        time_varying_known = ["PotEvap", "Rainf", "Tair"]
        time_varying_unknown = [self.target_col]

        static_categoricals = [self.group_col]
        time_varying_known_categoricals = []

        self.train_ds = TimeSeriesDataSet(
            self.train_df,
            time_idx="time_idx",
            target=self.target_col,
            group_ids=[self.group_col],
            static_categoricals=static_categoricals,
            static_reals=static_features,
            time_varying_known_categoricals=time_varying_known_categoricals,
            time_varying_known_reals=time_varying_known,
            time_varying_unknown_reals=time_varying_unknown,
            target_normalizer=GroupNormalizer(
                groups=[self.group_col],
                transformation="log1p",
            ),
            max_encoder_length=self.max_encoder_length,
            max_prediction_length=self.max_prediction_length,
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
            allow_missing_timesteps=True,
        )

        self.val_ds = TimeSeriesDataSet.from_dataset(
            self.train_ds,
            self.val_df,
            predict=True,
            stop_randomization=True,
        )

        return self.train_ds, self.val_ds

    def dataloaders(self, batch_size_train=64, batch_size_val=64):
        train_loader = self.train_ds.to_dataloader(
            train=True,
            batch_size=batch_size_train,
            num_workers=8,
            pin_memory=True,
        )
        val_loader = self.val_ds.to_dataloader(
            train=False,
            batch_size=batch_size_val,
            num_workers=8,
            pin_memory=True,
        )
        return train_loader, val_loader
