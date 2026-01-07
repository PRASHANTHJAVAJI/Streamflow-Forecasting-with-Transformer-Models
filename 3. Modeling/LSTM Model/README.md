# Flood Forecasting LSTM

A deep learning project for streamflow and flood forecasting using Long Short-Term Memory (LSTM) neural networks. This project implements a time series forecasting model to predict streamflow at multiple gauge stations, with support for multi-gauge training and evaluation.

## Features

- **Multi-gauge streamflow forecasting**: Train on multiple gauge stations simultaneously
- **LSTM-based architecture**: Uses PyTorch Forecasting's RecurrentNetwork for time series prediction
- **Comprehensive evaluation**: Includes global and per-gauge metrics (MAE, KGE)
- **Data preprocessing**: Automatic filtering of low-variance gauges and train/validation splitting
- **GPU support**: Automatic GPU detection and utilization when available
- **Model checkpointing**: Saves best model based on validation loss
- **Visualization**: Generates KGE distribution plots for analysis

## Project Structure

```
Flood Forecasting LSTM/
├── lstm_flood_forecasting/
│   ├── models/
│   │   ├── __init__.py
│   │   └── lstm_model.py          # LSTM model wrapper and training logic
│   └── utils/
│       ├── __init__.py
│       ├── data_loader.py          # Data loading and preprocessing
│       └── metrics.py              # Evaluation metrics (KGE)
├── main_train.py                   # Training script
├── main_eval.py                    # Evaluation script
├── run_all.py                      # Run training + evaluation pipeline
├── Process_to_run_LSTM_.py         # Alternative runner with unzip support
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## Installation

### Prerequisites

- Python 3.7+
- CUDA-capable GPU (optional, but recommended for faster training)

### Setup

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

If `requirements.txt` is empty, install the required packages manually:
```bash
pip install torch pytorch-lightning pytorch-forecasting pandas numpy matplotlib scikit-learn
```

3. Prepare your data file:
   - Place your CSV file in the project root directory
   - Default expected filename: `TX_Gauges_FloodSegments_TFT_Input_NOV23.csv`
   - Required columns:
     - `timestamp` or `DateTime`: Timestamp column
     - `STAID`: Station/gauge identifier
     - `streamflow` or `Streamflow`: Target variable
     - Static features: `BFI_AVE`, `ELEV_MEAN_M_BASIN`, `SLOPE_PCT`, `PERMAVE`
     - Time-varying features: `PotEvap`, `Rainf`, `Tair`

## Usage

### Quick Start

Run the complete pipeline (training + evaluation):
```bash
python run_all.py
```

### Step-by-Step

#### 1. Training

Train the LSTM model:
```bash
python main_train.py
```

This will:
- Load and preprocess the data
- Filter low-variance gauges
- Split data into training and validation sets
- Train the LSTM model with early stopping
- Save the best checkpoint to `lstm_best.ckpt`

#### 2. Evaluation

Evaluate the trained model:
```bash
python main_eval.py
```

This will:
- Load the best checkpoint
- Compute global metrics (MAE, KGE)
- Compute per-gauge metrics
- Generate visualization plots
- Save KGE distribution plot to `lstm_kge_per_gauge.png`

### Configuration

You can modify the following parameters in `main_train.py`:

**Data Parameters:**
- `csv_path`: Path to your CSV data file
- `group_col`: Column name for gauge/station grouping (default: "STAID")
- `target_col`: Target variable column (default: "Streamflow")
- `max_encoder_length`: Input sequence length in hours (default: 120 = 5 days)
- `max_prediction_length`: Forecast horizon in hours (default: 24 = 1 day)
- `train_fraction`: Fraction of data for training (default: 0.7)
- `sample_frac`: Fraction of data to sample (default: 1.0, set < 1.0 for downsampling)

**Model Parameters:**
- `learning_rate`: Learning rate (default: 5e-4)
- `hidden_size`: LSTM hidden layer size (default: 64)
- `rnn_layers`: Number of LSTM layers (default: 1)
- `dropout`: Dropout rate (default: 0.3)
- `max_epochs`: Maximum training epochs (default: 40)

## Model Architecture

The model uses PyTorch Forecasting's `RecurrentNetwork` (LSTM) with the following characteristics:

- **Architecture**: Multi-layer LSTM with dropout regularization
- **Normalization**: Group-based normalization (per gauge) with log1p transformation
- **Loss Function**: Mean Absolute Error (MAE)
- **Optimizer**: Adam with learning rate reduction on plateau
- **Regularization**: 
  - Dropout (configurable)
  - Gradient clipping (0.1)
  - Early stopping (patience: 10 epochs)

### Input Features

**Static Features** (per gauge):
- `BFI_AVE`: Base Flow Index Average
- `ELEV_MEAN_M_BASIN`: Mean Basin Elevation
- `SLOPE_PCT`: Slope Percentage
- `PERMAVE`: Average Permeability

**Time-Varying Known Features**:
- `PotEvap`: Potential Evaporation
- `Rainf`: Rainfall
- `Tair`: Air Temperature

**Time-Varying Unknown Features**:
- `Streamflow`: Target variable (also used as input)

## Evaluation Metrics

The model is evaluated using:

1. **Mean Absolute Error (MAE)**: Average absolute difference between predictions and observations
2. **Kling-Gupta Efficiency (KGE)**: Composite metric combining correlation, variability, and bias
   - KGE = 1 - √[(r-1)² + (α-1)² + (β-1)²]
   - Where r = correlation, α = variability ratio, β = bias ratio
   - Higher KGE values indicate better performance (optimal = 1.0)

Metrics are computed both globally (across all gauges) and per-gauge for detailed analysis.

## Output Files

After running the pipeline, you'll find:

- `lstm_best.ckpt`: Best model checkpoint (saved during training)
- `lstm_kge_per_gauge.png`: Visualization of KGE distribution across gauges
- `lightning_logs/`: TensorBoard logs for training monitoring

## Monitoring Training

View training progress with TensorBoard:
```bash
tensorboard --logdir lightning_logs
```

## Data Requirements

Your CSV file should contain:
- Time series data with timestamps
- Multiple gauge stations (identified by `STAID` or your group column)
- At least `max_encoder_length + max_prediction_length` time steps per gauge
- Required feature columns as listed in the Configuration section

## Notes

- The model automatically filters out gauges with very low variance (bottom 15th percentile)
- Training uses per-gauge time-based splitting to avoid data leakage
- The model supports missing timesteps in the data
- GPU is automatically used if available, otherwise falls back to CPU

## Troubleshooting

**Issue**: `FileNotFoundError: No checkpoint found`
- **Solution**: Run `main_train.py` first to train the model

**Issue**: Out of memory errors
- **Solution**: Reduce `batch_size` in `data_loader.py` or use `sample_frac < 1.0` for downsampling

**Issue**: No data after filtering
- **Solution**: Adjust `quantile_cutoff` in `filter_low_variance_gauges()` or check your data quality

## License

[Add your license information here]

## Contact

[Add your contact information here]

