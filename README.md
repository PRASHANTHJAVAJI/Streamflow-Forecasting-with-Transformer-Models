# Streamflow Forecasting with Transformer-based Models 

This repository presents an end-to-end framework for streamflow forecasting using transformer-based and deep learning time series models. The project focuses on river gauges across Texas, a flood-prone region, with the objective of improving short- to medium-term hydrological forecasting and supporting flood early warning applications.

Rather than centering on a single architecture, this work provides a comparative and extensible modeling pipeline that evaluates three deep learning architectures approaches for hydrological prediction.

## 🎯 Project Overview

The primary objective is to predict streamflow at selected Texas river gauges using historical hydrometeorological data and to assess model performance in the context of flood forecasting and early warning systems.

Key goals include: 
1. Evaluating the effectiveness of transformer-based models for streamflow prediction
2. Comparing transformers architectures 
3. Identifying data quality and gauge characteristics that influence predictability
4. Supporting probabilistic forecasting and uncertainty quantification

## End - to - End Forecasting Pipeline
The project implements a complete pipeline for streamflow forecasting, including:
- **Data Collection & Preprocessing**: Extraction and processing of gauge data from NetCDF source files
- **Exploratory Data Analysis**:Assessment of missing data patterns, gauge quality, and predictability challenges
- **Model Development**:Implementation and hyperparameter tuning of multiple deep learning models
     - LSTM
     - Temporal Fusion Transformer (TFT)
     - PatchTST (transformer-based time series model)
- **Evaluation & Comparison**: Model performance is assessed through quantitative metrics, including MAE and KGE, to compare deterministic and probabilistic forecasting capabilities.

## 📁 Project Structure

```
├── data/
│   ├── raw/                    # Raw datasets (not tracked in GitHub)
│   ├── processed/              # Cleaned and model-ready data
│
├── Data_Wrangling/
│   ├── Step1_Selecting_Observable_Texas_Gauges.ipynb # Extracts raw gauge and forcing data
│   ├── Step2_Creating_TX_Streamflow_Dataset.ipynb # Extract hourly streamflow data
│   ├── Step3_Creating_All_TX_Timeseries_Variables_Dataset.ipynb # Merge streamflow with meteorological forcings
│   ├── Step4_Extracting_Flood_Segments.ipynb # Extracts event-centered flood segments
│
├── EDA/
│   ├── EDA_of_Streamflow_Data_Gaps_and_Flood_Rarity_TX.py  # Data exploration and visualization
│
├── Modeling/
│   ├── LSTM Model
│   ├── TFT Model
│      ├── main_train.ipynb        # Model training entry point
│      ├── main_eval.ipynb         # Model evaluation and metrics computation
│      ├── Process_to_run_TFT.ipynb    # End-to-end TFT workflow (recommended starting point)
│      ├── tft_flood_forecasting_models_tft_model.ipynb   # TFT architecture definition                   
│      ├── tft_flood_forecasting_utils_data_loader.ipynb   # Data loading and batching utilities
│      ├── tft_flood_forecasting_utils_metrics.ipynb
│   ├── PatchTST Model
│       ├── PatchTSTModelAndEval.ipynb # Comprehensive end-to-end Patch implementation 
│      
├── outputs/
│   ├── figures/                # Plots and visualizations
│   ├── predictions/            # Model prediction outputs
│
├── requirements.txt
├── README.md
```

## 🚀 Quick Start

# Dataset Access Instructions 
Due to data size constraints, raw datasets are not included in this repository. The full dataset is hosted externally and can be accessed via Google Drive.

   - Download the raw NetCDF files from the provided Google Drive link
     - https://drive.google.com/drive/folders/15dk6qlU38LqsUkf9hiIZHXGtzzrDfl-q?usp=drive_link
   - Place the files in data/raw/
   - Update file paths in the preprocessing scripts if needed

### 1. Environment Setup

```bash
# Clone the repository
git clone <repository-url>
cd streamflow-forecasting

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation

Before running the models, you need to prepare your data:

```bash
# Create data directories
mkdir -p data/{raw,processed,outputs}

# Place your NetCDF files in data/raw/
# Update file paths in the scripts as needed
```

### 3. Run the Pipeline

#### Data Wrangling 
```bash

python Data_Wrangling/Step1_Selecting_Observable_Texas_Gauges.py
python Data_Wrangling/Step2_Creating_TX_Streamflow_Dataset.py
python Data_Wrangling/Step3_Creating_All_TX_Timeseries_Variables_Dataset.py
python Data_Wrangling/Step4_Extracting_Flood_Segments.py

```

The final processed and flood-segmented dataset produced by this pipeline is already saved in the 0. Data/ folder and can be used directly for model training and evaluation without rerunning the data wrangling notebooks.

Users who wish to reproduce the dataset from raw inputs may rerun the data wrangling notebooks. Each notebook outputs a CSV file that serves as the input for the subsequent step in the pipeline. In this case, file paths within each notebook should be updated to reflect the user’s local directory structure, as input and output locations depend on the paths specified.

The final notebook, Step 4, generates the dataset used by all downstream models.

#### Exploratory Data Analysis
```bash
python EDA/EDA_of_Streamflow_Data_Gaps_and_Flood_Rarity_TX.py
```

#### Model Training
```bash
# Run TFT Model
python Modeling/TFT_Model/Process_to_run_TFT.py
OR
# run all scripts 
python main_train.py                     # Model training entry point
python main_eval.py                      # Model evaluation and metrics computation
python Process_to_run_TFT.py             # End-to-end TFT workflow (recommended starting point)
python tft_flood_forecasting_models_tft_model.py     # TFT architecture definition
python tft_flood_forecasting_utils_data_loader.py    # Data loading and batching utilities
python tft_flood_forecasting_utils_metrics.py        # Metrics computation utilities

```

## 📊 Key Features

### Data Processing
- **Gauge Selection**: Texas-wide gauge selection with strict quality controls
- **Quality Control**: Flood-focused segmentation to address class imbalance and identifying flood-prone gauges with continuous data
- **Missing Data Handling**: Explicit handling of missing data and temporal gaps
- **Feature Engineering**: Time-based features (hour, day, month)

### Model Architecture
- **Transformer-based Models**: Transformer-based architectures for long-range dependency modeling (TFT + PatchTST)
- **Multi-quantile Prediction**: Uncertainty quantification with 7 quantiles
- **Group Normalization**: Per-gauge normalization strategies
- **Attention Mechanisms**: Interpretable feature importance

### Evaluation Metrics
- **MAE (Mean Absolute Error)**: Primary evaluation metric
- **KGE (Kling-Gupta Efficiency)**: Additional performance measure
- **Quantile Loss**: Probabilistic forecasting evaluation

## 🔧 Configuration

### Model Parameters
- **Encoder Length**: 7 days (168 hours) of historical data
- **Prediction Length**: 24 hours forecast horizon

## 📈 Results

Initial results indicate that transformer-based models are highly sensitive to data continuity, normalization strategies, and hyperparameter choices. While persistence baselines remain competitive for some gauges, transformer architectures demonstrate strong potential when trained on high-quality, well-segmented datasets.

## 🛠️ Dependencies

### Core Libraries
- **PyTorch**: Deep learning framework
- **Lightning**: High-level PyTorch wrapper
- **PyTorch Forecasting**: Time series forecasting toolkit
- **XArray**: Multi-dimensional data arrays
- **NetCDF4**: NetCDF file format support

### Data Processing
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **GeoPandas**: Geospatial data processing
- **Cartopy**: Geospatial projections

### Visualization
- **Matplotlib**: Basic plotting
- **Seaborn**: Statistical visualization
- **Plotly**: Interactive plots

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```python
   # Reduce batch size in model configuration
   batch_size = 32  # Instead of 64
   ```

2. **Missing Data Files**
   ```bash
   # Ensure data files are in correct locations
   # Update file paths in scripts
   ```

3. **Dependency Conflicts**
   ```bash
   # Use specific versions from requirements.txt
   pip install --force-reinstall -r requirements.txt
   ```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📚 References

- [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363)
- [PyTorch Forecasting Documentation](https://pytorch-forecasting.readthedocs.io/)
- [Lightning Documentation](https://lightning.ai/docs/)

## 📞 Contact

For questions or support, please open an issue in the repository or contact the development team.

---

**Note**: This project is designed for research and educational purposes. Please ensure you have appropriate data access permissions and follow relevant data usage guidelines.



