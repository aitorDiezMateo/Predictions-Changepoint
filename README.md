# Energy Load Prediction System

A comprehensive energy load prediction system that uses a two-stage machine learning approach to forecast energy consumption based on weather conditions and temporal features.

## Overview

This system predicts energy load using a sophisticated two-stage approach:

1. **Cluster Classification**: Uses pickle (.pkl) models to classify daily weather and temporal features into clusters
2. **Load Prediction**: Uses cluster-specific linear regression parameters to predict energy load for specific hours

The system is designed to handle daily input features and predict hourly energy loads, making it suitable for energy management and planning applications.

## Key Features

- ✅ **Daily-to-Hourly Prediction**: Input daily characteristics, get hourly load predictions
- ✅ **Cluster-Based Modeling**: Improves prediction accuracy by grouping similar conditions
- ✅ **Flexible Model Support**: Supports scikit-learn models saved as pickle files
- ✅ **Batch Processing**: Predict multiple days and hours efficiently
- ✅ **Robust Error Handling**: Graceful handling of missing data and edge cases
- ✅ **Flexible API**: Single predictions or batch processing

## Installation

### Requirements

```bash
pip install -r requirements.txt
```

### Dependencies

- `scikit-learn`: For loading and executing machine learning models
- `pandas`: For data manipulation and analysis

## Project Structure

```
Predictions-Changepoint/
├── models/                     # Pickle model files for cluster classification
│   └── data_09_cart_model.pkl  # Example model file
├── parameters/                 # CSV files with regression parameters
│   └── data_09_Changepoint_Pars_summ_CLUST_PRED.csv
├── src/
│   ├── main.py                # Main application entry point
│   └── predictions.py         # Core prediction functions
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Usage

### Basic Usage

```python
import pandas as pd
from src.predictions import predict_energy_load

# Prepare daily features
features = pd.DataFrame([{
    "Temperature": 20.5,           # Daily temperature (°C)
    "Solar_Irradiation": 1800,     # Daily solar irradiation (Wh/m²)
    "Holiday": 0,                  # 0 = non-holiday, 1 = holiday
    "DATE_day_year": 150,          # Day of year (1-366)
    "DATE_day_week": 3,            # Day of week (1-7)
    "DATE_weekday": True           # True = weekday, False = weekend
}])

# Predict energy load for hour 14 (2 PM)
load = predict_energy_load(
    model_path="models/data_09_cart_model.pkl",
    parameters_path="parameters/data_09_Changepoint_Pars_summ_CLUST_PRED.csv",
    features=features,
    hour=14
)

print(f"Predicted load for hour 14: {load}")
```

### Batch Prediction for Multiple Days and Hours

```python
from src.predictions import predict_daily_loads

# Daily features for multiple days
daily_data = pd.DataFrame([
    {
        "Temperature": 20.5, "Solar_Irradiation": 1800, "Holiday": 0,
        "DATE_day_year": 150, "DATE_day_week": 3, "DATE_weekday": True
    },
    {
        "Temperature": 25.2, "Solar_Irradiation": 2100, "Holiday": 1,
        "DATE_day_year": 151, "DATE_day_week": 4, "DATE_weekday": True
    },
    {
        "Temperature": 18.8, "Solar_Irradiation": 1200, "Holiday": 0,
        "DATE_day_year": 152, "DATE_day_week": 5, "DATE_weekday": True
    }
])

# Predict for peak hours
predictions = predict_daily_loads(
    model_path="models/data_09_cart_model.pkl",
    parameters_path="parameters/data_09_Changepoint_Pars_summ_CLUST_PRED.csv",
    daily_features=daily_data,
    hours_to_predict=[8, 12, 18, 20]  # Morning, noon, evening, night
)

print(predictions)
```

### Individual Function Usage

```python
from src.predictions import predict_cluster, predict_load

# Step 1: Predict cluster
cluster = predict_cluster("models/data_09_cart_model.pkl", features)
print(f"Predicted cluster: {cluster}")

# Step 2: Predict load using cluster
load = predict_load(
    "parameters/data_09_Changepoint_Pars_summ_CLUST_PRED.csv",
    temperature=20.5,
    solar_irradiation=1800,
    cluster=cluster,
    hour=14
)
print(f"Predicted load: {load}")
```

## API Documentation

### `predict_cluster(model_path, features, return_probabilities=False)`

Predicts cluster classification for daily features.

**Parameters:**
- `model_path` (str): Path to pickle model file (.pkl)
- `features` (pd.DataFrame): Daily features DataFrame
- `return_probabilities` (bool): Return probabilities instead of cluster

**Returns:**
- `int` or `pd.Series`: Predicted cluster or probabilities

### `predict_load(parameters_path, temperature, solar_irradiation, cluster, hour)`

Predicts energy load using linear regression parameters.

**Parameters:**
- `parameters_path` (str): Path to CSV parameters file
- `temperature` (float): Temperature value
- `solar_irradiation` (float): Solar irradiation value
- `cluster` (int): Cluster number (1-5)
- `hour` (int): Hour of day (0-23)

**Returns:**
- `float`: Predicted energy load

### `predict_energy_load(model_path, parameters_path, features, hour)`

Complete end-to-end prediction pipeline.

**Parameters:**
- `model_path` (str): Path to pickle model file (.pkl)
- `parameters_path` (str): Path to CSV parameters file
- `features` (pd.DataFrame): Daily features DataFrame
- `hour` (int): Hour of day (0-23)

**Returns:**
- `float`: Predicted energy load

### `predict_daily_loads(model_path, parameters_path, daily_features, hours_to_predict=None)`

Batch prediction for multiple days and hours.

**Parameters:**
- `model_path` (str): Path to pickle model file (.pkl)
- `parameters_path` (str): Path to CSV parameters file
- `daily_features` (pd.DataFrame): Daily features for multiple days
- `hours_to_predict` (list, optional): Hours to predict (default: all 24 hours)

**Returns:**
- `pd.DataFrame`: Predictions with columns: day_index, hour_of_day, predicted_cluster, predicted_load

## Input Data Requirements

### Daily Features DataFrame

Required columns:
- `Temperature` (float): Daily temperature in °C
- `Solar_Irradiation` (float): Daily solar irradiation in Wh/m²
- `Holiday` (int): Holiday indicator (0 = non-holiday, 1 = holiday)
- `DATE_day_year` (int): Day of the year (1-366)
- `DATE_day_week` (int): Day of the week (1-7, where 1=Monday)
- `DATE_weekday` (bool): Weekday indicator (True = weekday, False = weekend)

### Model Files

- **Pickle Models**: Scikit-learn classification models for cluster prediction
- **Parameter Files**: CSV files with regression coefficients containing:
  - `ClusterHour_PRED`: Cluster-hour combination (cluster*100 + hour)
  - `intercept`: Regression intercept
  - `slope_Temp`: Temperature coefficient
  - `slope_Irrad`: Solar irradiation coefficient
  - `minimum`: Minimum prediction threshold

## Understanding the System

### Two-Stage Prediction Process

1. **Daily Classification**: The system analyzes daily weather and temporal features to classify the day into one of several clusters
2. **Hourly Prediction**: Using the predicted cluster and hour-specific parameters, the system calculates energy load for specific hours

### Key Concepts

- **Daily Features → Cluster**: Each day gets assigned to one cluster based on its characteristics
- **Cluster + Hour → Load**: The same cluster applies to all 24 hours of a day, but different hours have different load patterns
- **Linear Regression**: Load = intercept + slope_Temp × temperature + slope_Irrad × solar_irradiation
- **Minimum Threshold**: Final prediction is max(calculated_load, minimum_threshold)

## Error Handling

The system includes robust error handling for:
- Missing or NaN values in input features
- Missing cluster-hour combinations (with fallback logic)
- Invalid model files or parameter files
- Data type conversions and validation

## Examples

### Example 1: Single Day, Single Hour

```python
# Predict load for a sunny summer weekday at 2 PM
features = pd.DataFrame([{
    "Temperature": 28.5,
    "Solar_Irradiation": 2500,
    "Holiday": 0,
    "DATE_day_year": 180,
    "DATE_day_week": 2,
    "DATE_weekday": True
}])

load = predict_energy_load(
    "models/data_09_cart_model.pkl",
    "parameters/data_09_Changepoint_Pars_summ_CLUST_PRED.csv",
    features, 14
)
print(f"Summer weekday 2 PM load: {load}")
```

### Example 2: Weekend vs Weekday Comparison

```python
# Compare weekend vs weekday predictions
weekend_features = pd.DataFrame([{
    "Temperature": 22.0, "Solar_Irradiation": 1800, "Holiday": 0,
    "DATE_day_year": 150, "DATE_day_week": 6, "DATE_weekday": False
}])

weekday_features = pd.DataFrame([{
    "Temperature": 22.0, "Solar_Irradiation": 1800, "Holiday": 0,
    "DATE_day_year": 151, "DATE_day_week": 1, "DATE_weekday": True
}])

weekend_load = predict_energy_load("models/data_09_cart_model.pkl", 
                                   "parameters/data_09_Changepoint_Pars_summ_CLUST_PRED.csv",
                                   weekend_features, 12)
weekday_load = predict_energy_load("models/data_09_cart_model.pkl",
                                   "parameters/data_09_Changepoint_Pars_summ_CLUST_PRED.csv", 
                                   weekday_features, 12)

print(f"Weekend noon load: {weekend_load}")
print(f"Weekday noon load: {weekday_load}")
```

## Model Generation and Previous Work

This prediction system uses pre-trained models and parameters that are generated using the comprehensive **Building Heat Load Characterization and Clustering** methodology. The models and parameters required by this repository are produced by the foundational work available at:

**🔗 [Building Heat Load Characterization and Clustering - Python Implementation](https://github.com/aitorDiezMateo/Building_Heat_Load_Charact_Clustering_Python.git)**

### Relationship Between Projects

**This Repository (Predictions-Changepoint)**:
- **Purpose**: Deployment and inference system for energy load predictions
- **Functionality**: Uses pre-trained models to make real-time or batch predictions
- **Requirements**: Trained `.pkl` models and `.csv` parameter files
- **Focus**: Production-ready prediction pipeline with simple API

**Previous Work (Building Heat Load Characterization)**:
- **Purpose**: Complete model training and analysis pipeline
- **Functionality**: Data processing, model training, clustering, and comprehensive analysis
- **Output**: Generates the models and parameters used by this repository
- **Focus**: Research-oriented with extensive analysis and visualization

### Required Model Files

The following files used by this prediction system are generated by the previous work:

**Model Files**:
- `models/*.pkl` - Trained CART (Classification and Regression Tree) models for cluster prediction
- `parameters/*_Changepoint_Pars_summ_CLUST_PRED.csv` - Cluster-specific regression parameters

**Generation Process**:
1. **Data Processing**: Raw building energy data is processed and cleaned
2. **Changepoint Modeling**: Time-of-week changepoint models are developed
3. **Clustering Analysis**: Daily consumption patterns are identified using K-means clustering
4. **CART Training**: Classification models are trained to predict daily patterns
5. **Parameter Extraction**: Cluster-specific regression parameters are computed
6. **Model Export**: Final models are saved as `.pkl` files for deployment

### Scientific Foundation

This work builds upon the research methodology developed by **PhD Roberto Garay Martínez** at the Deusto Sustainable Research Group. The approach combines:

- **Changepoint Models**: Energy signature models that characterize building thermal response
- **Unsupervised Clustering**: K-means clustering to identify typical daily consumption patterns  
- **Supervised Classification**: CART models for prospective daily pattern prediction
- **Two-Stage Prediction**: Daily pattern classification followed by hourly load prediction

### Key Publications

The methodology is based on several peer-reviewed publications:

1. **Lumbreras, M., et al.** (2022). *Data driven model for heat load prediction in buildings connected to District Heating*. Energy. [DOI: 10.1016/j.energy.2021.122318](https://doi.org/10.1016/j.energy.2021.122318)

2. **Lumbreras, M., et al.** (2023). *Unsupervised recognition and prediction of daily patterns in heating loads in buildings*. Journal of Building Engineering. [DOI: 10.1016/j.jobe.2022.105732](https://doi.org/10.1016/j.jobe.2022.105732)

### Getting Started with Model Generation

To generate your own models and parameters:

1. **Clone the training repository**:
   ```bash
   git clone https://github.com/aitorDiezMateo/Building_Heat_Load_Charact_Clustering_Python.git
   ```

2. **Follow the complete training pipeline** (10-step process):
   - Data preprocessing and temporal feature engineering
   - Changepoint parameter optimization using genetic algorithms
   - Outlier detection and data repair
   - Unsupervised clustering of daily patterns
   - CART model training for pattern classification
   - Cluster-specific parameter extraction

3. **Export models for prediction**:
   - Copy generated `.pkl` models to this repository's `models/` directory
   - Copy parameter `.csv` files to this repository's `parameters/` directory

4. **Use this repository for predictions** with your trained models

## Acknowledgments

This prediction system is built upon the foundational research and methodology developed by **PhD Roberto Garay Martínez** at the **Deusto Sustainable Research Group** of Deustotech (University of Deusto). 

The theoretical framework, mathematical formulations, and scientific approach implemented in this repository are based on years of research in building energy modeling and changepoint analysis. The original methodology was developed through extensive collaboration and methodological refinement, establishing the state-of-the-art approaches for building energy characterization using machine learning and statistical modeling.

**Original Research Contributors**:
- **PhD Roberto Garay Martínez** - Principal investigator and methodology developer
- **Deusto Sustainable Research Group** - Research institution and collaborative environment
- **University of Deusto (Deustotech)** - Academic institution supporting the research

**Data Acknowledgments**:
- **Heat load data**: Provided by GREN TARTU (Green Energy Solutions, Tartu, Estonia)
- **Meteorological data**: University of Tartu meteorological station

This Python implementation represents a technological adaptation of the original R-based methodology, focusing on production deployment and scalable inference while maintaining full methodological fidelity to the original research.
