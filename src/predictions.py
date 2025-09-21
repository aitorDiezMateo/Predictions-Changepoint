"""
Energy Load Prediction System

This module provides a complete pipeline for predicting energy load using a two-stage approach:
1. Cluster Classification: Uses a pickle (.pkl) model to classify daily features into clusters
2. Load Prediction: Uses cluster-specific linear regression parameters to predict energy load for specific hours

The system is designed for the Valladolid energy prediction project and requires:
- Pickle (.pkl) model files for cluster classification
- CSV files with pre-computed regression parameters for each cluster-hour combination
- Daily input features including temperature, solar irradiation, and temporal information

Key Understanding:
- Input: DAILY features (one row = one day's characteristics)
- Model assigns each day to a cluster based on daily conditions
- Output: Load predictions for specific hours within that day
- Same cluster applies to all 24 hours of a given day
- Hour-specific parameters determine load variations within the day

Typical workflow:
1. Prepare daily features DataFrame (one row per day)
2. Use predict_cluster() to get the cluster for a day
3. Use predict_load() to get load prediction for specific hour of that day
4. Or use predict_energy_load() for the complete pipeline in one call
5. For multiple days/hours, use predict_daily_loads() to efficiently predict multiple hours across multiple days
"""

import pickle
import pandas as pd

def predict_cluster(model_path: str, features: pd.DataFrame, return_probabilities: bool = False):
    """Make predictions using a pickle model for cluster classification.

    Args:
        model_path (str): Path to the pickle model file (.pkl) to be used for prediction.
        features (pd.DataFrame): Input features DataFrame with the following required columns:
            - Temperature (float): Temperature value
            - Solar_Irradiation (float): Solar irradiation measurement
            - Holiday (int): Holiday indicator (0 for non-holiday, 1 for holiday)
            - DATE_day_year (int): Day of the year (1-366)
            - DATE_day_week (int): Day of the week (1-7)
            - DATE_weekday (bool): Weekday indicator (True for weekday, False for weekend)
        return_probabilities (bool, optional): If True, returns class probabilities instead 
            of predicted cluster. Defaults to False.

    Returns:
        int or pd.Series: If return_probabilities is False, returns the predicted cluster as an integer.
            If return_probabilities is True, returns a pandas Series with the probability values 
            for each cluster.
    """
    # Ensure proper data types for PMML model
    features_clean = features.copy()
    features_clean["Temperature"] = pd.to_numeric(features_clean["Temperature"], errors='coerce')
    features_clean["Solar_Irradiation"] = pd.to_numeric(features_clean["Solar_Irradiation"], errors='coerce')
    features_clean["Holiday"] = pd.to_numeric(features_clean["Holiday"], errors='coerce').astype(int)
    features_clean["DATE_day_year"] = pd.to_numeric(features_clean["DATE_day_year"], errors='coerce').astype(int)
    features_clean["DATE_day_week"] = pd.to_numeric(features_clean["DATE_day_week"], errors='coerce').astype(int)
    features_clean["DATE_weekday"] = features_clean["DATE_weekday"].astype(int)  # Convert to int for sklearn compatibility
    
    # Check for any NaN values that might cause issues
    if features_clean.isnull().any().any():
        print("Warning: NaN values found in features:")
        print(features_clean.isnull().sum())
        # Fill NaN values with reasonable defaults
        features_clean = features_clean.fillna({
            "Temperature": features_clean["Temperature"].mean() if not features_clean["Temperature"].isnull().all() else 15.0,
            "Solar_Irradiation": 0,
            "Holiday": 0,
            "DATE_day_year": features_clean["DATE_day_year"].mean() if not features_clean["DATE_day_year"].isnull().all() else 182,
            "DATE_day_week": features_clean["DATE_day_week"].mean() if not features_clean["DATE_day_week"].isnull().all() else 3,
            "DATE_weekday": True
        })
    
    # Load the pickle model
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    if return_probabilities:
        # Get class probabilities if the model supports it
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(features_clean)
            return pd.Series(probabilities[0], index=model.classes_)
        else:
            # If model doesn't support probabilities, return prediction with probability 1.0
            predicted_cluster = model.predict(features_clean)[0]
            prob_dict = {cluster: 0.0 for cluster in range(1, 6)}  # Assume clusters 1-5
            prob_dict[predicted_cluster] = 1.0
            return pd.Series(prob_dict)
    else:
        predicted_cluster = model.predict(features_clean)[0]
        # Handle NaN predictions by defaulting to cluster 1
        if pd.isna(predicted_cluster):
            print(f"Warning: Model returned NaN prediction. Using default cluster 1.")
            predicted_cluster = 1
        return int(predicted_cluster)

def predict_load(parameters_path: str, temperature: float, solar_irradiation: float, cluster: int, hour: int):
    """Make load predictions using linear regression parameters for a specific cluster and hour.

    This function performs load prediction using pre-computed linear regression parameters 
    (intercept, temperature slope, solar irradiation slope, and minimum value) for a 
    specific cluster-hour combination.

    Args:
        parameters_path (str): Path to the CSV file containing regression parameters.
            The CSV should have columns: ClusterHour_PRED, intercept, slope_Temp, 
            slope_Irrad, minimum.
        temperature (float): Temperature value in the appropriate units for the model.
        solar_irradiation (float): Solar irradiation measurement in the appropriate units.
        cluster (int): Cluster number (typically 1-5 based on clustering model output).
        hour (int): Hour of the day (0-23) for which to make the prediction.

    Returns:
        float: Predicted load value. The prediction is calculated using the linear formula:
            prediction = intercept + slope_Temp * temperature + slope_Irrad * solar_irradiation
            The final result is the maximum between this prediction and the minimum threshold.

    Raises:
        ValueError: If the specified cluster-hour combination is not found in the parameters file.
        FileNotFoundError: If the parameters file doesn't exist.
        KeyError: If required columns are missing from the parameters file.
    """
    parameters = pd.read_csv(parameters_path, sep=",",index_col=0,decimal=".")
    
    cluster_hour = cluster * 100 + hour
    
    # Check if cluster-hour combination exists
    matching_rows = parameters[parameters["ClusterHour_PRED"] == cluster_hour]
    if matching_rows.empty:
        # Get available clusters and hours for better error message
        available_clusters = sorted(list(set(parameters["ClusterHour_PRED"] // 100)))
        available_cluster_hours = sorted(parameters["ClusterHour_PRED"].tolist())
        
        # Try to find a fallback cluster that has data for this hour
        fallback_cluster = None
        for avail_cluster in available_clusters:
            fallback_cluster_hour = avail_cluster * 100 + hour
            if not parameters[parameters["ClusterHour_PRED"] == fallback_cluster_hour].empty:
                fallback_cluster = avail_cluster
                break
        
        if fallback_cluster is not None:
            print(f"Warning: Cluster {cluster} not found for hour {hour}. Using fallback cluster {fallback_cluster}.")
            cluster_hour = fallback_cluster * 100 + hour
            matching_rows = parameters[parameters["ClusterHour_PRED"] == cluster_hour]
        else:
            raise ValueError(f"Cluster-hour combination {cluster_hour} (cluster {cluster}, hour {hour}) not found in parameters file. "
                           f"Available clusters: {available_clusters}. "
                           f"Available cluster-hour combinations: {available_cluster_hours[:10]}... (showing first 10)")
    
    prediction_row = matching_rows.iloc[0]
    
    intercept = prediction_row["intercept"]
    slope_Temp = prediction_row["slope_Temp"]
    slope_Irrad = prediction_row["slope_Irrad"]
    minimum = prediction_row["minimum"]
    
    prediction = intercept + slope_Temp * temperature + slope_Irrad * solar_irradiation
    final_prediction = max(prediction, minimum)

    return final_prediction

def predict_energy_load(model_path: str, parameters_path: str, features: pd.DataFrame, hour: int):
    """Complete end-to-end prediction pipeline combining cluster classification and load prediction.

    This function provides a convenient wrapper that performs the complete prediction pipeline:
    1. Predicts the cluster using the PMML model and input features
    2. Extracts temperature and solar irradiation from the features
    3. Uses the predicted cluster, hour, and extracted features to predict the load

    Args:
        model_path (str): Path to the pickle model file (.pkl) for cluster prediction.
        parameters_path (str): Path to the CSV file containing regression parameters 
            for load prediction. Should contain columns: ClusterHour_PRED, intercept, 
            slope_Temp, slope_Irrad, minimum.
        features (pd.DataFrame): Input features DataFrame with required columns:
            - Temperature (float): Temperature value
            - Solar_Irradiation (float): Solar irradiation measurement
            - Holiday (int): Holiday indicator (0 for non-holiday, 1 for holiday)
            - DATE_day_year (int): Day of the year (1-366)
            - DATE_day_week (int): Day of the week (1-7)
            - DATE_weekday (bool): Weekday indicator (True for weekday, False for weekend)
        hour (int): Hour of the day (0-23) for which to make the load prediction.

    Returns:
        float: Predicted load value calculated using the complete pipeline.

    Raises:
        FileNotFoundError: If either the model file or parameters file doesn't exist.
        IndexError: If the predicted cluster-hour combination is not found in parameters.
        KeyError: If required columns are missing from the features DataFrame or parameters file.

    Example:
        >>> features_df = pd.DataFrame([{
        ...     "Temperature": 20.5,
        ...     "Solar_Irradiation": 1800,
        ...     "Holiday": 0,
        ...     "DATE_day_year": 150,
        ...     "DATE_day_week": 3,
        ...     "DATE_weekday": True
        ... }])
        >>> load = predict_energy_load("model.pkl", "params.csv", features_df, 14)
        >>> print(f"Predicted load for hour 14: {load}")
    """
    predicted_cluster = predict_cluster(model_path, features)
    temperature = features["Temperature"].iloc[0]
    solar_irradiation = features["Solar_Irradiation"].iloc[0]
    predicted_load = predict_load(parameters_path, temperature, solar_irradiation, predicted_cluster, hour)
    return predicted_load

def predict_daily_loads(model_path: str, parameters_path: str, daily_features: pd.DataFrame, hours_to_predict: list = None):
    """Predict energy load for multiple days and hours using daily feature data.

    This function takes daily features (one row per day) and predicts load for specified
    hours within each day. The model uses daily characteristics to predict hourly loads.

    Args:
        model_path (str): Path to the pickle model file (.pkl) for cluster prediction.
        parameters_path (str): Path to the CSV file containing regression parameters.
        daily_features (pd.DataFrame): DataFrame with daily features, where each row 
            represents one day. Must contain the same columns as required by predict_cluster():
            - Temperature (float): Daily temperature value
            - Solar_Irradiation (float): Daily solar irradiation measurement
            - Holiday (int): Holiday indicator (0 for non-holiday, 1 for holiday)
            - DATE_day_year (int): Day of the year (1-366)
            - DATE_day_week (int): Day of the week (1-7)
            - DATE_weekday (bool): Weekday indicator (True for weekday, False for weekend)
        hours_to_predict (list, optional): List of hours (0-23) to predict for each day.
            If None, predicts for all 24 hours. Defaults to None.

    Returns:
        pd.DataFrame: DataFrame with columns:
            - day_index (int): Original day index from input DataFrame
            - hour_of_day (int): Hour of the day (0-23)
            - predicted_cluster (int): Predicted cluster for this day-hour combination
            - predicted_load (float): Predicted energy load

    Example:
        >>> # Daily features for 3 days
        >>> daily_data = pd.DataFrame([...])  # 3 rows of daily features
        >>> # Predict for specific hours
        >>> predictions = predict_daily_loads("model.pkl", "params.csv", daily_data, [8, 12, 18])
        >>> print(predictions)  # Predictions for hours 8, 12, 18 for each day
    """
    if hours_to_predict is None:
        hours_to_predict = list(range(24))  # All 24 hours
    
    results = []
    
    for day_idx, (_, day_row) in enumerate(daily_features.iterrows()):
        # Convert row to DataFrame format expected by predict_cluster
        day_df = pd.DataFrame([day_row])
        
        # Get cluster prediction for this day (same for all hours)
        predicted_cluster = predict_cluster(model_path, day_df)
        
        # Predict load for each requested hour using the daily features
        for hour in hours_to_predict:
            predicted_load = predict_load(
                parameters_path, 
                day_row["Temperature"], 
                day_row["Solar_Irradiation"], 
                predicted_cluster, 
                hour
            )
            
            results.append({
                'day_index': day_idx,
                'hour_of_day': hour,
                'predicted_cluster': predicted_cluster,
                'predicted_load': predicted_load
            })
    
    return pd.DataFrame(results)
