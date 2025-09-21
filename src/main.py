import pandas as pd
import os
from predictions import predict_cluster, predict_load, predict_energy_load, predict_daily_loads

def main():
    """Main function demonstrating the prediction system with example data."""
    
    # Setup paths for model and parameters files
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(script_dir)
    model_path = os.path.join(root_dir, "models", "data_09_cart_model.pkl")
    parameters_path = os.path.join(root_dir, "parameters", "data_09_Changepoint_Pars_summ_CLUST_PRED.csv")

    # Load parameters file for reference (optional)
    df = pd.read_csv(parameters_path, sep=",", index_col=0)

    # Example input features for prediction
    # These represent conditions for day 182 of the year (around July 1st)
    features = {
        "Temperature": 2.4,                   # Temperature in degrees
        "Solar_Irradiation": 2000,            # Solar irradiation measurement
        "Holiday": 0,                         # Not a holiday
        "DATE_day_year": 182,                 # Day 182 of the year
        "DATE_day_week": 3,                   # Day 3 of the week (Wednesday)
        "DATE_weekday": False                 # Not a weekday (weekend)
    }

    # Convert to DataFrame as required by the functions
    features_df = pd.DataFrame([features])

    # Example 1: Step-by-step prediction
    print("=== Step-by-step prediction ===")
    predicted_cluster = predict_cluster(model_path, features_df)
    print(f"Predicted cluster: {predicted_cluster}")

    predicted_load = predict_load(parameters_path, features["Temperature"], 
                                        features["Solar_Irradiation"], predicted_cluster, 20)
    print(f"Predicted load: {predicted_load}")

    # Example 2: Complete pipeline in one call
    print("\n=== Complete pipeline prediction ===")
    predicted_entire_load = predict_energy_load(model_path, parameters_path, features_df, 20)
    print(f"Predicted entire load: {predicted_entire_load}")

    # Example 3: Demonstrating cluster probabilities
    print("\n=== Cluster probabilities ===")
    probabilities = predict_cluster(model_path, features_df, return_probabilities=True)
    print(f"Cluster probabilities: {probabilities.values}")

    # Example 4: Multi-day prediction using daily features
    print("\n=== Multi-day prediction (3 days) ===")
    
    # Create daily features (one row per day)
    # In practice, you'd load this from your daily weather/features data
    daily_data = []
    
    # Different weather conditions for each day
    daily_conditions = [
        {"temp": 25.0, "solar": 2200, "holiday": 0, "description": "Hot summer day, clear, workday"},
        {"temp": 8.0, "solar": 800, "holiday": 0, "description": "Cold winter day, cloudy, workday"}, 
        {"temp": 15.5, "solar": 1500, "holiday": 1, "description": "Mild spring day, partly cloudy, holiday"}
    ]
    
    for day_num, day_conditions in enumerate(daily_conditions):
        # Update date information for each day
        current_day_year = features["DATE_day_year"] + day_num
        current_day_week = ((features["DATE_day_week"] - 1 + day_num) % 7) + 1  # Cycle through 1-7
        current_weekday = current_day_week <= 5  # Monday(1) to Friday(5) are weekdays
        
        daily_features = {
            "Temperature": day_conditions["temp"],
            "Solar_Irradiation": day_conditions["solar"],
            "Holiday": day_conditions["holiday"],
            "DATE_day_year": current_day_year,
            "DATE_day_week": current_day_week,
            "DATE_weekday": current_weekday
        }
        daily_data.append(daily_features)
    
    daily_df = pd.DataFrame(daily_data)
    
    # Predict for key hours of each day (morning, noon, evening, night)
    key_hours = [6, 12, 18, 22]  # 6 AM, 12 PM, 6 PM, 10 PM
    multi_day_predictions = predict_daily_loads(model_path, parameters_path, daily_df, key_hours)
    
    # Show summary statistics
    print(f"Total predictions: {len(multi_day_predictions)} (3 days × 4 hours each)")
    print(f"Average predicted load: {multi_day_predictions['predicted_load'].mean():.2f}")
    print(f"Min predicted load: {multi_day_predictions['predicted_load'].min():.2f}")
    print(f"Max predicted load: {multi_day_predictions['predicted_load'].max():.2f}")
    
    # Show cluster distribution
    print(f"\nCluster distribution: {multi_day_predictions['predicted_cluster'].value_counts().to_dict()}")
    
    # Compare the three days
    for day_idx in range(3):
        day_predictions = multi_day_predictions[multi_day_predictions['day_index'] == day_idx]
        day_desc = daily_conditions[day_idx]['description']
        avg_load = day_predictions['predicted_load'].mean()
        max_load = day_predictions['predicted_load'].max()
        cluster = day_predictions['predicted_cluster'].iloc[0]  # Same cluster for all hours of a day
        
        print(f"\nDay {day_idx + 1} ({day_desc}):")
        print(f"  Cluster: {cluster}, Avg load: {avg_load:.2f}, Max load: {max_load:.2f}")
        print("  Hour predictions:")
        for _, row in day_predictions.iterrows():
            hour_desc = ["6 AM", "12 PM", "6 PM", "10 PM"][key_hours.index(row['hour_of_day'])]
            print(f"    {hour_desc} (hour {row['hour_of_day']}): {row['predicted_load']:.2f}")
    
    # Show the complete predictions table
    print(f"\nComplete predictions summary:")
    print(multi_day_predictions[['day_index', 'hour_of_day', 'predicted_cluster', 'predicted_load']])

if __name__ == "__main__":
    main() 