# =====================================================================
# STAGE 4: INTERACTIVE EXECUTIVE CONTROL CENTER (WITH MLR EQUATION PRINT)
# =====================================================================

from data_cleaner import BikeRentalCleaner
from bike_rental_model import BikeRentalModel

if __name__ == "__main__":
    print("=====================================================================")
    print(" 🚀 INITIATING INTERACTIVE PRODUCTION DATA SCIENCE PIPELINE")
    print("=====================================================================")

    # 1. TRIGGER THE DATA PREPROCESSING MODULE (File 1)
    print("\n⚡ STAGE 1: INITIATING SYSTEM DATA CLEANERS...")
    hour_cleaner = BikeRentalCleaner("hour.csv")
    hour_cleaner.run_cleaner("cleaned_hour.csv")
    
    day_cleaner = BikeRentalCleaner("day.csv")
    day_cleaner.run_cleaner("cleaned_day.csv")


    # 2. TRIGGER THE PREDICTIVE FORECAST ENGINE (File 2)
    print("\n⚡ STAGE 2: INITIATING MULTIPLE REGRESSION MATRIX ENGINE...")
    model = BikeRentalModel(hour_clean_path="cleaned_hour.csv", day_clean_path="cleaned_day.csv")
    model.analyze_variables()
    model.build_features_and_mlr()


    # 3. EXTRACT AND DISPLAY THE TRAINED MLR EQUATION
    print("\n=====================================================================")
    print(" 📝 TRAINED MULTIPLE LINEAR REGRESSION FORMULA")
    print("=====================================================================")
    
    # Safely access the private model attributes using Python's name mangling rules
    try:
        trained_weights = model._BikeRentalModel__weights
        features_list = model._BikeRentalModel__features_list
        
        if trained_weights is not None and features_list is not None:
            # Baseline intercept value
            intercept_val = trained_weights[0]
            equation_string = f"cnt = max(0, {intercept_val:+.4f}"
            
            # Map each weight factor string to its feature variable
            for idx, feature_name in enumerate(features_list, start=1):
                coefficient_val = trained_weights[idx]
                equation_string += f" {coefficient_val:+.4f}*({feature_name})"
                
            equation_string += ")"
            
            print("Your custom trained mathematical model is:")
            print("-" * 69)
            print(equation_string)
            print("-" * 69)
            
    except AttributeError:
        print("⚠️  Warning: Could not access trained weights structure directly.")


    # 4. INTERACTIVE USER INPUT FOR DEMAND FORECASTING
    print("\n=====================================================================")
    print(" 🔮 LIVE INTERACTIVE DEMAND PREDICTION MODE")
    print("=====================================================================")
    print("Enter the scenario metrics below to calculate immediate rental demand:")
    
    try:
        # A. Continuous Environmental Variables
        raw_temp = float(input("\n题材  Enter Normalized Temperature (0.0 to 1.0) [e.g., 0.72]: "))
        raw_hum = float(input("💧 Enter Normalized Humidity (0.0 to 1.0) [e.g., 0.40]: "))
        raw_wind = float(input("💨 Enter Normalized Windspeed (0.0 to 1.0) [e.g., 0.10]: "))
        
        # B. Temporal/Operational Indicators
        raw_hr = int(input("⏰ Enter Hour of the Day (0 to 23) [e.g., 17]: "))
        is_workingday = int(input("💼 Is it a Working Day? (1 = Yes, 0 = Weekend/Holiday): "))
        
        # C. Categorical Choice Maps
        selected_season = int(input("🍂 Enter Season Code (1=Winter, 2=Spring, 3=Summer, 4=Fall): "))
        selected_weekday = int(input("📅 Enter Day of Week Code (0=Sunday, 1=Monday, 2=Tuesday, ..., 6=Saturday): "))

        # D. Dynamic Engine feature extraction
        is_rush = 0
        if is_workingday == 1 and ((7 <= raw_hr <= 9) or (17 <= raw_hr <= 19)):
            is_rush = 1

        # E. Core Dictionary Mapping Architecture setup
        live_scenario = {
            'temp': raw_temp,
            'hum': raw_hum,
            'windspeed': raw_wind,
            'is_rush_hour': is_rush,
            'hr': raw_hr,
            'workingday': is_workingday,
            
            'season_2': 1 if selected_season == 2 else 0,
            'season_3': 1 if selected_season == 3 else 0,
            'season_4': 1 if selected_season == 4 else 0,
            
            'weekday_1': 1 if selected_weekday == 1 else 0,
            'weekday_2': 1 if selected_weekday == 2 else 0,
            'weekday_3': 1 if selected_weekday == 3 else 0,
            'weekday_4': 1 if selected_weekday == 4 else 0,
            'weekday_5': 1 if selected_weekday == 5 else 0,
            'weekday_6': 1 if selected_weekday == 6 else 0
        }

        # F. Push constructed vectors directly into Matrix engine
        print("\n⚡ PROCESSING INPUT VECTORS VIA MULTIPLE LINEAR REGRESSION...")
        model.predict_demand(live_scenario)

    except ValueError:
        print("\n❌ INPUT ERROR: Please enter valid numerical figures for the model parameters.")

    print("\n=====================================================================")
    print(" 🎉 PIPELINE PROCESS COMPLETED SUCCESSFULLY")
    print("=====================================================================")