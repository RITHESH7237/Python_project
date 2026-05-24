# =====================================================================
# STAGE 2: EXPERT MODULE - METRIC ANALYSIS & FORECASTING MODEL
# =====================================================================

import pandas as pd
import numpy as np

class BikeRentalModel:

    # Constructor matching your precise structural design style
    def __init__(self, hour_clean_path, day_clean_path):
        # Connected Perfectly: Reads the exact argument strings passed from main.py
        self.__hour_df = pd.read_csv(hour_clean_path)
        self.__day_df = pd.read_csv(day_clean_path)
        
        self.__weights = None
        self.__features_list = None

    # 1. ANALYZE CORRELATION AND DISCOVER STRONGEST VARIABLE
    def analyze_variables(self):
        print("\n🔎 ANALYZING VARIABLES AGAINST RENTAL DEMAND (cnt)...")
        test_features = ['temp', 'atemp', 'hum', 'windspeed', 'hr', 'season', 'workingday']
        
        correlations = {}
        for feature in test_features:
            corr_val = np.corrcoef(self.__hour_df[feature], self.__hour_df['cnt'])[0, 1]
            correlations[feature] = corr_val
            print(f"   -> NumPy Correlation [ {feature.ljust(10)} vs cnt ]: {corr_val:+.4f}")
            
        top_factor = max(correlations, key=lambda x: abs(correlations[x]))
        print(f"\n🎯 DISCOVERY: The factor that affects demand the most is '{top_factor}'")
        return top_factor

    # 2. FEATURE ENGINEERING AND MULTIPLE LINEAR REGRESSION TRAINING
    def build_features_and_mlr(self):
        print("\n⚙️ PREPARING ALL VARIABLES FOR THE MULTIPLE LINEAR REGRESSION MODEL...")

        # Feature Engineering: Create Rush Hour Flag on workdays
        self.__hour_df['is_rush_hour'] = np.where(
            (self.__hour_df['workingday'] == 1) & 
            ((self.__hour_df['hr'].between(7, 9)) | (self.__hour_df['hr'].between(17, 19))), 
            1, 0
        )
        print("   -> Engineered custom operational feature: 'is_rush_hour'")

        # One-Hot Encoding: Expand categorical features into binary columns
        self.__hour_df = pd.get_dummies(self.__hour_df, columns=['season', 'weekday'], drop_first=True, dtype=int)
        print("   -> Converted nominal categories to binary indicator columns.")

        # Define complete tracking list of features to evaluate
        base_cols = ['temp', 'hum', 'windspeed', 'is_rush_hour', 'hr', 'workingday']
        dummy_cols = [col for col in self.__hour_df.columns if 'season_' in col or 'weekday_' in col]
        self.__features_list = base_cols + dummy_cols

        # Fit MLR Weights using NumPy Linear Algebra Least Squares
        X = self.__hour_df[self.__features_list].values
        X_with_bias = np.column_stack((np.ones(X.shape[0]), X)) 
        y = self.__hour_df['cnt'].values

        self.__weights = np.linalg.lstsq(X_with_bias, y, rcond=None)[0]
        print(f"   📈 Trained MLR successfully using {len(self.__features_list)} variables!")

    # 3. LIVE SCENARIO PREDICTION INTERFACE
    def predict_demand(self, scenario_dict):
        prediction = self.__weights[0]
        for i, feature in enumerate(self.__features_list, start=1):
            user_input = scenario_dict.get(feature, 0.0)
            prediction = prediction + (self.__weights[i] * user_input)

        final_prediction = max(0, prediction)
        print(f"🔮 TOTAL PREDICTED BIKE DEMAND: {round(final_prediction)} units")
        return final_prediction