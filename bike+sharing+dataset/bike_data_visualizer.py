# =====================================================================
# STAGE 3: STANDALONE DATA VISUALIZATION MODULE
# =====================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class BikeDataVisualizer:

    def __init__(self, clean_hour_path):
        # Directly load the preprocessed dataset from storage disk
        self.df = pd.read_csv(clean_hour_path)

    def run_all_visualizations(self):
        print("\n📈 INITIALIZING GRAPH VISUALIZATION PIPELINE (MATPLOTLIB)...")
        
        # -----------------------------------------------------------------
        # GRAPH 1: LINE PLOT - HOURLY DEMAND TRENDS
        # -----------------------------------------------------------------
        plt.figure(figsize=(8, 4))
        hourly_means = self.df.groupby('hr')['cnt'].mean()
        plt.plot(list(hourly_means.index), list(hourly_means.values), marker='o', color='blue')
        plt.title('Graph 1: Average Bike Rentals by Hour of the Day')
        plt.xlabel('Hour of the Day (0 - 23)')
        plt.ylabel('Average Rental Count')
        plt.grid(True, linestyle='--')
        plt.savefig('visuals_1_hourly_trend.png', bbox_inches='tight')
        plt.close()

        # -----------------------------------------------------------------
        # GRAPH 2: BAR CHART - WEATHER CONDITIONS IMPACT
        # -----------------------------------------------------------------
        plt.figure(figsize=(8, 4))
        weather_means = self.df.groupby('weathersit')['cnt'].mean()
        
        # Explicit mapping structure to match dataset rows perfectly
        weather_mapping = {1: 'Clear/Cloudy', 2: 'Mist/Foggy', 3: 'Light Rain/Snow', 4: 'Heavy Storm'}
        color_palette = {1: 'green', 2: 'yellow', 3: 'orange', 4: 'red'}
        
        plot_labels = []
        plot_values = []
        plot_colors = []
        
        for cat_code in weather_means.index:
            if cat_code in weather_mapping:
                plot_labels.append(weather_mapping[cat_code])
                plot_values.append(weather_means[cat_code])
                plot_colors.append(color_palette[cat_code])

        plt.bar(plot_labels, plot_values, color=plot_colors)
        plt.title('Graph 2: Impact of Weather Conditions on Average Rentals')
        plt.xlabel('Weather Situation')
        plt.ylabel('Average Rental Count')
        plt.grid(axis='y', linestyle='--')
        plt.savefig('visuals_2_weather_impact.png', bbox_inches='tight')
        plt.close()

        # -----------------------------------------------------------------
        # GRAPH 3: SCATTER PLOT - TEMPERATURE VS DEMAND WITH TRENDLINE
        # -----------------------------------------------------------------
        plt.figure(figsize=(8, 4))
        sample_size = min(1000, len(self.df))
        sample_data = self.df.sample(n=sample_size, random_state=42)
        plt.scatter(sample_data['temp'], sample_data['cnt'], alpha=0.3, color='purple')
        
        # Calculate regression trendline factors
        slope, intercept = np.polyfit(sample_data['temp'], sample_data['cnt'], 1)
        plt.plot(sample_data['temp'], slope * sample_data['temp'] + intercept, color='red', linewidth=2)
        plt.title('Graph 3: Normalized Temperature vs. Rental Demand')
        plt.xlabel('Normalized Temperature')
        plt.ylabel('Rental Count')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.savefig('visuals_3_temp_scatter.png', bbox_inches='tight')
        plt.close()

        # -----------------------------------------------------------------
        # GRAPH 4: SIDE-BY-SIDE BAR CHART - CASUAL VS REGISTERED USERS
        # -----------------------------------------------------------------
        plt.figure(figsize=(8, 4))
        user_means = self.df.groupby('workingday')[['casual', 'registered']].mean()
        x = np.arange(2)  
        width = 0.35
        
        plt.bar(x - width/2, list(user_means['casual']), width, label='Casual', color='orange')
        plt.bar(x + width/2, list(user_means['registered']), width, label='Registered', color='teal')
        
        plt.title('Graph 4: Behavioral Comparison - Casual vs. Registered Users')
        plt.xlabel('Day Category')
        plt.ylabel('Average Rentals')
        plt.xticks(x, ['Weekends/Holidays', 'Working Days'])
        plt.legend()
        plt.grid(axis='y', linestyle='--')
        plt.savefig('visuals_4_user_comparison.png', bbox_inches='tight')
        plt.close()

        # -----------------------------------------------------------------
        # GRAPH 5: BOX PLOT - SEASONAL DEMAND DISTRIBUTION
        # -----------------------------------------------------------------
        plt.figure(figsize=(8, 4))
        season_labels = []
        season_data_list = []
        season_mapping = {1: 'Winter', 2: 'Spring', 3: 'Summer', 4: 'Fall'}
        
        for code in [1, 2, 3, 4]:
            subset = self.df[self.df['season'] == code]['cnt'].values
            if len(subset) > 0:
                season_data_list.append(subset)
                season_labels.append(season_mapping[code])
                
        plt.boxplot(season_data_list, patch_artist=True, labels=season_labels)
        plt.title('Graph 5: Seasonal Bike Rental Demand Distribution')
        plt.xlabel('Season')
        plt.ylabel('Rental Count Range')
        plt.grid(axis='y', linestyle='--')
        plt.savefig('visuals_5_seasonal_boxplot.png', bbox_inches='tight')
        plt.close()
        
        print("✅ All 5 Matplotlib figures successfully generated and saved to disk.")

if __name__ == "__main__":
    # Standalone Execution block to test plotting functionality independently
    print("🧪 Running visualization module directly as a standalone test...")
    try:
        visualizer = BikeDataVisualizer("cleaned_hour.csv")
        visualizer.run_all_visualizations()
    except FileNotFoundError:
        print("❌ Error: 'cleaned_hour.csv' was not found. Run 'main.py' or provide a clean file first.")