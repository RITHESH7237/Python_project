import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re


class BikeRentalModel:

    def __init__(self, file_path):

        # Load dataset
        self.df = pd.read_csv(file_path)

    # -----------------------------
    # Data Cleaning
    # -----------------------------
    def clean_data(self):

        print("Checking Missing Values:\n")

        print(self.df.isnull().sum())

        # Remove duplicate rows
        self.df.drop_duplicates(inplace=True)

        print("\nDuplicates Removed Successfully")

    # -----------------------------
    # Season Mapping
    # -----------------------------
    def season_mapping(self):

        season_map = {
            1: "Winter",
            2: "Spring",
            3: "Summer",
            4: "Fall"
        }

        self.df["season_name"] = self.df["season"].map(season_map)

        print("\nSeason Mapping Added")

    # -----------------------------
    # Dataset Information
    # -----------------------------
    def show_data(self):

        print("\nFIRST 5 ROWS:\n")

        print(self.df.head())

        print("\nDATASET INFO:\n")

        print(self.df.info())

        print("\nSTATISTICAL SUMMARY:\n")

        print(self.df.describe())

    # -----------------------------
    # Regex Example
    # -----------------------------
    def regex_demo(self):

        sample_text = "Summer123"

        clean_text = re.sub(r'[^a-zA-Z]', '', sample_text)

        print("\nRegex Cleaned Text:", clean_text)

    # -----------------------------
    # Graph 1
    # Rentals by Season
    # -----------------------------
    def season_graph(self):

        season_rentals = self.df.groupby(
            "season_name")["cnt"].mean()

        plt.bar(
            season_rentals.index,
            season_rentals.values
        )

        plt.title("Average Bike Rentals by Season")

        plt.xlabel("Season")

        plt.ylabel("Average Rentals")

        plt.savefig("season_graph.png")

        plt.show()

    # -----------------------------
    # Graph 2
    # Temperature vs Rentals
    # -----------------------------
    def temp_graph(self):

        plt.scatter(
            self.df["temp"],
            self.df["cnt"]
        )

        plt.xlabel("Temperature")

        plt.ylabel("Bike Rentals")

        plt.title("Temperature vs Bike Rentals")

        plt.savefig("temperature_graph.png")

        plt.show()

    # -----------------------------
    # Graph 3
    # Humidity vs Rentals
    # -----------------------------
    def humidity_graph(self):

        plt.scatter(
            self.df["hum"],
            self.df["cnt"]
        )

        plt.xlabel("Humidity")

        plt.ylabel("Bike Rentals")

        plt.title("Humidity vs Bike Rentals")

        plt.savefig("humidity_graph.png")

        plt.show()

    # -----------------------------
    # Graph 4
    # Monthly Trend
    # -----------------------------
    def monthly_graph(self):

        monthly_rentals = self.df.groupby(
            "mnth")["cnt"].mean()

        plt.plot(
            monthly_rentals.index,
            monthly_rentals.values
        )

        plt.title("Monthly Bike Rental Trend")

        plt.xlabel("Month")

        plt.ylabel("Average Rentals")

        plt.savefig("monthly_graph.png")

        plt.show()

    # -----------------------------
    # Graph 5
    # Working Day Analysis
    # -----------------------------
    def workingday_graph(self):

        workingday_rentals = self.df.groupby(
            "workingday")["cnt"].mean()

        plt.bar(
            workingday_rentals.index.astype(str),
            workingday_rentals.values
        )

        plt.title("Working Day vs Bike Rentals")

        plt.xlabel("Working Day")

        plt.ylabel("Average Rentals")

        plt.savefig("workingday_graph.png")

        plt.show()

    # -----------------------------
    # Correlation Analysis
    # -----------------------------
    def correlation_analysis(self):

        correlation = self.df[
            ["temp", "hum", "windspeed", "cnt"]
        ].corr()

        print("\nCORRELATION MATRIX:\n")

        print(correlation)

    # -----------------------------
    # Prediction Model
    # -----------------------------
    def prediction_model(self):

        x = self.df["temp"]

        y = self.df["cnt"]

        # Linear Regression
        model = np.polyfit(x, y, 1)

        slope = model[0]

        intercept = model[1]

        print("\nSlope:", slope)

        print("Intercept:", intercept)

        # Predicted Values
        y_pred = slope * x + intercept

        # Plot
        plt.scatter(x, y)

        plt.plot(x, y_pred, color='red')

        plt.xlabel("Temperature")

        plt.ylabel("Bike Rentals")

        plt.title("Bike Rental Prediction Model")

        plt.savefig("prediction_model.png")

        plt.show()

    # -----------------------------
    # Final Conclusion
    # -----------------------------
    def conclusion(self):

        print("\nPROJECT CONCLUSION\n")

        print("1. Temperature positively affects bike rentals.")

        print("2. Higher humidity reduces bike rentals.")

        print("3. Summer and Fall seasons have highest rentals.")

        print("4. Working days show slightly higher rentals.")

        print("5. Linear regression was used for demand prediction.")


# =====================================================
# MAIN PROGRAM
# =====================================================

# Create Object
bike = BikeRentalModel("data/day.csv")

# Run Methods
bike.clean_data()

bike.season_mapping()

bike.show_data()

bike.regex_demo()

bike.season_graph()

bike.temp_graph()

bike.humidity_graph()

bike.monthly_graph()

bike.workingday_graph()

bike.correlation_analysis()

bike.prediction_model()

bike.conclusion()