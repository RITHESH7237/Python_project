import pandas as pd

df = pd.read_csv("day.csv")

print(df.head())

print(df.info())

print(df.describe())
# Check Missing Value
print(df.isnull().sum())
# Remove Duplicate Rows
df = df.drop_duplicates()
print("Duplicates removed")
#Convert Season Numbers to Names
season_map = {
    1: "Winter",
    2: "Spring",
    3: "Summer",
    4: "Fall"
}

df["season_name"] = df["season"].map(season_map)

print(df[["season", "season_name"]].head())

#graph1
import matplotlib.pyplot as plt

season_rentals = df.groupby("season_name")["cnt"].mean()

plt.bar(season_rentals.index, season_rentals.values)
plt.title("Average Bike Rentals by Season")
plt.xlabel("Season")
plt.ylabel("Average Rentals")
plt.show()

#graph2
plt.scatter(df["temp"], df["cnt"])
plt.xlabel("Temperature")
plt.ylabel("Bike Rentals")
plt.title("Temperature vs Bike Rentals")
plt.show()

#graph3
plt.scatter(df["hum"], df["cnt"])
plt.xlabel("Humidity")
plt.ylabel("Bike Rentals")
plt.title("Humidity vs Bike Rentals")
plt.show()

#graph4
monthly_rentals = df.groupby("mnth")["cnt"].mean()

plt.plot(monthly_rentals.index, monthly_rentals.values)
plt.title("Monthly Bike Rental Trend")
plt.xlabel("Month")
plt.ylabel("Average Rentals")
plt.show()

#graph5
workingday_rentals = df.groupby("workingday")["cnt"].mean()

plt.bar(workingday_rentals.index.astype(str),
        workingday_rentals.values)

plt.title("Working Day vs Bike Rentals")
plt.xlabel("Working Day")
plt.ylabel("Average Rentals")
plt.show()

#colleration analysis
correlation = df[["temp", "hum", "windspeed", "cnt"]].corr()

print(correlation)

#simple prediction model
import numpy as np
import matplotlib.pyplot as plt

x = df["temp"]
y = df["cnt"]

# Linear regression
model = np.polyfit(x, y, 1)

slope = model[0]
intercept = model[1]

print("Slope:", slope)
print("Intercept:", intercept)

# Predicted values
y_pred = slope * x + intercept

# Plot
plt.scatter(x, y)
plt.plot(x, y_pred)
plt.xlabel("Temperature")
plt.ylabel("Bike Rentals")
plt.title("Bike Rental Prediction Model")
plt.show()

print("\nPROJECT CONCLUSION")

print("1. Temperature positively affects bike rentals")

print("2. Humidity negatively affects bike rentals")

print("3. Summer and Fall have highest rentals")

print("4. Working days have slightly more rentals")