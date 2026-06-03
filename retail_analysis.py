import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

# Load Data
df = pd.read_csv("sales_data.csv")

print("Dataset")
print(df)

# Convert Month to Number
df["Month_No"] = range(1, len(df)+1)

# Visualization 1
plt.figure(figsize=(8,5))
plt.plot(df["Month"], df["Sales"], marker='o')
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.savefig("monthly_sales.png")
plt.show()

# Visualization 2
plt.figure(figsize=(8,5))
plt.bar(df["Month"], df["Profit"])
plt.title("Monthly Profit")
plt.xlabel("Month")
plt.ylabel("Profit")
plt.savefig("category_sales.png")
plt.show()

# Prediction Model
X = df[["Month_No"]]
y = df["Sales"]

model = LinearRegression()
model.fit(X, y)

future_month = np.array([[13]])
prediction = model.predict(future_month)

print("\nPredicted Sales for Next Month:")
print(prediction[0])

# Prediction Graph
future_x = np.append(df["Month_No"], 13)
future_y = np.append(df["Sales"], prediction)

plt.figure(figsize=(8,5))
plt.plot(future_x, future_y, marker='o')
plt.title("Sales Forecast")
plt.xlabel("Month Number")
plt.ylabel("Sales")
plt.savefig("sales_prediction.png")
plt.show()

# Report
with open("report.txt","w") as f:
    f.write("Retail Sales Analysis Report\n")
    f.write("============================\n")
    f.write(f"Predicted Next Month Sales: {prediction[0]:.2f}")

print("\nProject Completed Successfully")