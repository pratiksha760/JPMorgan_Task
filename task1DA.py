import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

# -----------------------------
# Load the data
# -----------------------------
data = {
    "Dates": [
        "10/31/20","11/30/20","12/31/20","1/31/21","2/28/21","3/31/21",
        "4/30/21","5/31/21","6/30/21","7/31/21","8/31/21","9/30/21",
        "10/31/21","11/30/21","12/31/21","1/31/22","2/28/22","3/31/22",
        "4/30/22","5/31/22","6/30/22","7/31/22","8/31/22","9/30/22",
        "10/31/22","11/30/22","12/31/22","1/31/23","2/28/23","3/31/23",
        "4/30/23","5/31/23","6/30/23","7/31/23","8/31/23","9/30/23",
        "10/31/23","11/30/23","12/31/23","1/31/24","2/29/24","3/31/24",
        "4/30/24","5/31/24","6/30/24","7/31/24","8/31/24","9/30/24"
    ],

    "Prices": [
        10.1,10.3,11.0,10.9,10.9,10.9,
        10.4,9.84,10.0,10.1,10.3,10.2,
        10.1,11.2,11.4,11.5,11.8,11.5,
        10.7,10.7,10.4,10.5,10.4,10.8,
        11.0,11.6,11.6,12.1,11.7,12.0,
        11.5,11.2,10.9,11.4,11.1,11.5,
        11.8,12.2,12.8,12.6,12.4,12.7,
        12.1,11.4,11.5,11.6,11.5,11.8
    ]
}

df = pd.DataFrame(data)

df["Dates"] = pd.to_datetime(df["Dates"])

# -----------------------------
# Plot historical prices
# -----------------------------
plt.figure(figsize=(12,5))
plt.plot(df["Dates"], df["Prices"], marker='o')
plt.title("Monthly Natural Gas Prices")
plt.xlabel("Date")
plt.ylabel("Price")
plt.grid(True)
plt.show()

# -----------------------------
# Interpolation
# -----------------------------
base_date = df["Dates"].min()

x = (df["Dates"] - base_date).dt.days
y = df["Prices"]

spline = CubicSpline(x, y)

# -----------------------------
# Trend + Seasonality
# -----------------------------
trend = np.polyfit(x, y, 1)

df["Month"] = df["Dates"].dt.month
monthly_avg = df.groupby("Month")["Prices"].mean()

last_date = df["Dates"].max()
last_day = (last_date - base_date).days

# -----------------------------
# Price Estimation Function
# -----------------------------
def estimate_price(date):

    date = pd.to_datetime(date)
    days = (date - base_date).days

    # Historical dates
    if days <= last_day:
        return round(float(spline(days)),2)

    # Future dates (1 year forecast)
    trend_price = np.polyval(trend, days)

    seasonal = monthly_avg[date.month] - monthly_avg.mean()

    return round(float(trend_price + seasonal),2)

# -----------------------------
# Examples
# -----------------------------
print("Historical:")
print(estimate_price("2022-08-15"))

print("Future:")
print(estimate_price("2025-06-15"))

# -----------------------------
# Forecast Plot
# -----------------------------
future_dates = pd.date_range(
    start="2024-10-31",
    end="2025-09-30",
    freq="M"
)

future_prices = [estimate_price(d) for d in future_dates]

plt.figure(figsize=(12,5))

plt.plot(df["Dates"], df["Prices"],
         marker='o',
         label="Historical")

plt.plot(future_dates,
         future_prices,
         marker='o',
         linestyle='--',
         color='red',
         label="Forecast")

plt.title("Historical + One-Year Forecast")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
plt.show()