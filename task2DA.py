import pandas as pd
from scipy.interpolate import CubicSpline

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("Nat_Gas.csv")

df["Dates"] = pd.to_datetime(df["Dates"], format="%m/%d/%y")
df = df.sort_values("Dates")

# Convert dates into numeric values (days)
base_date = df["Dates"].min()
x = (df["Dates"] - base_date).dt.days
y = df["Prices"]

# Build interpolation model
price_model = CubicSpline(x, y)

# ------------------------------------
# Estimate gas price for any date
# ------------------------------------
def estimate_price(date):
    date = pd.to_datetime(date)
    days = (date - base_date).days
    return float(price_model(days))

# ------------------------------------
# Price Storage Contract
# ------------------------------------
def price_storage_contract(
    injection_dates,
    withdrawal_dates,
    injection_rate,
    withdrawal_rate,
    max_volume,
    storage_cost_per_month
):
    """
    Parameters
    ----------
    injection_dates : list of dates
    withdrawal_dates : list of dates
    injection_rate : MMBtu injected each injection date
    withdrawal_rate : MMBtu withdrawn each withdrawal date
    max_volume : maximum storage capacity
    storage_cost_per_month : monthly storage fee

    Returns
    -------
    Net contract value
    """

    inventory = 0
    purchase_cost = 0
    sales_revenue = 0

    # -------------------------
    # Buy Gas
    # -------------------------
    for d in injection_dates:

        volume = min(injection_rate,
                     max_volume - inventory)

        inventory += volume

        purchase_cost += estimate_price(d) * volume

    # -------------------------
    # Sell Gas
    # -------------------------
    for d in withdrawal_dates:

        volume = min(withdrawal_rate,
                     inventory)

        inventory -= volume

        sales_revenue += estimate_price(d) * volume

    # -------------------------
    # Storage Cost
    # -------------------------
    first = pd.to_datetime(injection_dates[0])
    last = pd.to_datetime(withdrawal_dates[-1])

    months = (last.year - first.year) * 12 + (last.month - first.month)

    storage_cost = months * storage_cost_per_month

    # -------------------------
    # Contract Value
    # -------------------------
    value = sales_revenue - purchase_cost - storage_cost

    return value

# ------------------------------------
# Example
# ------------------------------------

contract_value = price_storage_contract(
    injection_dates=[
        "2024-05-31",
        "2024-06-30"
    ],
    withdrawal_dates=[
        "2024-11-30",
        "2024-12-31"
    ],
    injection_rate=500000,
    withdrawal_rate=500000,
    max_volume=1000000,
    storage_cost_per_month=100000
)

print(f"Contract Value = ${contract_value:,.2f}")