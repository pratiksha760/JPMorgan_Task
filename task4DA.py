import pandas as pd

# 1. LOAD DATA
file_path = r"C:\Users\prati\OneDrive\Desktop\jpMorgan\Task 3 and 4_Loan_Data.csv"


df = pd.read_csv( r"C:\Users\prati\OneDrive\Desktop\jpMorgan\Task 3 and 4_Loan_Data.csv")


print("Dataset Loaded Successfully!")
print(df.head())

# 2. CHECK DATA
print("\nDataset Shape:")
print(df.shape)
print("\nColumns:")
print(df.columns)
print("\nMissing Values:")
print(df.isnull().sum())

# Remove missing values
df = df.dropna()

# 3. CREATE FICO SCORE BUCKETS
def create_fico_rating(data, number_of_buckets):

    data = data.copy()

    # Create equal sized buckets
    data["fico_bucket"] = pd.qcut(
        data["fico_score"],
        q=number_of_buckets,
        labels=False
    )
    # Lower rating = better credit score
    data["rating"] = (
        number_of_buckets
        -
        data["fico_bucket"]
    )

    return data

# Number of categories required

number_of_buckets = 5
df = create_fico_rating(
    df,
    number_of_buckets
)
# 4. DISPLAY FICO RATING MAP
rating_map = (
    df.groupby("rating")
    ["fico_score"]
    .agg(
        [
            "min",
            "max",
            "count"
        ]
    )
)
print("\nFICO Rating Map:")
print(rating_map)

# 5. DEFAULT PROBABILITY BY RATING
pd_table = (
    df.groupby("rating")
    ["default"]
    .mean()
)

print("\nProbability of Default by Rating:")
print(pd_table)

# 6. FUNCTION TO PREDICT RATING
def predict_fico_rating(fico_score):

    bucket = pd.qcut(
        df["fico_score"],
        q=number_of_buckets,
        labels=False
    )


    temp = pd.DataFrame()

    temp["fico_score"] = df["fico_score"]

    temp["rating"] = (
        number_of_buckets
        -
        bucket
    )


    closest = (
        abs(temp["fico_score"] - fico_score)
        .idxmin()
    )


    return int(
        temp.loc[closest,"rating"]
    )
# 7. TEST
print("\nTesting FICO Ratings")

print(
    "FICO 550:",
    predict_fico_rating(550)
)


print(
    "FICO 700:",
    predict_fico_rating(700)
)


print(
    "FICO 820:",
    predict_fico_rating(820)
)