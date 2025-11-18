import os
import pandas as pd

RAW_PATH = "kaggle_house/train.csv"
OUT_PATH = "data/house_prices.csv"

os.makedirs("data", exist_ok=True)

# Load Raw Kaggle Data
if not os.path.exists(RAW_PATH):
    raise FileNotFoundError(
        f"File {RAW_PATH} not found. Please run the Kaggle data download script first!"
    )

df = pd.read_csv(RAW_PATH)
print("Loaded raw Kaggle dataset:", df.shape)

# Select necessary columns
df = pd.DataFrame({
    "area": df["GrLivArea"],               # usable area
    "rooms": df["BedroomAbvGr"],           # number of bedrooms
    "district": df["Neighborhood"],        # district/area
    "year_built": df["YearBuilt"],         # year built
    "price": df["SalePrice"],              # house price
})

print("Selected columns:", df.columns.tolist())

# Handle missing values (if any)
print("Handling missing values...")

df["area"] = df["area"].fillna(df["area"].median())
df["rooms"] = df["rooms"].fillna(df["rooms"].mode()[0])
df["district"] = df["district"].fillna("Unknown")
df["year_built"] = df["year_built"].fillna(df["year_built"].median())
df["price"] = df["price"].fillna(df["price"].median())

# Remove unreasonable outliers
df = df[df["area"] > 100]          # <100 sqft is noise
df = df[df["price"] > 20000]       # price too low is abnormal
df = df[df["year_built"] >= 1870]  # dataset Ames contains houses from 1870+

print("After cleaning:", df.shape)

# Export CSV file in the correct API format
df.to_csv(OUT_PATH, index=False)

print("File:", OUT_PATH)
print(df.head())
