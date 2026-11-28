import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

df = pd.read_csv("data/raw/data.csv")

print("========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== NUMERICAL SUMMARY ==========")
print(df.describe())

print("\n========== CATEGORICAL SUMMARY ==========")
print(df.select_dtypes(include=["str"]).describe())

print("\n========== PRICE SUMMARY ==========")
print(df["price"].describe())

price_limit = df["price"].quantile(0.99)

visual_prices = df[
    (df["price"] > 0) &
    (df["price"] <= price_limit)
]

plt.figure(figsize=(10, 5))

sns.histplot(data=visual_prices, x="price", bins=50)

plt.title("House Price Distribution - Central 99%")
plt.xlabel("House Price ($)")
plt.ylabel("Number of Houses")

plt.show()

print("Original records:", len(df))
print("Records displayed:", len(visual_prices))
print("99th percentile:", price_limit)

# 1. Check zero prices
print("\n========== ZERO PRICE CHECK ==========")
print("Zero prices:", (df["price"] == 0).sum())

# 2. Identify high-price outliers using IQR
Q1 = df["price"].quantile(0.25)
Q3 = df["price"].quantile(0.75)
IQR = Q3 - Q1

upper_bound = Q3 + 1.5 * IQR

outliers = df[df["price"] > upper_bound]

print("\n========== OUTLIER CHECK ==========")
print("Upper boundary:", upper_bound)
print("High-price outliers:", len(outliers))

# 3. Check correlations with price
print("\n========== PRICE CORRELATIONS ==========")

correlations = df.select_dtypes(
    include="number"
).corr()["price"].sort_values(ascending=False)

print(correlations)
