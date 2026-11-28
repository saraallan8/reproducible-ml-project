
import pandas as pd
import os

from sklearn.model_selection import train_test_split

# 1. Load original dataset
df = pd.read_csv("data/raw/data.csv")

print("Original dataset:", df.shape)

# 2. Remove records with zero prices
df = df[df["price"] > 0].copy()

print("After removing zero prices:", df.shape)

# 3. Select useful features
features = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "yr_built",
    "yr_renovated",
    "city",
    "statezip"
]

X = df[features]
y = df["price"]

# 4. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 5. Create processed folder
os.makedirs("data/processed", exist_ok=True)

# 6. Save training and testing datasets
train_data = X_train.copy()
train_data["price"] = y_train

test_data = X_test.copy()
test_data["price"] = y_test

train_data.to_csv("data/processed/train.csv", index=False)
test_data.to_csv("data/processed/test.csv", index=False)

# 7. Display results
print("\n========== PREPROCESSING RESULTS ==========")

print("Training records:", len(train_data))
print("Testing records:", len(test_data))

print("\nTraining dataset saved successfully!")
print("Testing dataset saved successfully!")
