
import pandas as pd
import os
import yaml

with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

test_size = params["preprocessing"]["test_size"]
random_state = params["preprocessing"]["random_state"]

from sklearn.model_selection import train_test_split

df = pd.read_csv("data/raw/data.csv")

print("Original dataset:", df.shape)

df = df[df["price"] > 0].copy()

print("After removing zero prices:", df.shape)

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

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=random_state
)

os.makedirs("data/processed", exist_ok=True)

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
