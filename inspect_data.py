
import pandas as pd
import os

# 1. Define the dataset path
data_path = "data/raw/data.csv"

# 2. Check if the dataset exists
if os.path.exists(data_path):

    # 3. Load the dataset
    df = pd.read_csv(data_path)

    # 4. Display basic information
    print("========== DATASET INFORMATION ==========")

    print("\nDataset loaded successfully!")
    print("Shape (rows, columns):", df.shape)

    # 5. Display first 5 rows
    print("\n========== FIRST 5 ROWS ==========")
    print(df.head())

    # 6. Display column names
    print("\n========== COLUMN NAMES ==========")
    print(df.columns.tolist())

    # 7. Display data types
    print("\n========== DATA TYPES ==========")
    print(df.dtypes)

    # 8. Display missing values
    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    # 9. Display duplicate records
    print("\n========== DUPLICATES ==========")
    print("Duplicate rows:", df.duplicated().sum())

else:
    print("Dataset not found! Check the file location.")

