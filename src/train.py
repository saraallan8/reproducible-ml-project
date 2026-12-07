import pandas as pd
import os
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score
import mlflow
import mlflow.sklearn
import yaml

with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

random_state = params["training"]["random_state"]
n_estimators = params["training"]["n_estimators"]

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("House Price Prediction")

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

X_train = train.drop("price", axis=1)
y_train = train["price"]

X_test = test.drop("price", axis=1)
y_test = test["price"]


numerical_features = X_train.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "string"]
).columns.tolist()


preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)


models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=15,
        random_state=random_state,
        n_jobs=-1
    )
}


os.makedirs("models", exist_ok=True)


results = {}


for name, model in models.items():

    with mlflow.start_run(run_name=name):

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = mse ** 0.5
        r2 = r2_score(y_test, predictions)

        mlflow.log_param("model_name", name)

        if name == "Linear Regression":
         mlflow.log_param("fit_intercept", model.fit_intercept)

        elif name == "Random Forest":
         mlflow.log_param("n_estimators", model.n_estimators)
         mlflow.log_param("max_depth", model.max_depth)
         mlflow.log_param("random_state", model.random_state)

        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("MSE", mse)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("R2", r2)

        mlflow.sklearn.log_model(
          pipeline,
          name="model",
          skops_trusted_types=["sklearn.tree._tree.Tree"]
       )

        results[name] = {
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        }

        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2:", r2)

    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(pipeline, f"models/{filename}")

print("\n========== MODEL COMPARISON ==========")

results_df = pd.DataFrame(results).T

print(results_df.to_string())

results_df.to_csv("models/model_comparison.csv")

print("\nModels and comparison results saved!")
