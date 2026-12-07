# Reproducible ML Project – House Price Prediction

## 📌 Project Overview

This project implements a reproducible machine learning pipeline and HTTP prediction service for house prices.

It uses **DVC (Data Version Control)** to manage data and pipeline stages, **MLflow** to track experiments, **FastAPI** to serve predictions, and **Docker** to package the API.

The project automates data preprocessing, model training, and evaluation, and includes **pytest** tests for the API.

## 🎯 Project Objectives

- Build a reproducible Machine Learning workflow.
- Automate preprocessing, training, and evaluation.
- Train and compare multiple Machine Learning models.
- Track experiments using MLflow.
- Manage data and pipeline dependencies using DVC.
- Store DVC-tracked data in Google Drive.
- Serve predictions through a validated REST API.
- Package and run the API in Docker.
- Test API behavior with pytest.

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- DVC
- DVC Google Drive
- MLflow
- FastAPI and Uvicorn
- Docker
- pytest
- Git and GitHub

## 📂 Project Structure

```text
reproducible-ml-project/
│
├── data/
│   ├── raw/
│   │   └── data.csv
│   └── processed/
│       ├── train.csv
│       └── test.csv
│
├── models/
│   ├── linear_regression.pkl
│   ├── random_forest.pkl
│   └── model_comparison.csv
│
├── reports/
│   └── metrics.json
│
├── tests/
│   └── test_app.py
│
├── src/
│   ├── data_preprocessing.py
│   ├── train.py
│   └── evaluate.py
│
├── app.py
├── Dockerfile
├── .dockerignore
├── pytest.ini
├── requirements-prod.txt
├── .dvc/
├── dvc.yaml
├── dvc.lock
├── .dvcignore
├── .gitignore
└── README.md
```

## ⚙️ Machine Learning Pipeline

The pipeline consists of three main stages:

### 1. Data Preprocessing

**Script:** `src/data_preprocessing.py`

- Loads the raw dataset.
- Prepares the data for model training.
- Splits the dataset into training and testing sets.
- Saves the processed datasets.

Outputs:
- `data/processed/train.csv`
- `data/processed/test.csv`

### 2. Model Training

**Script:** `src/train.py`

- Loads the processed training and testing datasets.
- Trains Linear Regression and Random Forest models.
- Tracks experiment parameters using MLflow.
- Saves the trained models.
- Generates a model comparison file.

Outputs:
- `models/linear_regression.pkl`
- `models/random_forest.pkl`
- `models/model_comparison.csv`

### 3. Model Evaluation

**Script:** `src/evaluate.py`

- Loads the trained models.
- Evaluates their performance on the test dataset.
- Calculates evaluation metrics.
- Saves the results in JSON format.

Metrics:
- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² (R-squared)

Output:
- `reports/metrics.json`

## 🔄 DVC Pipeline

DVC is used to define and automate the complete Machine Learning workflow.

The pipeline is configured in `dvc.yaml`.

Pipeline execution:

```bash
dvc repro
```

To visualize the pipeline:

```bash
dvc dag
```

To check the pipeline status:

```bash
dvc status
```

DVC automatically tracks dependencies, parameters, and outputs for each stage.

## ☁️ Data Version Control with Google Drive

Google Drive is configured as the DVC remote storage.

To upload tracked data and pipeline outputs:

```bash
dvc push
```

To download the tracked files:

```bash
dvc pull
```

To configure the remote:

```bash
dvc remote add -d myremote gdrive://YOUR_GOOGLE_DRIVE_FOLDER_ID
```

Google authentication may be required when accessing the remote.

**Note:** Google OAuth credentials should never be committed to GitHub.

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/saraallan8/reproducible-ml-project.git
```

### 2. Navigate to the project directory

```bash
cd reproducible-ml-project
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

If a `requirements.txt` file is provided:

```bash
pip install -r requirements.txt
```

Install DVC with Google Drive support:

```bash
pip install "dvc[gdrive]"
```

### 6. Download tracked data

```bash
dvc pull
```

### 7. Reproduce the pipeline

```bash
dvc repro
```

## 📊 Experiment Tracking

MLflow is used to track Machine Learning experiments, including:

- Model names
- Training parameters
- Evaluation metrics

To launch the MLflow UI:

```bash
mlflow ui
```

Open the following address in your browser:

```text
http://127.0.0.1:5000
```

## Prediction API

The API uses the trained Random Forest pipeline at `models/random_forest.pkl` by default. Download the DVC artifacts or run the pipeline before starting the API. If the model is missing, `/health` reports `degraded`, `/ready` returns HTTP 503, and predictions are unavailable.

Start the prediction API locally:

```bash
python -m uvicorn app:app --reload
```

Interactive API documentation is available at <http://127.0.0.1:8000/docs>.

Send a prediction request to `POST /predict` with the following JSON fields:

```json
{
  "bedrooms": 3,
  "bathrooms": 2,
  "sqft_living": 1800,
  "sqft_lot": 5000,
  "floors": 1,
  "waterfront": 0,
  "view": 0,
  "condition": 3,
  "yr_built": 1995,
  "yr_renovated": 0,
  "city": "Seattle",
  "statezip": "WA 98101"
}
```

The response contains the predicted price and the model path, for example:

```json
{
  "predicted_price": 484076.22,
  "model_path": "/app/models/random_forest.pkl"
}
```

The `model_path` value reflects the configured model location and will differ when running locally.

The API also provides `GET /health` for service health and `GET /ready` for model readiness.

## Automated Tests

Run the API test suite from the repository root:

```bash
python -m pytest
```

## Docker

Download the DVC artifacts and reproduce the pipeline to ensure the model file exists before building the image. The Dockerfile packages `models/random_forest.pkl` from the local `models/` directory:

```bash
dvc pull
dvc repro
docker build -t house-price-api .
docker run --rm -p 8000:8000 house-price-api
```

Open <http://127.0.0.1:8000/docs> to use the containerized API. To load a model at a different path inside the container, set `MODEL_PATH`:

```bash
docker run --rm -p 8000:8000 -e MODEL_PATH=/app/models/random_forest.pkl house-price-api
```

The production dependencies used by the image are listed in `requirements-prod.txt`.

## 👩‍💻 Author

**Sara Allan**

GitHub: [@saraallan8](https://github.com/saraallan8)

---

⭐ This project demonstrates how to build and manage a reproducible Machine Learning pipeline using DVC, MLflow, Python, and GitHub.
