# Reproducible ML Project – House Price Prediction

## 📌 Project Overview

This project implements a reproducible Machine Learning pipeline for House Price Prediction.

It uses **DVC (Data Version Control)** to manage data and pipeline stages, **MLflow** to track experiments, and GitHub for source code version control.

The project automates data preprocessing, model training, and model evaluation to ensure that experiments can be reproduced consistently.

## 🎯 Project Objectives

- Build a reproducible Machine Learning workflow.
- Automate preprocessing, training, and evaluation.
- Train and compare multiple Machine Learning models.
- Track experiments using MLflow.
- Manage data and pipeline dependencies using DVC.
- Store DVC-tracked data in Google Drive.

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- DVC
- DVC Google Drive
- MLflow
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
├── src/
│   ├── data_preprocessing.py
│   ├── train.py
│   └── evaluate.py
│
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

## 👩‍💻 Author

**Sara Allan**

GitHub: [@saraallan8](https://github.com/saraallan8)

---

⭐ This project demonstrates how to build and manage a reproducible Machine Learning pipeline using DVC, MLflow, Python, and GitHub.
