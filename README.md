# Customer Churn Prediction

A machine learning project for predicting customer churn using telecom customer data.

This project is designed to explore the full churn modeling workflow, from data analysis and feature engineering to model training, evaluation, and deployment through a simple Flask web application.

## Overview

Customer churn prediction helps businesses identify customers who are likely to leave a service. By detecting churn risk early, companies can improve retention strategies and reduce revenue loss.

This repository contains:

- exploratory data analysis notebooks
- preprocessing and feature engineering scripts
- model training and evaluation code
- prediction utilities
- a Flask app for serving churn predictions

## Project Goals

- build a reliable churn prediction pipeline
- engineer meaningful customer behavior features
- compare multiple machine learning models
- generate predictions for unseen customer data
- expose the model through a user-friendly web interface

## Project Structure

```text
Customer-Churn/
|-- api/              # Flask app and templates
|-- data/             # Training and test datasets
|-- notebooks/        # EDA and experimentation notebooks
|-- src/              # Core ML pipeline scripts
|-- LICENSE
`-- README.md
```

## Workflow

The project follows this general workflow:

1. Explore and understand the dataset
2. Clean and preprocess customer records
3. Create additional predictive features
4. Train multiple classification models
5. Evaluate model performance
6. Save trained artifacts for reuse
7. Serve predictions through a Flask app

## Models

The current modeling pipeline includes:

- Random Forest
- LightGBM
- XGBoost

These models are trained and compared to identify strong churn predictors.

## Tech Stack

- Python
- Pandas
- NumPy
- scikit-learn
- LightGBM
- XGBoost
- Flask
- Joblib
- Jupyter Notebook

## Getting Started

### Clone the repository

```bash
git clone <your-repository-url>
cd Customer-Churn
```

### Create a virtual environment

Using Conda:

```bash
conda create -p venv python=3.10 -y
conda activate ./venv
```

Or using `venv`:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install pandas numpy scikit-learn lightgbm xgboost flask joblib jupyter
```

## Running The Project

### Train models

```bash
cd src
python train_model.py
```

### Run the full pipeline

```bash
cd src
python main.py
```

### Run the Flask app

```bash
cd api
python app.py
```

Then open `http://127.0.0.1:5000/` in your browser.

## Future Improvements

- add a `requirements.txt` or `environment.yml`
- improve experiment tracking
- add model performance visualizations
- containerize the application
- deploy the app to the cloud
- add tests for preprocessing and prediction logic

## License

This project includes a `LICENSE` file. See it for usage and distribution terms.
