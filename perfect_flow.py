# src/perfect_flow.py
from prefect import flow, task
import subprocess
import pandas as pd
from preprocessing import preprocess_data
from feature_engineering import add_advanced_features
from train import train_pipeline
from grafana_utils import create_dashboard

# -----------------------------
# Tasks
# -----------------------------

@task
def run_preprocessing():
    """Run preprocessing and generate cleaned sales CSV"""
    df_clean = preprocess_data()
    return df_clean

@task
def run_feature_engineering():
    """Generate advanced features using clean CSV and raw dates"""
    clean_df = pd.read_csv("data/processed/sales_clean.csv")
    raw_df = pd.read_csv("data/raw/sales_train.csv")  # For 'date' column if needed
    df_fe = add_advanced_features(clean_df, raw_df)
    df_fe.to_csv("data/processed/sales_features.csv", index=False)
    return df_fe

@task
def run_training():
    """Train ML models with features and log in MLflow"""
    models = train_pipeline()
    return models

@task
def run_grafana():
    """Generate multi-model Grafana dashboard automatically"""
    create_dashboard()

@task
def run_dvc_repro():
    """Run DVC repro to version data, models, and dashboard"""
    subprocess.run("dvc repro", shell=True, check=True)

# -----------------------------
# Main Pipeline Flow
# -----------------------------

@flow(name="Sales_Forecast_Full_Pipeline")
def sales_forecast_pipeline():
    # Step 1: Preprocessing
    run_preprocessing()

    # Step 2: Feature Engineering
    run_feature_engineering()

    # Step 3: Train models and log in MLflow
    run_training()

    # Step 4: Generate Grafana dashboard
    #run_grafana()

    # Step 5: DVC version control
    run_dvc_repro()

# -----------------------------
# Entry Point
# -----------------------------
if __name__ == "__main__":
    sales_forecast_pipeline()
