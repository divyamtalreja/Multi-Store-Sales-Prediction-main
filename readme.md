# Multi-Store Sales Forecasting & BI Integration Pipeline

![Build Status](https://img.shields.io/badge/build-passing-brightgreen)
![Python Version](https://img.shields.io/badge/python-3.9-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📊 Overview

This project predicts monthly sales for multiple products across multiple stores using historical daily sales data from the [Kaggle Predict Future Sales competition](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales). The pipeline leverages advanced **time-series feature engineering**, multiple **machine learning and deep learning models**, and integrates with **Power BI** and **Grafana** for business insights.

**Goal:** Generate accurate, actionable forecasts for shop-level and product-level sales.

---

## 🧩 Features

- **End-to-End Pipeline:** Automated workflow using **Prefect**, including preprocessing, feature engineering, model training, and version control via **DVC**.
- **Advanced Feature Engineering:** Lag, rolling, trend, temporal, and promotional features for items, shops, and categories.
- **Hybrid Modeling:** XGBoost, LightGBM, CatBoost, ARIMA, and BiLSTM+GRU for robust forecasting.
- **Infrastructure & Deployment:** Dockerized environment, local HTTPS hosting using self-signed certificates, mounted drives for Grafana, Power BI integration.
- **Business-Ready Output:** Aggregated, rounded forecasts per shop/product ready for analytics.

---

## 📁 Project Structure

```
multi-store-sales-forecast/
├── data/
│   ├── raw/                  # Raw sales, items, shops, categories CSVs
│   └── processed/            # Cleaned data, feature-engineered CSVs, saved models
├── src/
│   ├── preprocessing.py       # Data cleaning & monthly aggregation
│   ├── feature_engineering.py # Lag, rolling, trend, and temporal features
│   ├── models.py              # ML & DL training (XGBoost, LGBM, CatBoost, ARIMA, BiLSTM+GRU)
│   ├── train_pipeline.py      # Integrates feature engineering & model training
│   ├── pipeline_flow.py       # Prefect workflow orchestration
│   └── generate_cert.py       # Python script to generate self-signed certificates
├── notebooks/                 # EDA and model experiments
├── Dockerfile                 # Docker container config
├── README.md                  # Project documentation
└── requirements.txt           # Python dependencies
```

---

## 🚀 Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/yourusername/multi-store-sales-forecast.git
   cd multi-store-sales-forecast
   ```

2. Build the Docker container:

   ```bash
   docker build -t sales-forecast-pipeline .
   ```

3. Run the container with mounted data:

   ```bash
   docker run -p 8888:8888 -v $(pwd)/data:/app/data sales-forecast-pipeline
   ```

---

## 🔐 Generating Certificates

Generate self-signed certificate for local HTTPS hosting:

### Using Python Script:

```bash
python src/generate_cert.py --output_dir certs --key server.key --cert server.crt
```

### Using OpenSSL (Alternative):

```bash
mkdir certs
openssl req -x509 -nodes -days 365 -newkey rsa:2048 -keyout certs/server.key -out certs/server.crt
```

Certificates are used to host Grafana dashboards or serve files securely on localhost.

---

## 📊 Using Docker with Grafana

- **Mounted Drive for Grafana:** Persist dashboards and data:

  ```bash
  docker run -d \
    -p 3000:3000 \
    -v $(pwd)/grafana-data:/var/lib/grafana \
    --name grafana grafana/grafana
  ```

- Configure Grafana to use the generated certificates for HTTPS access.

---

## 🛠️ Usage

1. Run the full sales forecasting pipeline:

   ```bash
   python src/pipeline_flow.py
   ```

2. Outputs:

   - Cleaned & feature-engineered data: `data/processed/sales_clean.csv`
   - Trained ML & DL models: `data/processed/model_*.pkl / .h5`
   - Forecast CSVs per model
   - Aggregated dataset for **Power BI**
   - Grafana dashboard hosted locally with HTTPS

3. Visualize & analyze:

   - Open Grafana at `https://localhost:3000`
   - Connect Power BI to `data/processed/`

---

## 🔧 Key Technologies

- **Data Processing & Feature Engineering:** Pandas, NumPy
- **Machine Learning:** XGBoost, LightGBM, CatBoost, ARIMA
- **Deep Learning:** Keras (BiLSTM + GRU)
- **Workflow & MLOps:** Prefect, DVC, Docker
- **Visualization & BI:** Grafana, Power BI

---

## 📈 Results

- Accurate monthly sales forecasts per shop and product
- Aggregated outputs enable **business decision-making and inventory planning**
- Interactive dashboards in **Power BI and Grafana** for real-time visualization
- Local HTTPS hosting ensures secure access to dashboards and data

---



## 🚀 Future Enhancements

- Hyperparameter tuning for deep learning models
- Include external data (holidays, weather, promotions)
- Cloud-hosted version for multi-user access
- Enhanced Grafana dashboards with interactive filters and metrics

---

## 👤 Author

**Divyam Talreja** – [GitHub Profile](https://(https://github.com/DivyamTalreja0505))
