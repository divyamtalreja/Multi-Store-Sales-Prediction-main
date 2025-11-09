# src/train.py
import pandas as pd
import numpy as np
import mlflow
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from models import train_models
from functools import reduce

def train_pipeline():
    # ------------------- Load data -------------------
    df = pd.read_csv('data/processed/sales_features.csv')
    df['date'] = pd.to_datetime(df['date'], errors='coerce')

    target = 'sales_next_month'
    exclude_cols = [target, 'date', 'shop_id', 'item_id', 'holiday',
                    'item_name', 'item_category_name', 'shop_name']
    features = [c for c in df.columns if c not in exclude_cols]
    X, y = df[features], df[target]

    # ------------------- Train/Test Split -------------------
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    # ------------------- MLflow -------------------
    mlflow.set_experiment("Sales_Forecast_NextMonth")
    with mlflow.start_run():
        models = train_models(X_train, y_train)
        mlflow.log_param("models_trained", list(models.keys()))
        mlflow.log_param("feature_count", len(features))

        # Load lookup tables
        shops_df = pd.read_csv('data/raw/shops.csv')[['shop_id','shop_name']]
        items_df = pd.read_csv('data/raw/items.csv')[['item_id','item_name','item_category_id']]
        categories_df = pd.read_csv('data/raw/item_categories.csv')[['item_category_id','item_category_name']]

        # ------------------- Generate Forecasts per model -------------------
        for name, model in models.items():
            print(f"\n🔮 Forecasting with {name.upper()}...")

            # Prepare predictions
            if name == 'bilstm_gru':
                with open("data/processed/lstm_scaler.pkl", "rb") as f:
                    scaler = pickle.load(f)
                seq_features = ['sales_lag_1','sales_lag_3','sales_lag_6','sales_lag_12']
                X_seq_test = scaler.transform(X_test[seq_features].fillna(0).values)
                X_seq_test = X_seq_test.reshape((X_seq_test.shape[0], len(seq_features), 1))
                preds = model.predict(X_seq_test).flatten()

            else:
                preds = model.predict(X_test.fillna(0))

            # Base forecast df
            forecast_df = df.loc[X_test.index, ['shop_id','item_id','item_category_id','date']].copy()
            forecast_df['pred_next_month'] = preds

            # Deduplicate only for DL models
            if name in ['bilstm_gru']:
                forecast_df = forecast_df.groupby(
                    ['shop_id','item_id','item_category_id','date'], as_index=False
                )['pred_next_month'].mean()

            # Merge human-readable columns
            forecast_df = (
                forecast_df.merge(shops_df, on='shop_id', how='left')
                           .merge(items_df, on=['item_id','item_category_id'], how='left')
                           .merge(categories_df, on='item_category_id', how='left')
            )
            forecast_df['pred_next_month'] = forecast_df['pred_next_month'].clip(0,10000).round(2)
            forecast_df['month'] = forecast_df['date'].dt.to_period('M').dt.to_timestamp()

            # ------------------- Save Item/Shop/Category CSVs -------------------
            Path("data/processed").mkdir(parents=True, exist_ok=True)

            # Item-level
            forecast_df.to_csv(f"data/processed/forecast_{name}_item.csv", index=False)

            # Shop-level
            shop_monthly = forecast_df.groupby(['shop_id','shop_name','month'],as_index=False)['pred_next_month'].sum()
            shop_monthly.rename(columns={'pred_next_month':'total_predicted_sales'}, inplace=True)
            shop_monthly.to_csv(f"data/processed/forecast_{name}_shop_monthly.csv", index=False)

            # Category-level
            cat_monthly = forecast_df.groupby(['item_category_id','item_category_name','month'],as_index=False)['pred_next_month'].sum()
            cat_monthly.rename(columns={'pred_next_month':'total_predicted_sales'}, inplace=True)
            cat_monthly.to_csv(f"data/processed/forecast_{name}_category_monthly.csv", index=False)

            print(f"✅ Saved forecasts for {name}")

    # ------------------- Ensemble Forecast -------------------
    print("\n⚡ Building Ensemble Forecast...")
    dfs = []
    for name in models.keys():
        df_m = pd.read_csv(f"data/processed/forecast_{name}_item.csv")
        df_m = df_m[['shop_id','item_id','item_category_id','date','pred_next_month']]
        df_m.rename(columns={'pred_next_month': f'pred_{name}'}, inplace=True)
        dfs.append(df_m)

    # Merge on keys only
    ensemble_df = reduce(lambda left, right: pd.merge(
        left, right,
        on=['shop_id','item_id','item_category_id','date'],
        how='outer'
    ), dfs)

    pred_cols = [c for c in ensemble_df.columns if c.startswith('pred_')]
    ensemble_df[pred_cols] = ensemble_df[pred_cols].fillna(0)
    ensemble_df['pred_ensemble'] = ensemble_df[pred_cols].mean(axis=1)

    # Deduplicate
    ensemble_df = ensemble_df.groupby(['shop_id','item_id','item_category_id','date'], as_index=False)['pred_ensemble'].mean()

    # Merge human-readable columns
    ensemble_df = (
        ensemble_df.merge(shops_df, on='shop_id', how='left')
                   .merge(items_df, on=['item_id','item_category_id'], how='left')
                   .merge(categories_df, on='item_category_id', how='left')
    )
    ensemble_df['month'] = pd.to_datetime(ensemble_df['date']).dt.to_period('M').dt.to_timestamp()

    # Save ensemble CSVs
    ensemble_df.to_csv("data/processed/forecast_ensemble_item.csv", index=False)
    shop_monthly = ensemble_df.groupby(['shop_id','shop_name','month'],as_index=False)['pred_ensemble'].sum()
    shop_monthly.rename(columns={'pred_ensemble':'total_predicted_sales'}, inplace=True)
    shop_monthly.to_csv("data/processed/forecast_ensemble_shop_monthly.csv", index=False)

    cat_monthly = ensemble_df.groupby(['item_category_id','item_category_name','month'],as_index=False)['pred_ensemble'].sum()
    cat_monthly.rename(columns={'pred_ensemble':'total_predicted_sales'}, inplace=True)
    cat_monthly.to_csv("data/processed/forecast_ensemble_category_monthly.csv", index=False)

    print("✅ Ensemble forecast saved (item/shop/category).")
    print("\n🎯 All models + ensemble completed.")
    return models

if __name__ == "__main__":
    train_pipeline()
