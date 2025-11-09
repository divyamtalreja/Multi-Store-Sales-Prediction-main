# src/feature_engineering.py
import pandas as pd
import numpy as np

def add_advanced_features(clean_df, raw_df=None):
    """
    Adds lag, rolling, temporal, trend, popularity, and encoded features
    to preprocessed sales data, including shop & category trends.

    Parameters:
        clean_df (pd.DataFrame): Preprocessed monthly sales data.
        raw_df (pd.DataFrame, optional): Raw sales data (with 'date' column).

    Returns:
        pd.DataFrame: DataFrame with engineered features.
    """
    df = clean_df.copy()

    # ------------------------
    # Date column
    # ------------------------
    if raw_df is not None and 'date' in raw_df.columns:
        date_map = raw_df[['shop_id','item_id','date_block_num','date']].drop_duplicates()
        df = df.merge(date_map, on=['shop_id','item_id','date_block_num'], how='left')
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
    else:
        df['date'] = pd.to_datetime(df['date_block_num'].astype(str) + '-01', format='%Y-%m-%d', errors='coerce')

    df['date'] = df['date'].fillna(pd.Timestamp('2013-01-01'))
    df = df.sort_values(['shop_id','item_id','date'])

    # ------------------------
    # Lag Features
    # ------------------------
    for lag in [1, 3, 6, 12]:
        df[f'sales_lag_{lag}'] = df.groupby(['shop_id','item_id'])['sales'].shift(lag)
        df[f'price_lag_{lag}'] = df.groupby(['shop_id','item_id'])['price'].shift(lag)
        # New: Category & shop lag features
        df[f'category_sales_lag_{lag}'] = df.groupby(['item_category_id'])['category_sales_month'].shift(lag)
        df[f'shop_sales_lag_{lag}'] = df.groupby(['shop_id'])['shop_sales_month'].shift(lag)

    # ------------------------
    # Rolling Features
    # ------------------------
    for window in [3, 6, 12]:
        df[f'rolling_sales_mean_{window}'] = df.groupby(['shop_id','item_id'])['sales'].transform(
            lambda x: x.shift(1).rolling(window).mean())
        df[f'rolling_sales_std_{window}'] = df.groupby(['shop_id','item_id'])['sales'].transform(
            lambda x: x.shift(1).rolling(window).std())
        # New: Category & shop rolling
        df[f'rolling_category_sales_mean_{window}'] = df.groupby(['item_category_id'])['category_sales_month'].transform(
            lambda x: x.shift(1).rolling(window).mean())
        df[f'rolling_shop_sales_mean_{window}'] = df.groupby(['shop_id'])['shop_sales_month'].transform(
            lambda x: x.shift(1).rolling(window).mean())

    # ------------------------
    # Price Features
    # ------------------------
    df['price_diff'] = df['price'] - df.groupby(['shop_id','item_id'])['price'].shift(1)
    df['price_pct_change'] = df.groupby(['shop_id','item_id'])['price'].pct_change()

    # ------------------------
    # Temporal Features
    # ------------------------
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
    df['is_weekend'] = df['day_of_week'] >= 5
    df['is_quarter_end'] = df['date'].dt.is_quarter_end.astype(int)

    # ------------------------
    # Holiday / Promo Features
    # ------------------------
    df['is_holiday'] = df.get('holiday', 0)
    df['promo'] = df.get('promo', 0)
    df['promo_holiday'] = df['promo'] * df['is_holiday']
    df['promo_trend'] = df['promo'] * np.arange(len(df))
    df['price_promo'] = df['price'] * df['promo']

    # ------------------------
    # Trend & Popularity
    # ------------------------
    df['trend'] = np.arange(len(df))
    df['item_popularity'] = df.groupby('item_id')['sales'].transform('sum')
    df['shop_popularity'] = df.groupby('shop_id')['sales'].transform('sum')
    df['category_popularity'] = df.groupby('item_category_id')['sales'].transform('sum')

    # ------------------------
    # Encoding
    # ------------------------
    df['shop_id_cat'] = df['shop_id'].astype('category').cat.codes
    df['item_id_cat'] = df['item_id'].astype('category').cat.codes

    # Ensure item_category_id is present
    if 'item_category_id' not in df.columns:
        if raw_df is not None and 'item_category_id' in raw_df.columns:
            df['item_category_id'] = df['item_id'].map(
                raw_df.groupby('item_id')['item_category_id'].first()
            )
        else:
            df['item_category_id'] = -1

    df['item_category_id'] = df['item_category_id'].fillna(-1).astype(int)

    return df
