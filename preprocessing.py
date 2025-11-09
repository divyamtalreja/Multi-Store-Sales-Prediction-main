# src/preprocessing.py
import pandas as pd
import numpy as np
import re

# ------------------------
# Helper Functions
# ------------------------
def name_correction(x):
    """Clean shop/item/category names (handles Russian/foreign characters)."""
    x = str(x).lower()
    x = x.partition('[')[0]  # remove brackets
    x = x.partition('(')[0]
    x = re.sub('[^A-Za-z0-9А-Яа-я]+', ' ', x)  # remove special chars
    x = x.replace('  ', ' ')
    x = x.strip()
    return x

# ------------------------
# Main Preprocessing Function
# ------------------------
def preprocess_data():
    # Load raw datasets
    sales_df = pd.read_csv('data/raw/sales_train.csv')  # date, date_block_num, shop_id, item_id, item_price, item_cnt_day
    items_df = pd.read_csv('data/raw/items.csv')        # item_id, item_name, item_category_id
    items_cat_df = pd.read_csv('data/raw/item_categories.csv')  # item_category_id, item_category_name
    shops_df = pd.read_csv('data/raw/shops.csv')        # shop_id, shop_name

    # Clean names
    items_df['item_name'] = items_df['item_name'].apply(name_correction)
    items_cat_df['item_category_name'] = items_cat_df['item_category_name'].apply(name_correction)
    shops_df['shop_name'] = shops_df['shop_name'].apply(name_correction)

    # Merge category info into items
    items_df = items_df.merge(items_cat_df, on='item_category_id', how='left')

    # Merge items into sales_df
    sales_df = sales_df.merge(
        items_df[['item_id', 'item_name', 'item_category_id', 'item_category_name']],
        on='item_id', how='left'
    )

    # Merge shops into sales_df
    sales_df = sales_df.merge(
        shops_df[['shop_id', 'shop_name']], 
        on='shop_id', how='left'
    )

    # Ensure correct types
    sales_df['item_category_id'] = sales_df['item_category_id'].astype(int)
    sales_df['shop_id'] = sales_df['shop_id'].astype(int)
    sales_df['item_id'] = sales_df['item_id'].astype(int)

    # ------------------------
    # Outlier removal
    # ------------------------
    sales_df = sales_df[(sales_df.item_cnt_day < 900) & (sales_df.item_price < 300000)]

    # ------------------------
    # Aggregate to monthly sales (include category_id!)
    # ------------------------
    sales_monthly = sales_df.groupby(
        ['date_block_num','shop_id','item_id','item_category_id']
    ).agg({
        'item_cnt_day':'sum',
        'item_price':'mean'
    }).reset_index()
    sales_monthly.rename(columns={'item_cnt_day':'sales','item_price':'price'}, inplace=True)

    # Merge category name
    sales_monthly = sales_monthly.merge(
        items_df[['item_id','item_category_name']].drop_duplicates(),
        on='item_id', how='left'
    )
    
    # ------------------------
    # Category & shop-level monthly sales
    # ------------------------
    sales_monthly['category_sales_month'] = sales_monthly.groupby(
        ['item_category_id','date_block_num']
    )['sales'].transform('sum')

    sales_monthly['shop_sales_month'] = sales_monthly.groupby(
        ['shop_id','date_block_num']
    )['sales'].transform('sum')

    # ------------------------
    # Next month target (for prediction)
    # ------------------------
    sales_monthly = sales_monthly.sort_values(['shop_id','item_id','date_block_num'])
    sales_monthly['sales_next_month'] = sales_monthly.groupby(['shop_id','item_id'])['sales'].shift(-1)  # ✅ ADDED
    sales_monthly = sales_monthly.dropna(subset=['sales_next_month'])  # ✅ ADDED

    # ------------------------
    # Save preprocessed data
    # ------------------------
    sales_monthly.to_csv('data/processed/sales_clean.csv', index=False)
    print("Preprocessing complete. Saved to data/processed/sales_clean.csv")
    return sales_monthly

# ------------------------
# Standalone run
# ------------------------
if __name__ == "__main__":
    preprocess_data()
