import pandas as pd
from pathlib import Path

# Folder where forecast CSVs are saved
data_dir = Path("C:/Users/admin/TimeSeries-Multi-StoreSales/data/processed")

# List all model CSVs
files = ["forecast_xgb.csv", "forecast_lgbm.csv", "forecast_cat.csv", "forecast_lstm.csv"]

dfs = []
for file in files:
    df = pd.read_csv(data_dir / file)
    df['model'] = file.split('.')[0].replace('forecast_', '').upper()  # add model column
    # Ensure correct types
    df = df.astype({
        'shop_id': 'int32',
        'item_id': 'int32',
        'item_category_id': 'int32',
        'pred_next_month': 'float'
    })
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    dfs.append(df)

# Combine all models into one dataframe
combined_df = pd.concat(dfs, ignore_index=True)

# Output for Power BI
dataset = combined_df
