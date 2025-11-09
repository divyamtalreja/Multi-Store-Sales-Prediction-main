# src/models.py
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

# ML models
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

# Deep learning
from keras.models import Sequential
from keras.layers import LSTM, GRU, Dense, Dropout, Bidirectional
from keras.callbacks import EarlyStopping


def train_models(X_train, y_train):
    models = {}
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    # -------------------
    # XGBoost
    # -------------------
    print("🚀 Training XGBoost...")
    xgb = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        n_jobs=-1,
        random_state=42
    )
    xgb.fit(X_train.fillna(0), y_train)
    models['xgb'] = xgb

    # -------------------
    # CatBoost
    # -------------------
    print("🚀 Training CatBoost...")
    cat = CatBoostRegressor(
        verbose=0,
        iterations=500,
        learning_rate=0.05,
        depth=8,
        random_seed=42
    )
    cat.fit(X_train.fillna(0), y_train)
    models['cat'] = cat

    # -------------------
    # LightGBM
    # -------------------
    print("🚀 Training LightGBM...")
    from lightgbm import early_stopping, log_evaluation

    lgbm = LGBMRegressor(
        objective='regression',
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=42,
        verbose=-1
    )

    X_train_lgb, X_val_lgb, y_train_lgb, y_val_lgb = train_test_split(
        X_train.fillna(0), y_train, test_size=0.1, shuffle=False
    )

    lgbm.fit(
        X_train_lgb, y_train_lgb,
        eval_set=[(X_val_lgb, y_val_lgb)],
        eval_metric='rmse',
        callbacks=[early_stopping(stopping_rounds=50), log_evaluation(50)]
    )
    models['lgbm'] = lgbm

    # -------------------
    # Hybrid BiLSTM + GRU
    # -------------------
    print("🚀 Training BiLSTM + GRU...")
    seq_features = ['sales_lag_1', 'sales_lag_3', 'sales_lag_6', 'sales_lag_12']

    scaler = MinMaxScaler()
    X_seq_raw = X_train[seq_features].fillna(0).values
    X_seq_scaled = scaler.fit_transform(X_seq_raw)
    X_seq = X_seq_scaled.reshape((X_seq_scaled.shape[0], len(seq_features), 1))

    model_dl = Sequential([
        Bidirectional(LSTM(64, activation='tanh', return_sequences=True), input_shape=(X_seq.shape[1], 1)),
        Dropout(0.3),
        GRU(32, activation='tanh'),
        Dropout(0.2),
        Dense(1)
    ])

    model_dl.compile(optimizer='adam', loss='mse')
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    model_dl.fit(
        X_seq, y_train,
        epochs=80,
        batch_size=64,
        validation_split=0.1,
        verbose=1,
        callbacks=[early_stop]
    )
    models['bilstm_gru'] = model_dl

    # Save scaler for LSTM/GRU reuse
    with open("data/processed/lstm_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # -------------------
    # ARIMA (single model trained on overall trend)
    # -------------------
    print("📈 Training ARIMA model (on global trend)...")
    y_series = y_train.fillna(0).values
    try:
        arima_model = ARIMA(y_series, order=(2, 1, 2))
        arima_fitted = arima_model.fit()
        models['arima'] = arima_fitted
        print("✅ ARIMA model trained successfully.")
    except Exception as e:
        print(f"⚠️ ARIMA failed: {e}")

    # -------------------
    # Save models
    # -------------------
    for name, m in models.items():
        if name == 'bilstm_gru':
            m.save(f"data/processed/model_{name}.h5")
        elif name == 'arima':
            with open(f"data/processed/model_{name}.pkl", "wb") as f:
                pickle.dump(m, f)
        else:
            with open(f"data/processed/model_{name}.pkl", "wb") as f:
                pickle.dump(m, f)

    print("✅ All models trained and saved successfully.")
    return models
