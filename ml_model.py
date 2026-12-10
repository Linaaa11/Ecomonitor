"""ИИ-модели прогноза: Random Forest, Linear Regression, SARIMA."""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from features import build_features


FEATURE_COLS = [
    "lag_1", "lag_24", "lag_168",
    "ma_6", "ma_24", "ma_168",
    "std_24", "median_24",
    "hour", "dayofweek", "month",
]


def _calc_metrics(y_test, y_pred):
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    nonzero = y_test != 0
    mape = (
        np.mean(np.abs((y_test[nonzero] - y_pred[nonzero]) / y_test[nonzero]))
        * 100
        if nonzero.any() else np.nan
    )
    return {"MAE": mae, "RMSE": rmse, "MAPE, %": mape}


def train_model(df, column, model_type="rf"):
    """ML-модель на признаках (Random Forest / Linear Regression)."""
    features = build_features(df, column)
    data = features.dropna(subset=FEATURE_COLS + ["actual"]).copy()

    X = data[FEATURE_COLS].values
    y = data["actual"].values

    split = int(len(data) * 0.7)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    if model_type == "lr":
        model = LinearRegression()
        name = "Линейная регрессия"
    else:
        model = RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        )
        name = "Random Forest"

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_time = time.perf_counter() - t0

    metrics = _calc_metrics(y_test, y_pred)
    metrics.update({
        "train_size": len(X_train),
        "test_size": len(X_test),
        "n_features": len(FEATURE_COLS),
        "train_time_s": round(train_time, 3),
        "predict_time_s": round(predict_time, 4),
    })

    return {
        "model": model,
        "name": name,
        "y_test": y_test,
        "y_pred": y_pred,
        "timestamps": data["timestamp"].iloc[split:].values,
        "metrics": metrics,
        "feature_importance": (
            pd.Series(model.feature_importances_, index=FEATURE_COLS)
            .sort_values(ascending=False)
            if hasattr(model, "feature_importances_") else None
        ),
    }


def train_sarima(df, column, order=(1, 1, 1), seasonal_order=(1, 1, 1, 24)):
    """SARIMA-модель: сезонная ARIMA с периодом 24 (сутки)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = df[column].astype(float).values
    split = int(len(y) * 0.7)
    y_train, y_test = y[:split], y[split:]

    t0 = time.perf_counter()
    model = SARIMAX(
        y_train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_pred = fitted.forecast(steps=len(y_test))
    predict_time = time.perf_counter() - t0

    metrics = _calc_metrics(y_test, y_pred)
    metrics.update({
        "train_size": len(y_train),
        "test_size": len(y_test),
        "n_features": "—",
        "train_time_s": round(train_time, 3),
        "predict_time_s": round(predict_time, 4),
    })

    return {
        "model": fitted,
        "name": "SARIMA",
        "y_test": y_test,
        "y_pred": y_pred,
        "timestamps": df["timestamp"].iloc[split:].values,
        "metrics": metrics,
        "feature_importance": None,
    }