"""Инженерные признаки для анализа потребления."""
import numpy as np
import pandas as pd


WINDOWS = [6, 12, 24, 168]


def build_features(df, column):
    """
    Строит набор признаков для выбранного ресурса:
    - лаги (t-1, t-24, t-168)
    - скользящие статистики (MA, STD, min, max, медиана, IQR, CV)
      по окнам 6, 12, 24, 168 часов
    - EWMA (span 6, 24, 168)
    - индикаторы времени (час, день недели, месяц)
    - ошибка прогноза и z-score отклонения от скользящего среднего
    """
    y = df[column].astype(float)
    out = pd.DataFrame({"timestamp": df["timestamp"], "actual": y})

    # Лаги
    out["lag_1"] = y.shift(1)
    out["lag_24"] = y.shift(24)
    out["lag_168"] = y.shift(168)

    # Скользящие статистики по окнам
    for w in WINDOWS:
        roll = y.rolling(w, min_periods=w)
        out[f"ma_{w}"] = roll.mean()
        out[f"std_{w}"] = roll.std()
        out[f"min_{w}"] = roll.min()
        out[f"max_{w}"] = roll.max()
        out[f"median_{w}"] = roll.median()

        q25 = roll.quantile(0.25)
        q75 = roll.quantile(0.75)
        out[f"iqr_{w}"] = q75 - q25

        # CV = σ / μ (защита от деления на ноль)
        out[f"cv_{w}"] = out[f"std_{w}"] / out[f"ma_{w}"].replace(0, np.nan)

    # EWMA
    out["ewma_6"] = y.ewm(span=6, adjust=False).mean()
    out["ewma_24"] = y.ewm(span=24, adjust=False).mean()
    out["ewma_168"] = y.ewm(span=168, adjust=False).mean()

    # Индикаторы времени
    ts = pd.to_datetime(df["timestamp"])
    out["hour"] = ts.dt.hour
    out["dayofweek"] = ts.dt.dayofweek
    out["month"] = ts.dt.month

    # Ошибка прогноза (прогноз = лаг 24)
    out["forecast"] = out["lag_24"]
    out["error"] = out["actual"] - out["forecast"]

    # Z-score отклонения от скользящего среднего
    out["z_24"] = (
        (out["actual"] - out["ma_24"]) / out["std_24"].replace(0, np.nan)
    )

    return out