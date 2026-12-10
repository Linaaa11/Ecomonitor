import numpy as np
import pandas as pd
import streamlit as st

from config import MIN_ROWS


@st.cache_data
def demo_data():
    rng = np.random.default_rng(42)
    time = pd.date_range("2026-01-01", periods=60 * 24, freq="h")
    working = (
        (time.hour >= 8)
        & (time.hour < 19)
        & (time.dayofweek < 5)
    ).astype(float)

    df = pd.DataFrame({
        "timestamp": time,
        "electricity": np.maximum(
            100 + 80 * working + rng.normal(0, 5, len(time)), 0
        ),
        "water": np.maximum(
            3 + 5 * working + rng.normal(0, 0.3, len(time)), 0
        ),
        "electricity_anomaly": False,
        "water_anomaly": False,
    })

    for column, start, duration, extra in [
        ("electricity", 1200, 4, 160),
        ("electricity", 1380, 3, 190),
        ("water", 1260, 6, 12),
        ("water", 1400, 5, 15),
    ]:
        rows = df.index[start:start + duration]
        df.loc[rows, column] += extra
        df.loc[rows, column + "_anomaly"] = True

    df[["electricity", "water"]] = (
        df[["electricity", "water"]].round(2)
    )
    return df


def read_csv(upload):
    df = pd.read_csv(upload)
    required = ["timestamp", "electricity", "water"]

    if not set(required).issubset(df.columns):
        raise ValueError("Нужны столбцы timestamp, electricity, water.")

    df = df[required].copy()
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce", utc=True
    ).dt.tz_convert(None)

    if df["timestamp"].isna().any():
        raise ValueError("Некоторые даты не удалось распознать.")

    for column in ["electricity", "water"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.sort_values("timestamp").reset_index(drop=True)
    df = handle_missing(df)

    if len(df) < MIN_ROWS:
        raise ValueError(f"Нужно минимум {MIN_ROWS} строк — 10 суток.")

    steps = df["timestamp"].diff().dropna()
    if not steps.eq(pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Нужен шаг ровно один час, без дублей и пропусков."
        )

    return df


def handle_missing(df):
    """Линейная интерполяция пропусков + отбрасывание отрицательных."""
    df = df.copy()
    for col in ["electricity", "water"]:
        df[col] = df[col].interpolate(method="linear").bfill().ffill()
        df[col] = df[col].clip(lower=0)
    return df


def normalize(df, column):
    """Min-max нормализация в диапазон [0, 1]."""
    y = df[column].astype(float)
    return (y - y.min()) / (y.max() - y.min() + 1e-9)


def aggregate_daily(df):
    """Агрегация до суточных сумм."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["timestamp"]).dt.date
    return d.groupby("date").agg(
        electricity=("electricity", "sum"),
        water=("water", "sum"),
    ).reset_index()