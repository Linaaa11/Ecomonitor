import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from config import SEASONAL_PERIOD_H, SIGMA_WINDOW_H


def analyze(df, column, sensitivity, model="seasonal"):
    y = df[column].astype(float)

    out = pd.DataFrame({
        "timestamp": df["timestamp"],
        "actual": y,
        "moving_average": y.shift(1).rolling(SEASONAL_PERIOD_H).mean(),
        "seasonal": y.shift(SEASONAL_PERIOD_H),
        "median_24": y.shift(1).rolling(SEASONAL_PERIOD_H).median(),
        "exp_smooth": y.shift(1).ewm(
            span=SEASONAL_PERIOD_H, adjust=False
        ).mean(),
    })

    if model not in out.columns:
        model = "seasonal"
    out["forecast"] = out[model]
    out["error"] = out["actual"] - out["forecast"]

    previous_errors = out["error"].shift(1)
    sigma = previous_errors.rolling(
        SIGMA_WINDOW_H, min_periods=SIGMA_WINDOW_H
    ).std()

    out["threshold"] = sensitivity * sigma
    out["anomaly"] = (
        out["threshold"].notna()
        & (out["error"].abs() > out["threshold"])
    )

    label = column + "_anomaly"
    if label in df:
        out["known_anomaly"] = df[label].astype(bool)

    return out


def detect_zscore(result, window=24, k=3.0):
    """Аномалия по z-score: |y_t - MA_t| / STD_t > k."""
    df = result.copy()
    ma = df["actual"].rolling(window, min_periods=window).mean()
    std = df["actual"].rolling(window, min_periods=window).std()
    z = (df["actual"] - ma) / std.replace(0, np.nan)
    df["zscore_anomaly"] = (z.abs() > k).fillna(False)
    return df


def detect_iqr(result, window=24, k=1.5):
    """Аномалия по IQR: y_t вне [Q1 - k*IQR, Q3 + k*IQR]."""
    df = result.copy()
    q1 = df["actual"].rolling(window, min_periods=window).quantile(0.25)
    q3 = df["actual"].rolling(window, min_periods=window).quantile(0.75)
    iqr = q3 - q1
    low = q1 - k * iqr
    high = q3 + k * iqr
    df["iqr_anomaly"] = (
        (df["actual"] < low) | (df["actual"] > high)
    ).fillna(False)
    return df


def detect_isolation_forest(result, contamination=0.02):
    """Аномалия по Isolation Forest на признаках actual + error."""
    df = result.copy()
    features = df[["actual", "error"]].fillna(0).values
    iso = IsolationForest(contamination=contamination, random_state=42)
    preds = iso.fit_predict(features)
    df["iso_anomaly"] = preds == -1
    return df


def group_events(result):
    """Склеивает подряд идущие аномальные часы в одно событие."""
    df = result.copy().reset_index(drop=True)
    df["is_event"] = df["anomaly"].fillna(False).astype(bool)
    df["group_id"] = (df["is_event"] != df["is_event"].shift()).cumsum()

    events = (
        df[df["is_event"]]
        .groupby("group_id")
        .agg(
            start=("timestamp", "min"),
            end=("timestamp", "max"),
            duration_h=("timestamp", "count"),
            peak_actual=("actual", "max"),
            peak_error=("error", lambda s: s.abs().max()),
            peak_threshold=("threshold", "max"),
        )
        .reset_index(drop=True)
    )

    if events.empty:
        return events

    events["severity"] = events["peak_error"] / events["peak_threshold"]

    def label(row):
        if row["duration_h"] == 1:
            kind = "точечный"
        else:
            kind = f"длится {row['duration_h']} ч"
        if row["severity"] >= 2:
            return f"🔴 Сильный, {kind}"
        if row["severity"] >= 1.3:
            return f"🟠 Средний, {kind}"
        return f"🟡 Слабый, {kind}"

    events["описание"] = events.apply(label, axis=1)
    return events


def aggregate_events(events, period):
    """Сводка событий по дням / месяцам / годам."""
    if events.empty:
        return events

    ev = events.copy()
    ev["start"] = pd.to_datetime(ev["start"])

    if period == "День":
        ev["period"] = ev["start"].dt.to_period("D").astype(str)
    elif period == "Месяц":
        ev["period"] = ev["start"].dt.to_period("M").astype(str)
    elif period == "Год":
        ev["period"] = ev["start"].dt.to_period("Y").astype(str)
    else:
        ev["period"] = "Всё время"

    return (
        ev.groupby("period")
        .agg(
            events_count=("описание", "count"),
            hours_total=("duration_h", "sum"),
            peak_error=("peak_error", "max"),
            mean_severity=("severity", "mean"),
        )
        .reset_index()
        .rename(columns={
            "period": "Период",
            "events_count": "Событий",
            "hours_total": "Часов с аномалией",
            "peak_error": "Макс. отклонение",
            "mean_severity": "Средняя тяжесть, ×",
        })
    )


def assign_actions(events):
    """Аналитический блок: рекомендация сотруднику на каждое событие."""
    if events.empty:
        return events

    ev = events.copy()

    def action(row):
        sev = row["severity"]
        dur = row["duration_h"]
        if sev >= 2 or (sev >= 1.5 and dur >= 4):
            return "🔴 Немедленно проверить оборудование"
        if sev >= 1.3:
            return "🟠 Проверить в течение смены"
        return "🟡 Зафиксировать и наблюдать"

    def priority(row):
        sev = row["severity"]
        if sev >= 2:
            return "Критический"
        if sev >= 1.5:
            return "Высокий"
        if sev >= 1.3:
            return "Средний"
        return "Низкий"

    def responsible(row):
        if row["severity"] >= 1.5:
            return "Дежурный инженер"
        return "Оператор смены"

    ev["действие"] = ev.apply(action, axis=1)
    ev["приоритет"] = ev.apply(priority, axis=1)
    ev["ответственный"] = ev.apply(responsible, axis=1)
    return ev