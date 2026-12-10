import sqlite3

from config import DB_PATH


def save_snapshot(df, result, metrics, resource):
    raw = df.copy()
    raw["timestamp"] = raw["timestamp"].astype(str)

    predictions = result.copy()
    predictions["timestamp"] = predictions["timestamp"].astype(str)
    predictions["resource"] = resource

    with sqlite3.connect(DB_PATH) as conn:
        raw.to_sql(
            "raw_measurements", conn, if_exists="replace", index=False
        )
        predictions.to_sql(
            "analysis", conn, if_exists="replace", index=False
        )
        metrics.assign(resource=resource).to_sql(
            "model_metrics", conn, if_exists="replace", index=False
        )