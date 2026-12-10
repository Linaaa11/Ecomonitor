import time

import numpy as np
import pandas as pd

from config import TEST_FRACTION


def forecast_metrics(result):
    test = result.iloc[int(len(result) * TEST_FRACTION):].dropna(
        subset=["moving_average", "seasonal", "median_24",
                "exp_smooth", "threshold"]
    )

    rows = []
    for column, name in [
        ("seasonal", "Потребление сутки назад"),
        ("moving_average", "Среднее за 24 часа"),
        ("median_24", "Медиана за 24 часа"),
        ("exp_smooth", "Экспоненциальное сглаживание"),
    ]:
        t0 = time.perf_counter()
        error = test["actual"] - test[column]
        elapsed = (time.perf_counter() - t0) * 1000

        nonzero = test["actual"] != 0
        mape = (
            (error[nonzero].abs() / test.loc[nonzero, "actual"]).mean() * 100
            if nonzero.any() else np.nan
        )

        rows.append({
            "Модель": name,
            "MAE": error.abs().mean(),
            "RMSE": np.sqrt((error ** 2).mean()),
            "MAPE, %": mape,
            "Время, мс": round(elapsed, 3),
        })

    return pd.DataFrame(rows), test