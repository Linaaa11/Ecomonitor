import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    RESOURCES, DEFAULT_SENSITIVITY,
    SEASONAL_PERIOD_H, SIGMA_WINDOW_H, MIN_WARMUP_H,
    TEST_FRACTION, MIN_ROWS,
)
from data import demo_data, read_csv, aggregate_daily
from analysis import (
    analyze, group_events, aggregate_events, assign_actions,
    detect_zscore, detect_iqr, detect_isolation_forest,
)
from metrics import forecast_metrics
from storage import save_snapshot
from features import build_features


st.set_page_config(
    page_title="ЭкоМонитор",
    page_icon="⚡",
    layout="wide",
)

st.markdown("""
<style>
#MainMenu {visibility: hidden;}
header {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

st.title("⚡ ЭкоМонитор")
st.caption("Мониторинг электроэнергии и воды")

# ─── Инструкция ───
with st.expander("📖 Как пользоваться приложением", expanded=False):
    st.markdown("""
    **Приложение мониторит потребление электроэнергии и воды
    и автоматически находит аномалии — перегрузки, утечки, сбои.**

    ### Режимы (переключаются в сайдбаре слева)

    | Режим | Что показывает |
    |---|---|
    | **Мониторинг** | График, аномалии, метрики, рекомендации |
    | **Признаки** | Таблица инженерных признаков |
    | **Агрегация** | Суточные суммы потребления |
    | **ИИ-модель** | Random Forest / Linear Regression / SARIMA |

    ### Как читать график

    | Элемент | Что означает |
    |---|---|
    | 🔵 **Синяя линия** | Фактическое потребление |
    | 🟠 **Оранжевый пунктир** | Прогноз |
    | 🟡 **Жёлтый коридор** | Допустимый диапазон (прогноз ± порог) |
    | ❌ **Красный крест** | Аномалия |

    ### Приоритеты в рекомендациях

    | Приоритет | Что делать |
    |---|---|
    | 🔴 Критический | Немедленно проверить оборудование |
    | 🟠 Высокий | Проверить в течение смены |
    | 🟡 Средний | Проверить в течение смены |
    | ⚪ Низкий | Зафиксировать и наблюдать |

    ### Методы детекции аномалий

    - **Динамический порог** — по ошибке прогноза (k·σ)
    - **Z-score** — по скользящему окну
    - **IQR** — по квартилям
    - **Isolation Forest** — ML без учителя
    """)

MODELS = [
    ("seasonal", "Потребление сутки назад"),
    ("moving_average", "Среднее за 24 часа"),
    ("median_24", "Медиана за 24 часа"),
    ("exp_smooth", "Экспоненциальное сглаживание"),
]

with st.sidebar:
    if st.button("🔄 Обновить"):
        st.rerun()

    st.header("Режим просмотра")
    view_mode = st.radio(
        "Выберите режим",
        ["Мониторинг", "Признаки", "Агрегация", "ИИ-модель"],
        help="Мониторинг — график и аномалии. Признаки — таблица. "
             "Агрегация — суточные суммы. ИИ-модель — обучение ML.",
    )

    st.header("Источник данных")
    source = st.radio(
        "Выберите источник",
        ["Демонстрационные данные", "Загрузить CSV"],
    )
    upload = None
    if source == "Загрузить CSV":
        upload = st.file_uploader("Почасовая телеметрия", type=["csv"])
        st.caption(
            "Столбцы: timestamp, electricity, water. "
            "Не менее 10 суток."
        )

    st.header("Настройки анализа")
    resource_name = st.selectbox("Ресурс", list(RESOURCES))
    model_name = st.selectbox(
        "Модель прогноза",
        MODELS,
        format_func=lambda x: x[1],
    )
    model_key = model_name[0]

    sensitivity = st.slider(
        "Коэффициент порога, σ", 2.0, 6.0, DEFAULT_SENSITIVITY, 0.5,
    )

    with st.expander("📐 Как считаются метрики", expanded=False):
        st.markdown("**Отклонение и порог**")
        st.latex(r"e_t = y_t - \hat y_t")
        st.latex(r"\sigma_t = \mathrm{std}(e_{t-48},\dots,e_{t-1})")
        st.latex(r"\text{threshold}_t = k \cdot \sigma_t")
        st.latex(r"\text{anomaly}_t = \bigl(|e_t| > \text{threshold}_t\bigr)")

        st.markdown("**Метрики**")
        st.latex(r"\mathrm{MAE} = \frac{1}{N}\sum_t |y_t - \hat y_t|")
        st.latex(r"\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_t (y_t - \hat y_t)^2}")
        st.latex(r"\mathrm{MAPE} = \frac{100\%}{N}\sum_{t:\,y_t\neq0} \frac{|y_t-\hat y_t|}{y_t}")

        st.markdown("**Precision / Recall**")
        st.latex(r"\mathrm{Precision} = \frac{TP}{TP+FP},\quad \mathrm{Recall} = \frac{TP}{TP+FN}")

    with st.expander("ℹ️ Коэффициенты модели", expanded=False):
        st.markdown(f"""
        - **Сезонность**: {SEASONAL_PERIOD_H} ч
        - **Окно σ**: {SIGMA_WINDOW_H} ч
        - **Прогрев**: {MIN_WARMUP_H} ч
        - **Тест**: последние {int((1 - TEST_FRACTION) * 100)}% ряда
        - **k (σ)**: {sensitivity}
        - **Минимум строк CSV**: {MIN_ROWS}
        """)

# ─── Загрузка данных ───
if source == "Загрузить CSV":
    if upload is None:
        st.info("Загрузите CSV слева или выберите демо-данные.")
        st.stop()
    try:
        data = read_csv(upload)
    except Exception as exc:
        st.error(f"Не удалось загрузить данные: {exc}")
        st.stop()
else:
    data = demo_data().copy()
    if view_mode == "Мониторинг":
        st.info(
            "Показаны синтетические данные. "
            "В них специально добавлены перегрузки и утечки."
        )

column, unit = RESOURCES[resource_name]
result = analyze(data, column, sensitivity, model=model_key)
metrics, test = forecast_metrics(result)

# ─── Режим: Признаки ───
if view_mode == "Признаки":
    st.subheader("Инженерные признаки")
    st.caption(
        "Таблица признаков для прогноза и анализа. "
        "Каждая строка — один час."
    )
    features = build_features(data, column)

    with st.expander("📖 Что такое инженерные признаки", expanded=False):
        st.markdown("""
        **Инженерные признаки** — это дополнительные колонки, которые
        рассчитываются из сырых показаний. Модель использует их для прогноза.

        **Зачем они нужны:** сырые показания сами по себе — просто числа.
        Но если добавить «что было час назад», «что было сутки назад»,
        «среднее за 6 часов» — модель начинает видеть закономерности
        и прогнозирует точнее.

        **Как читать названия:**
        """)
        st.markdown("""
        | Признак | Что означает | Зачем нужен |
        |---|---|---|
        | `lag_1` | Потребление час назад | Ближайшая история |
        | `lag_24` | Потребление сутки назад (тот же час) | Суточная сезонность |
        | `lag_168` | Потребление неделю назад (тот же час) | Недельная сезонность |
        | `ma_6` | Среднее за 6 часов | Краткосрочный тренд |
        | `ma_24` | Среднее за 24 часа | Суточный уровень |
        | `ma_168` | Среднее за неделю | Недельный уровень |
        | `std_6` … `std_168` | Стандартное отклонение за окно | Насколько потребление «скачет» |
        | `min_6` … `min_168` | Минимум за окно | Нижняя граница нормы |
        | `max_6` … `max_168` | Максимум за окно | Верхняя граница нормы |
        | `median_6` … `median_168` | Медиана за окно | Устойчива к выбросам |
        | `iqr_6` … `iqr_168` | Межквартильный размах | Разброс «серединных» значений |
        | `cv_6` … `cv_168` | Коэффициент вариации (σ/μ) | Стабильность потребления |
        | `ewma_6` / `ewma_24` / `ewma_168` | Экспоненциально сглаженное среднее | Свежие значения важнее старых |
        | `hour` | Час дня (0–23) | Суточный цикл |
        | `dayofweek` | День недели (0–6) | Рабочий / выходной |
        | `month` | Месяц (1–12) | Годовая сезонность |
        | `forecast` | Прогноз (лаг 24) | Что ожидали |
        | `error` | Ошибка = факт − прогноз | Насколько ошиблись |
        | `z_24` | Z-score отклонения от MA | Насколько факт отклонился от среднего |
        """)

    st.dataframe(
        features.tail(200).round(3),
        hide_index=True, use_container_width=True,
    )
    st.download_button(
        "Скачать признаки (CSV)",
        features.to_csv(index=False).encode("utf-8-sig"),
        file_name="features.csv", mime="text/csv",
    )
    st.stop()

# ─── Режим: Агрегация ───
if view_mode == "Агрегация":
    st.subheader("Суточные суммы потребления")
    daily = aggregate_daily(data)
    st.dataframe(
        daily.round(2), hide_index=True, use_container_width=True,
    )
    st.download_button(
        "Скачать суточные суммы (CSV)",
        daily.to_csv(index=False).encode("utf-8-sig"),
        file_name="daily.csv", mime="text/csv",
    )
    st.stop()

# ─── Режим: ИИ-модель ───
if view_mode == "ИИ-модель":
    from ml_model import train_model, train_sarima

    st.subheader("ИИ-модель прогноза потребления")

    with st.expander("📖 Как читать метрики ИИ-модели", expanded=False):
        st.markdown("**MAE** — средняя абсолютная ошибка")
        st.latex(r"\mathrm{MAE} = \frac{1}{N}\sum_t |y_t - \hat y_t|")
        st.markdown(
            "В среднем модель ошибается на столько единиц на каждый час. "
            "Чем меньше — тем лучше."
        )
        st.markdown("**RMSE** — корень из средней квадратичной ошибки")
        st.latex(r"\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_t (y_t - \hat y_t)^2}")
        st.markdown(
            "Сильнее штрафует большие промахи. Если RMSE >> MAE — "
            "в данных есть аномалии."
        )
        st.markdown("**MAPE** — средняя ошибка в процентах")
        st.latex(r"\mathrm{MAPE} = \frac{100\%}{N}\sum_{t:\,y_t\neq0} \frac{|y_t-\hat y_t|}{y_t}")
        st.markdown("< 10% — отлично, 10–20% — приемлемо, > 30% — слабо.")
        st.markdown("**Train / Test** — разбивка данных")
        st.markdown(
            "Train — на скольких строках модель училась (70%). "
            "Test — на скольких проверяли (30%). Без перемешивания, "
            "иначе модель «подсмотрит» будущее."
        )
        st.markdown("**Важность признаков**")
        st.markdown(
            "Показывает, какие признаки сильнее влияют на прогноз. "
            "Считается только для Random Forest."
        )

    st.markdown("""
    ### Как обучается модель

    **Задача:** прогноз потребления на следующий час.

    **Модели на выбор:**
    - **Random Forest** — ансамбль деревьев на 11 признаках
    - **Линейная регрессия** — простая линейная модель
    - **SARIMA** — сезонная ARIMA с периодом 24 (сутки)

    **Обучение:** 70% — train, 30% — test, без перемешивания.
    """)

    model_choice = st.radio(
        "Алгоритм",
        [("rf", "Random Forest"), ("lr", "Линейная регрессия"),
         ("sarima", "SARIMA")],
        format_func=lambda x: x[1],
        horizontal=True,
    )

    with st.spinner("Обучение модели..."):
        if model_choice[0] == "sarima":
            ml = train_sarima(data, column)
        else:
            ml = train_model(data, column, model_type=model_choice[0])

    st.markdown(f"### Результат обучения: **{ml['name']}**")

    m = ml["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "MAE",
        f"{m['MAE']:.2f} {unit}",
        help="Средняя абсолютная ошибка. В среднем модель ошибается "
             "на столько единиц на каждый час. Чем меньше — тем лучше.",
    )
    c2.metric(
        "RMSE",
        f"{m['RMSE']:.2f} {unit}",
        help="Корень из средней квадратичной ошибки. Сильнее штрафует "
             "большие промахи. Если RMSE >> MAE — в данных есть аномалии.",
    )
    c3.metric(
        "MAPE",
        f"{m['MAPE, %']:.1f} %",
        help="Средняя ошибка в процентах от факта. < 10% — отлично, "
             "10–20% — приемлемо, > 30% — слабо.",
    )
    c4.metric(
        "Train / Test",
        f"{m['train_size']} / {m['test_size']}",
        help="Сколько строк использовалось для обучения (Train) "
             "и для проверки (Test). Обычно 70/30, без перемешивания.",
    )

    st.caption(
        f"Время обучения: {m['train_time_s']} с · "
        f"Время прогноза: {m['predict_time_s']} с"
    )

    st.subheader("Факт vs прогноз на тестовой выборке")
    st.caption(
        "🔵 синяя — реальные показания · 🟢 зелёный пунктир — прогноз модели. "
        "Чем ближе линии, тем точнее модель."
    )

    ts = pd.to_datetime(ml["timestamps"])
    fig_ml = go.Figure()
    fig_ml.add_trace(go.Scatter(
        x=ts, y=ml["y_test"], name="Факт",
        line=dict(color="#38bdf8", width=2),
    ))
    fig_ml.add_trace(go.Scatter(
        x=ts, y=ml["y_pred"], name="Прогноз",
        line=dict(color="#22c55e", dash="dash", width=2),
    ))
    fig_ml.update_layout(
        height=400, yaxis_title=unit,
        hovermode="x unified",
        legend=dict(orientation="h"),
        title=f"Факт vs прогноз ({ml['name']})",
    )
    st.plotly_chart(fig_ml, use_container_width=True)

    if ml["feature_importance"] is not None:
        st.subheader("Важность признаков")
        st.caption(
            "Показывает, какие признаки сильнее влияют на прогноз. "
            "Чем длиннее полоска — тем важнее признак."
        )
        imp = ml["feature_importance"]
        fig_imp = go.Figure(go.Bar(
            x=imp.values, y=imp.index, orientation="h",
            marker_color="#8b5cf6",
        ))
        fig_imp.update_layout(
            height=400,
            xaxis_title="Важность (доля влияния)",
            yaxis_title="Признак",
        )
        st.plotly_chart(fig_imp, use_container_width=True)

        st.markdown("""
        **Что означают названия признаков:**

        | Признак | Что означает |
        |---|---|
        | `lag_1` | Потребление час назад |
        | `lag_24` | Потребление сутки назад |
        | `lag_168` | Потребление неделю назад |
        | `ma_6` / `ma_24` / `ma_168` | Среднее за 6 / 24 / 168 часов |
        | `std_24` | Стандартное отклонение за 24 часа |
        | `median_24` | Медиана за 24 часа |
        | `hour` | Час дня (0–23) |
        | `dayofweek` | День недели (0–6) |
        | `month` | Месяц (1–12) |
        """)
    else:
        st.info(
            "Для этой модели важность признаков не вычисляется. "
            "Выберите Random Forest, чтобы увидеть график."
        )

    st.stop()

# ─── Режим: Мониторинг ───
min_date = data["timestamp"].min().date()
max_date = data["timestamp"].max().date()
default_start = max(min_date, max_date - pd.Timedelta(days=14))

date_range = st.sidebar.date_input(
    "Период на графике",
    value=(default_start, max_date),
    min_value=min_date, max_value=max_date,
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = end_date = date_range

visible = result[
    (result["timestamp"].dt.date >= start_date)
    & (result["timestamp"].dt.date <= end_date)
]
events = visible[visible["anomaly"]]

next_time = data["timestamp"].iloc[-1] + pd.Timedelta(hours=1)
next_forecast = data[column].iloc[-SEASONAL_PERIOD_H]

a, b, c, d = st.columns(4)
a.metric("Последний час", f"{data[column].iloc[-1]:.2f} {unit}")
b.metric("Следующий час", f"{next_forecast:.2f} {unit}")
c.metric("Аномалий на графике", len(events))
d.metric("Загружено показаний", len(data))

st.caption(
    f"Прогноз на {next_time:%d.%m.%Y %H:%M}: "
    "использовано потребление в тот же час предыдущих суток."
)

# ─── График ───
st.subheader("График потребления и аномалий")
st.caption(
    "🔵 факт · 🟠 прогноз · 🟡 допустимый диапазон · ❌ аномалия. "
    "Наведите на точку — увидите подробности."
)

chart = go.Figure()
visible = visible.copy()
visible["event_flag"] = visible["anomaly"].map(
    {True: "аномалия", False: "норма"}
)
custom = visible[["seasonal", "threshold", "error", "event_flag"]].values

chart.add_trace(go.Scatter(
    x=visible["timestamp"],
    y=visible["forecast"] + visible["threshold"],
    mode="lines", line=dict(width=0),
    showlegend=False, hoverinfo="skip",
))
chart.add_trace(go.Scatter(
    x=visible["timestamp"],
    y=visible["forecast"] - visible["threshold"],
    mode="lines", line=dict(width=0),
    fill="tonexty", fillcolor="rgba(245,158,11,0.12)",
    name="Диапазон без срабатывания", hoverinfo="skip",
))
chart.add_trace(go.Scatter(
    x=visible["timestamp"], y=visible["actual"],
    name="Фактическое потребление",
    line=dict(color="#38bdf8", width=2),
    customdata=custom,
    hovertemplate=(
        "<b>%{x|%d.%m.%Y %H:%M}</b><br>"
        "Факт: %{y:.2f}<br>"
        "Прогноз: %{customdata[0]:.2f}<br>"
        "Порог: ±%{customdata[1]:.2f}<br>"
        "Отклонение: %{customdata[2]:+.2f}<br>"
        "Статус: %{customdata[3]}<extra></extra>"
    ),
))
chart.add_trace(go.Scatter(
    x=visible["timestamp"], y=visible["forecast"],
    name="Прогноз", line=dict(color="#f59e0b", dash="dash"),
    customdata=custom,
    hovertemplate=(
        "<b>%{x|%d.%m.%Y %H:%M}</b><br>"
        "Прогноз: %{y:.2f}<br>"
        "Факт: %{customdata[0]:.2f}<extra></extra>"
    ),
))

grouped = group_events(result)
grouped_visible = grouped[
    (pd.to_datetime(grouped["start"]).dt.date >= start_date)
    & (pd.to_datetime(grouped["start"]).dt.date <= end_date)
] if not grouped.empty else grouped

if not grouped_visible.empty:
    peak_rows = []
    for _, ev in grouped_visible.iterrows():
        mask = (
            (result["timestamp"] >= ev["start"])
            & (result["timestamp"] <= ev["end"])
        )
        seg = result[mask]
        if not seg.empty:
            idx = seg["error"].abs().idxmax()
            peak_rows.append(result.loc[idx])

    if peak_rows:
        peaks = pd.DataFrame(peak_rows)
        chart.add_trace(go.Scatter(
            x=peaks["timestamp"], y=peaks["actual"],
            name="Аномалии", mode="markers",
            marker=dict(color="#ef4444", size=16, symbol="x",
                        line=dict(width=3)),
            hovertemplate=(
                "<b>Аномалия</b><br>"
                "Время: %{x|%d.%m.%Y %H:%M}<br>"
                "Факт: %{y:.2f}<extra></extra>"
            ),
        ))

chart.update_layout(
    height=460, yaxis_title=unit,
    hovermode="x unified",
    margin=dict(l=10, r=10, t=20, b=10),
    legend=dict(orientation="h"),
)
st.plotly_chart(chart, use_container_width=True)

# ─── Сравнение прогнозов ───
left, right = st.columns([2, 1])

with left:
    st.subheader("Сравнение прогнозов")
    st.caption(
        "Четыре baseline-модели на последних 30% ряда. "
        "Чем меньше MAE / RMSE / MAPE — тем точнее модель."
    )
    st.dataframe(metrics.round(3), hide_index=True, use_container_width=True)

    with st.expander("📖 Что такое MAE, RMSE, MAPE", expanded=False):
        st.markdown("**MAE** — средняя абсолютная ошибка")
        st.latex(r"\mathrm{MAE} = \frac{1}{N}\sum_t |y_t - \hat y_t|")
        st.markdown(
            "В среднем модель ошибается на столько единиц на каждый час. "
            "Чем меньше — тем лучше."
        )
        st.markdown("**RMSE** — корень из средней квадратичной ошибки")
        st.latex(r"\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_t (y_t - \hat y_t)^2}")
        st.markdown(
            "Сильнее штрафует большие промахи. Если RMSE >> MAE — "
            "в данных есть аномалии."
        )
        st.markdown("**MAPE** — средняя ошибка в процентах")
        st.latex(r"\mathrm{MAPE} = \frac{100\%}{N}\sum_{t:\,y_t\neq0} \frac{|y_t-\hat y_t|}{y_t}")
        st.markdown("< 10% — отлично, 10–20% — приемлемо, > 30% — слабо.")

with right:
    st.subheader("Проверка аномалий")
    if "known_anomaly" in test:
        actual = test["known_anomaly"]
        detected = test["anomaly"]
        true_positive = int((actual & detected).sum())
        precision = (
            true_positive / int(detected.sum())
            if detected.any() else None
        )
        recall = (
            true_positive / int(actual.sum())
            if actual.any() else None
        )
        st.metric(
            "Precision",
            f"{precision:.1%}" if precision is not None else "—",
            help="Доля реальных сбоев среди всех срабатываний детектора. "
                 "Precision = TP / (TP + FP). Чем ближе к 100% — тем меньше "
                 "ложных тревог.",
        )
        st.metric(
            "Recall",
            f"{recall:.1%}" if recall is not None else "—",
            help="Доля найденных сбоев среди всех реальных. "
                 "Recall = TP / (TP + FN). Чем ближе к 100% — тем меньше "
                 "пропущенных сбоев.",
        )
        st.caption(
            "По внедрённым сбоям выбранного ресурса "
            "на том же контрольном периоде."
        )
    else:
        st.caption(
            "В загруженном CSV нет проверенных меток сбоев, "
            "поэтому precision и recall не вычисляются."
        )

# ─── Сравнение методов детекции ───
st.subheader("Сравнение методов детекции аномалий")
st.caption(
    "Четыре независимых метода. Каждый находит разное число аномалий — "
    "сравнение помогает понять, какой метод чувствительнее."
)

z_df = detect_zscore(result)
i_df = detect_iqr(result)
iso_df = detect_isolation_forest(result)

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "Динамический порог",
    int(result["anomaly"].sum()),
    help="Аномалия, если |факт − прогноз| > k · σ ошибок за предыдущие 48 ч. "
         "Главный метод приложения.",
)
m2.metric(
    "Z-score",
    int(z_df["zscore_anomaly"].sum()),
    help="Аномалия, если факт отклонился от скользящего среднего "
         "больше чем на k стандартных отклонений (по умолчанию k = 3).",
)
m3.metric(
    "IQR",
    int(i_df["iqr_anomaly"].sum()),
    help="Аномалия, если факт вышел за пределы Q1 − 1.5·IQR или "
         "Q3 + 1.5·IQR в скользящем окне 24 ч. Устойчив к выбросам.",
)
m4.metric(
    "Isolation Forest",
    int(iso_df["iso_anomaly"].sum()),
    help="ML-метод без учителя. Ищет точки, которые легче всего "
         "«изолировать» от остальных. Не требует меток сбоев.",
)

detection_table = pd.DataFrame({
    "Метод": ["Динамический порог", "Z-score", "IQR", "Isolation Forest"],
    "Аномалий": [
        int(result["anomaly"].sum()),
        int(z_df["zscore_anomaly"].sum()),
        int(i_df["iqr_anomaly"].sum()),
        int(iso_df["iso_anomaly"].sum()),
    ],
})
st.dataframe(detection_table, hide_index=True, use_container_width=True)

# ─── Сводка по периодам ───
st.subheader("Сводка по периодам")
st.caption("Сколько событий-аномалий за каждый день / месяц / год.")
period = st.radio(
    "Агрегация",
    ["День", "Месяц", "Год", "Всё время"],
    horizontal=True,
)
summary = aggregate_events(grouped, period)

if summary.empty:
    st.info("Нет событий для агрегации.")
else:
    st.dataframe(summary.round(2), hide_index=True, use_container_width=True)
    bar = go.Figure(go.Bar(
        x=summary["Период"], y=summary["Событий"],
        text=summary["Событий"], textposition="outside",
        marker_color="#ef4444",
    ))
    bar.update_layout(height=300, yaxis_title="Число событий")
    st.plotly_chart(bar, use_container_width=True)

# ─── Рекомендации сотрудникам ───
st.subheader("Рекомендации сотрудникам")
st.caption(
    "Что делать по каждому событию: приоритет, действие, ответственный."
)

if grouped.empty:
    st.success("Действий не требуется — аномалий не обнаружено.")
else:
    actions = assign_actions(grouped)

    crit = int((actions["приоритет"] == "Критический").sum())
    high = int((actions["приоритет"] == "Высокий").sum())
    med = int((actions["приоритет"] == "Средний").sum())
    low = int((actions["приоритет"] == "Низкий").sum())

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("🔴 Критических", crit,
              help="Превышение порога ≥ 2×. Требуется немедленное вмешательство.")
    a2.metric("🟠 Высоких", high,
              help="Превышение 1.5–2×. Проверить в течение смены.")
    a3.metric("🟡 Средних", med,
              help="Превышение 1.3–1.5×. Проверить в течение смены.")
    a4.metric("⚪ Низких", low,
              help="Превышение < 1.3×. Зафиксировать и наблюдать.")

    if crit > 0:
        st.error(
            f"⚠️ Обнаружено {crit} критических событий — "
            "требуется немедленное вмешательство дежурного инженера."
        )
    elif high > 0:
        st.warning(
            f"Обнаружено {high} событий высокого приоритета — "
            "проверить в течение текущей смены."
        )
    else:
        st.info("Критических событий нет. Плановое наблюдение.")

    st.dataframe(
        actions[[
            "start", "duration_h", "severity",
            "приоритет", "действие", "ответственный",
        ]].rename(columns={
            "start": "Начало",
            "duration_h": "Длительность, ч",
            "severity": "Превышение, ×",
            "приоритет": "Приоритет",
            "действие": "Рекомендуемое действие",
            "ответственный": "Ответственный",
        }).round(2),
        hide_index=True, use_container_width=True,
    )

    st.download_button(
        "📥 Скачать журнал действий (CSV)",
        actions.to_csv(index=False).encode("utf-8-sig"),
        file_name="actions.csv", mime="text/csv",
    )

# ─── Обнаруженные события ───
st.subheader("Обнаруженные события")
st.caption(
    "Каждое событие — один или несколько подряд идущих аномальных часов. "
    "Severity — во сколько раз пиковое отклонение превысило порог."
)
if grouped.empty:
    st.success("За выбранный период срабатываний нет.")
else:
    st.dataframe(
        grouped[[
            "start", "end", "duration_h",
            "peak_actual", "peak_error", "peak_threshold",
            "severity", "описание",
        ]].rename(columns={
            "start": "Начало",
            "end": "Конец",
            "duration_h": "Длительность, ч",
            "peak_actual": "Пиковое значение",
            "peak_error": "Макс. отклонение",
            "peak_threshold": "Порог",
            "severity": "Превышение, ×",
            "описание": "Тип",
        }).round(2),
        hide_index=True, use_container_width=True,
    )

st.caption(
    "Правило: |факт − прогноз| > k × σ ошибок за предыдущие "
    "48 часов. Первые 72 часа нужны для накопления истории. "
    "Смена рабочего режима может вызывать ложные срабатывания."
)

# ─── Скачивание и сохранение ───
download, storage = st.columns(2)

with download:
    st.download_button(
        "Скачать исходный датасет",
        data.to_csv(index=False).encode("utf-8-sig"),
        file_name="telemetry.csv", mime="text/csv",
    )

with storage:
    if st.button("Сохранить текущий анализ в SQLite"):
        try:
            save_snapshot(data, result, metrics, column)
            st.success(
                "Сохранено в ecomonitor_demo.sqlite рядом с app.py"
            )
        except Exception as exc:
            st.error(f"Ошибка сохранения: {exc}")
    st.caption(
        "Сохранение заменяет предыдущий снимок в БД прототипа."
    )