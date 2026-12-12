"""Aplicacion web interactiva en Streamlit para pronostico climatico ML."""

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from clima_ml.config import (
    CITIES,
    CLF_MODEL_PATH,
    DATASET_ML_PATH,
    FROST_THRESHOLD_C,
    HEAT_THRESHOLD_C,
    HEAVY_RAIN_MM,
    METRICS_PATH,
    REG_MODEL_PATH,
)
from clima_ml.extract import OpenMeteoError
from clima_ml.predict import predict_next_day

st.set_page_config(
    page_title="Pronóstico Climático ML — Chile (Open-Meteo)",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_prediction(city: str, threshold: float) -> dict[str, Any]:
    return predict_next_day(city=city, threshold=threshold)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_metrics(metrics_path_str: str) -> dict[str, Any] | None:
    path = Path(metrics_path_str)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(ttl=300, show_spinner=False)
def _cached_city_history(dataset_path_str: str, city: str) -> pd.DataFrame:
    path = Path(dataset_path_str)
    if not path.is_file():
        return pd.DataFrame(
            columns=["date", "temp_max", "temp_min", "precipitation_sum"]
        )
    df = pd.read_csv(
        path,
        usecols=["city", "date", "temp_max", "temp_min", "precipitation_sum"],
        encoding="utf-8",
    )
    return (
        df.loc[df["city"] == city].sort_values("date").tail(45).reset_index(drop=True)
    )


def _combine_last_30_days(
    history_df: pd.DataFrame,
    recent_series: list[dict[str, Any]],
) -> pd.DataFrame:
    recent_df = pd.DataFrame(recent_series)
    frames = [f for f in (history_df, recent_df) if not f.empty]
    if not frames:
        return pd.DataFrame(
            columns=["date", "temp_max", "temp_min", "precipitation_sum"]
        )

    combined = pd.concat(
        [f[["date", "temp_max", "temp_min", "precipitation_sum"]] for f in frames],
        ignore_index=True,
    )
    combined = (
        combined.drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .tail(30)
        .reset_index(drop=True)
    )
    return combined


def _build_forecast_figure(
    series_df: pd.DataFrame,
    prediction: dict[str, Any],
) -> Figure:
    """Construye el grafico de evolucion de 30 dias mas prediccion de manana."""
    fig = Figure(figsize=(10.5, 4.6))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    dates = pd.to_datetime(series_df["date"])
    target_dt = pd.to_datetime(prediction["target_date"])
    pred_temp = float(prediction["predicted_temp_max_c"])

    ax.plot(
        dates,
        series_df["temp_max"],
        color="#dc2626",
        linewidth=2.2,
        marker="o",
        markersize=4,
        label="Temp. máxima observada (°C)",
    )
    ax.plot(
        dates,
        series_df["temp_min"],
        color="#2563eb",
        linewidth=1.8,
        linestyle="--",
        alpha=0.85,
        label="Temp. mínima observada (°C)",
    )
    ax.fill_between(
        dates,
        series_df["temp_min"],
        series_df["temp_max"],
        color="#93c5fd",
        alpha=0.2,
    )

    if not dates.empty:
        ax.plot(
            [dates.iloc[-1], target_dt],
            [series_df["temp_max"].iloc[-1], pred_temp],
            color="#f59e0b",
            linestyle=":",
            linewidth=2.0,
        )

    ax.scatter(
        [target_dt],
        [pred_temp],
        color="#f59e0b",
        edgecolors="#78350f",
        s=150,
        marker="*",
        zorder=5,
        label=f"Predicción mañana ({prediction['target_date']}): {pred_temp:.1f} °C",
    )

    max_visible = max(float(series_df["temp_max"].max()), pred_temp)
    min_visible = float(series_df["temp_min"].min())
    if max_visible >= HEAT_THRESHOLD_C - 5.0:
        ax.axhline(
            HEAT_THRESHOLD_C,
            color="#b91c1c",
            linestyle="-.",
            alpha=0.55,
            label=f"Umbral ola de calor ({HEAT_THRESHOLD_C:.0f} °C)",
        )
    if min_visible <= FROST_THRESHOLD_C + 5.0:
        ax.axhline(
            FROST_THRESHOLD_C,
            color="#0284c7",
            linestyle="-.",
            alpha=0.55,
            label=f"Umbral helada ({FROST_THRESHOLD_C:.0f} °C)",
        )

    ax.set_title(
        f"Evolución últimos 30 días y pronóstico D+1 — {prediction['city_display_name']}"
    )
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Temperatura (°C)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.tick_params(axis="x", rotation=35)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    return fig


def _render_alert_banner(alert_level: str, prob: float, threshold: float) -> None:
    if alert_level == "Alerta":
        st.error(
            f"**Estado: ALERTA** — La probabilidad estimada de evento extremo "
            f"({prob:.1%}) iguala o supera el umbral configurado ({threshold:.0%})."
        )
    elif alert_level == "Precaución":
        st.warning(
            f"**Estado: PRECAUCIÓN** — Probabilidad moderada ({prob:.1%}), "
            f"cercana al umbral configurado ({threshold:.0%})."
        )
    else:
        st.success(
            f"**Estado: NORMAL** — Probabilidad baja de evento climático extremo "
            f"({prob:.1%} frente a umbral de {threshold:.0%})."
        )


def _render_metrics_section(metrics: dict[str, Any] | None) -> None:
    st.subheader("Evaluación y transparencia del modelo")
    if metrics is None:
        st.info("No se encontró `models/metrics.json`.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Filas dataset ML", f"{metrics['dataset_rows']:,}")
    m2.metric(
        "Train (cronológico)",
        f"{metrics['train_rows']:,}",
        help=f"{metrics['train_date_range'][0]} a {metrics['train_date_range'][1]}",
    )
    m3.metric(
        "Test (futuro)",
        f"{metrics['test_rows']:,}",
        help=f"{metrics['test_date_range'][0]} a {metrics['test_date_range'][1]}",
    )
    m4.metric(
        "Tasa eventos extremos (test)",
        f"{metrics['extreme_rate_test']:.1%}",
    )

    st.caption(
        f"Entrenado (UTC): `{metrics['trained_at_utc']}` · "
        f"Train: `{metrics['train_date_range'][0]}` a `{metrics['train_date_range'][1]}` · "
        f"Test: `{metrics['test_date_range'][0]}` a `{metrics['test_date_range'][1]}`"
    )

    reg = metrics["regression"]
    reg_rows = [
        {
            "Modelo": "Baseline (persistencia)",
            "MAE (°C)": reg["baseline_persistence"]["mae"],
            "RMSE (°C)": reg["baseline_persistence"]["rmse"],
            "Ganador": "",
        }
    ]
    for name, vals in reg["models"].items():
        reg_rows.append(
            {
                "Modelo": name,
                "MAE (°C)": vals["mae"],
                "RMSE (°C)": vals["rmse"],
                "Ganador": "Seleccionado" if name == reg["winner"] else "",
            }
        )
    st.markdown("**Regresión — Temperatura máxima D+1**")
    st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)

    clf = metrics["classification"]
    clf_rows = [
        {
            "Modelo": "Baseline (persistencia)",
            "F1": clf["baseline_persistence"]["f1"],
            "Precision": clf["baseline_persistence"]["precision"],
            "Recall": clf["baseline_persistence"]["recall"],
            "ROC-AUC": clf["baseline_persistence"]["roc_auc"],
            "Ganador": "",
        }
    ]
    for name, vals in clf["models"].items():
        clf_rows.append(
            {
                "Modelo": name,
                "F1": vals["f1"],
                "Precision": vals["precision"],
                "Recall": vals["recall"],
                "ROC-AUC": vals["roc_auc"],
                "Ganador": "Seleccionado" if name == clf["winner"] else "",
            }
        )
    st.markdown("**Clasificación — Evento extremo D+1**")
    st.dataframe(pd.DataFrame(clf_rows), width="stretch", hide_index=True)

    rules = metrics["extreme_rules"]
    st.markdown(
        "**Reglas de evento climático extremo (día D+1):** se etiqueta como `1` si se cumple "
        f"al menos una condición: **ola de calor** (`temp_max >= {rules['heat_threshold_c']:.0f} °C`), "
        f"**helada** (`temp_min <= {rules['frost_threshold_c']:.0f} °C`) o "
        f"**lluvia fuerte** (`precipitation_sum >= {rules['heavy_rain_mm']:.0f} mm`)."
    )


def render_app() -> None:
    """Renderiza la interfaz principal de Streamlit."""
    st.title("Pronóstico Climático ML — Ciudades de Chile")
    st.caption(
        "Predicción de temperatura máxima (D+1) y probabilidad de evento climático extremo "
        "con modelos entrenados sobre datos históricos de Open-Meteo."
    )

    if not REG_MODEL_PATH.is_file() or not CLF_MODEL_PATH.is_file():
        st.warning(
            "Todavía no existen modelos entrenados en `models/`. Ejecuta estos pasos "
            "en tu terminal antes de usar la aplicación:"
        )
        st.code(
            "python -m clima_ml.extract\n"
            "python -m clima_ml.features\n"
            "python -m clima_ml.train",
            language="powershell",
        )
        return

    st.sidebar.header("Configuración de consulta")
    city_key = st.sidebar.selectbox(
        "Ciudad de Chile",
        options=list(CITIES),
        index=list(CITIES).index("santiago"),
        format_func=lambda key: (
            f"{CITIES[key].display_name} ({CITIES[key].climate_label})"
        ),
    )
    threshold = st.sidebar.slider(
        "Umbral de probabilidad de alerta",
        min_value=0.30,
        max_value=0.80,
        value=0.50,
        step=0.05,
        help="Si la probabilidad predicha iguala o supera este valor, se activa Alerta.",
    )
    if st.sidebar.button(
        "Actualizar predicción en vivo", type="primary", width="stretch"
    ):
        _cached_prediction.clear()
        st.rerun()

    st.sidebar.divider()
    st.sidebar.markdown(
        f"**Reglas activas de extremo:**\n"
        f"- Ola de calor: `>= {HEAT_THRESHOLD_C:.0f} °C`\n"
        f"- Helada: `<= {FROST_THRESHOLD_C:.0f} °C`\n"
        f"- Lluvia fuerte: `>= {HEAVY_RAIN_MM:.0f} mm`"
    )

    try:
        with st.spinner(
            f"Consultando últimos días de {CITIES[city_key].display_name} en Open-Meteo..."
        ):
            prediction = _cached_prediction(city_key, threshold)
    except (OpenMeteoError, FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"No se pudo obtener la predicción en vivo: {exc}")
        return

    tab_pred, tab_eval = st.tabs(
        ["Predicción para mañana (D+1)", "Evaluación del modelo"]
    )

    with tab_pred:
        obs = prediction["latest_observed"]
        delta_temp = prediction["predicted_temp_max_c"] - obs["temp_max"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            f"Temp. máxima estimada ({prediction['target_date']})",
            f"{prediction['predicted_temp_max_c']:.1f} °C",
            delta=f"{delta_temp:+.1f} °C vs {prediction['reference_date']}",
        )
        c2.metric(
            "Probabilidad de evento extremo",
            f"{prediction['extreme_probability']:.1%}",
        )
        c3.metric("Estado de alerta", prediction["alert_level"])
        c4.metric(
            f"Último observado ({prediction['reference_date']})",
            f"{obs['temp_max']:.1f} / {obs['temp_min']:.1f} °C",
            help=f"Precipitación: {obs['precipitation_sum']} mm · Viento máx.: {obs['wind_speed_max']} km/h",
        )

        _render_alert_banner(
            prediction["alert_level"],
            prediction["extreme_probability"],
            prediction["alert_threshold"],
        )

        history_df = _cached_city_history(str(DATASET_ML_PATH), city_key)
        series_30d = _combine_last_30_days(history_df, prediction["recent_series"])
        fig = _build_forecast_figure(series_30d, prediction)
        st.pyplot(fig, width="stretch")

        with st.expander("Ver serie reciente utilizada para inferencia"):
            st.dataframe(
                pd.DataFrame(prediction["recent_series"]).sort_values(
                    "date", ascending=False
                ),
                width="stretch",
                hide_index=True,
            )

    with tab_eval:
        metrics = _cached_metrics(str(METRICS_PATH))
        _render_metrics_section(metrics)


if __name__ == "__main__":
    render_app()
