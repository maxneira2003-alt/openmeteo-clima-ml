"""Centro Meteorologico Inteligente y Laboratorio ML en Streamlit (Open-Meteo)."""

import html
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from clima_ml.config import (
    CITIES,
    CLF_MODEL_PATH,
    DATASET_ML_PATH,
    DIAGNOSTICS_PATH,
    FROST_THRESHOLD_C,
    HEAT_THRESHOLD_C,
    HEAVY_RAIN_MM,
    METRICS_PATH,
    REG_MODEL_PATH,
)
from clima_ml.extract import OpenMeteoError
from clima_ml.predict import (
    get_recommended_threshold,
    predict_next_day,
    simulate_what_if,
)
from clima_ml.ui_charts import (
    SECONDARY_METEO_OPTIONS,
    build_calibration_chart,
    build_chile_stations_map,
    build_chronological_split_chart,
    build_confusion_matrix_figure,
    build_feature_importance_chart,
    build_hazard_breakdown_chart,
    build_iterations_evolution_chart,
    build_quantile_band_sample_chart,
    build_reg_actual_vs_pred_chart,
    build_reg_residuals_by_city_chart,
    build_risk_gauge,
    build_roc_pr_curves_chart,
    build_synoptic_meteogram,
)

st.set_page_config(
    page_title="ClimaLab Chile — Pronóstico MOS & Motor ML",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CUSTOM_CSS = """
<style>
  .stApp {
    background: linear-gradient(180deg, #EAF2FB 0%, #F5F8FC 260px, #F3F7FC 100%);
  }
  .meteo-hero {
    border-radius: 16px;
    padding: 24px 28px;
    color: #FFFFFF;
    margin-bottom: 18px;
    box-shadow: 0 10px 28px rgba(2, 132, 199, 0.16);
  }
  .meteo-hero-normal {
    background: linear-gradient(125deg, #0C4A6E 0%, #0284C7 55%, #38BDF8 100%);
  }
  .meteo-hero-caution {
    background: linear-gradient(125deg, #78350F 0%, #D97706 58%, #FBBF24 100%);
  }
  .meteo-hero-alert {
    background: linear-gradient(125deg, #7F1D1D 0%, #DC2626 58%, #F87171 100%);
  }
  .hero-grid {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 18px;
  }
  .hero-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.22);
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.03em;
    margin-bottom: 8px;
  }
  .hero-city {
    font-size: 30px;
    font-weight: 800;
    line-height: 1.15;
    margin: 0;
  }
  .hero-sub {
    font-size: 14px;
    opacity: 0.92;
    margin-top: 6px;
  }
  .hero-temp-box {
    text-align: right;
    background: rgba(15, 23, 42, 0.22);
    border: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 14px;
    padding: 14px 22px;
    min-width: 240px;
  }
  .hero-temp-main {
    font-size: 44px;
    font-weight: 800;
    line-height: 1.05;
  }
  .hero-temp-band {
    font-size: 13px;
    opacity: 0.95;
    margin-top: 4px;
  }
  .obs-card {
    background: #FFFFFF;
    border: 1px solid #DCE7F5;
    border-radius: 12px;
    padding: 12px 14px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
  }
  .obs-label {
    font-size: 12px;
    color: #475569;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  .obs-val {
    font-size: 21px;
    font-weight: 700;
    color: #0F172A;
    margin-top: 2px;
  }
  .obs-sub {
    font-size: 12px;
    color: #64748B;
  }
  .section-pill {
    display: inline-block;
    background: #E0F2FE;
    color: #0369A1;
    font-size: 12px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 6px;
  }
</style>
"""


@st.cache_data(ttl=900, show_spinner=False)
def _cached_prediction(city: str, threshold: float) -> dict[str, Any]:
    return predict_next_day(city=city, threshold=threshold)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_all_stations(threshold: float) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for city_key in CITIES:
        try:
            results.append(predict_next_day(city=city_key, threshold=threshold))
        except (OpenMeteoError, FileNotFoundError, ValueError, OSError):
            continue
    return results


@st.cache_data(ttl=300, show_spinner=False)
def _cached_json(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(ttl=300, show_spinner=False)
def _cached_city_history(dataset_path_str: str, city: str) -> pd.DataFrame:
    path = Path(dataset_path_str)
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path, encoding="utf-8")
    keep_cols = [
        col
        for col in [
            "date",
            "temp_max",
            "temp_min",
            "precipitation_sum",
            "wind_speed_max",
            "wind_gusts_max",
            "surface_pressure_hpa",
            "humidity_mean",
            "solar_radiation_mj",
            "cloud_cover_pct",
        ]
        if col in df.columns
    ]
    return (
        df.loc[df["city"] == city, keep_cols]
        .sort_values("date")
        .tail(75)
        .reset_index(drop=True)
    )


def _merge_history_and_recent(
    history_df: pd.DataFrame,
    recent_series: list[dict[str, Any]],
    window_days: int,
) -> pd.DataFrame:
    recent_df = pd.DataFrame(recent_series)
    frames = [f for f in (history_df, recent_df) if not f.empty]
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True, sort=False)
    return (
        combined.drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .tail(window_days)
        .reset_index(drop=True)
    )


def _fmt_obs(value: object, suffix: str = "") -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.1f}{suffix}"


def _render_hero_banner(prediction: dict[str, Any]) -> None:
    level = prediction["alert_level"]
    hero_cls = "meteo-hero-normal"
    if level == "Alerta":
        hero_cls = "meteo-hero-alert"
    elif level == "Precaución":
        hero_cls = "meteo-hero-caution"

    hazard_labels = {
        "heat": "Ola de calor",
        "frost": "Helada",
        "rain": "Lluvia fuerte",
    }
    dom_hazard = hazard_labels.get(prediction.get("dominant_hazard", ""), "Sin amenaza")
    obs = prediction["latest_observed"]
    delta_t = prediction["predicted_temp_max_c"] - float(obs["temp_max"])

    st.markdown(
        f"""
        <div class="meteo-hero {hero_cls}">
          <div class="hero-grid">
            <div>
              <span class="hero-badge">
                ESTACIÓN {html.escape(prediction["city_display_name"].upper())} · {html.escape(prediction["climate_label"].upper())} · {prediction["elevation_m"]:.0f} m s.n.m.
              </span>
              <h1 class="hero-city">Pronóstico D+1 — {html.escape(prediction["target_date"])}</h1>
              <div class="hero-sub">
                Referencia observada: <strong>{html.escape(prediction["reference_date"])}</strong> ·
                Estado operativo: <strong>{html.escape(level.upper())}</strong> ({prediction["extreme_probability"]:.1%}) ·
                Factor dominante: <strong>{html.escape(dom_hazard)}</strong>
              </div>
            </div>
            <div class="hero-temp-box">
              <div style="font-size:12px;text-transform:uppercase;letter-spacing:0.05em;opacity:0.9">
                Temp. máxima estimada mañana
              </div>
              <div class="hero-temp-main">{prediction["predicted_temp_max_c"]:.1f} °C</div>
              <div class="hero-temp-band">
                Banda 80% CQR: <strong>{prediction["predicted_temp_p10_c"]:.1f} °C – {prediction["predicted_temp_p90_c"]:.1f} °C</strong><br/>
                Variación vs hoy: <strong>{delta_t:+.1f} °C</strong> (amplitud ±{prediction["uncertainty_spread_c"] / 2:.1f} °C)
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_observed_cards(obs: dict[str, Any], ref_date: str) -> None:
    cards = [
        (
            "Temp. observada",
            f"{_fmt_obs(obs.get('temp_max'), '°')} / {_fmt_obs(obs.get('temp_min'), '°')}",
            f"Máx / Mín ({ref_date})",
        ),
        (
            "Presión superficial",
            _fmt_obs(obs.get("surface_pressure_hpa"), " hPa"),
            "Nivel estación (sinóptica)",
        ),
        (
            "Humedad / Rocío",
            f"{_fmt_obs(obs.get('humidity_mean'), '%')} · {_fmt_obs(obs.get('dew_point_mean'), '°')}",
            "Humedad media y punto rocío",
        ),
        (
            "Radiación y nubes",
            f"{_fmt_obs(obs.get('solar_radiation_mj'), ' MJ/m²')}",
            f"Nubosidad media: {_fmt_obs(obs.get('cloud_cover_pct'), '%')}",
        ),
        (
            "Lluvia y ráfagas",
            f"{_fmt_obs(obs.get('precipitation_sum'), ' mm')}",
            f"Ráfagas máx.: {_fmt_obs(obs.get('wind_gusts_max'), ' km/h')}",
        ),
    ]
    cols = st.columns(len(cards))
    for col, (label, val, sub) in zip(cols, cards, strict=True):
        col.markdown(
            f"<div class='obs-card'>"
            f"<div class='obs-label'>{html.escape(label)}</div>"
            f"<div class='obs-val'>{html.escape(val)}</div>"
            f"<div class='obs-sub'>{html.escape(sub)}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_weather_tab(
    city_key: str,
    threshold: float,
    prediction: dict[str, Any],
) -> None:
    """Vista 1: Todo lo relacionado con resultados climaticos y escenarios."""
    _render_hero_banner(prediction)
    _render_observed_cards(prediction["latest_observed"], prediction["reference_date"])
    st.write("")

    col_risk, col_map = st.columns([1.0, 1.25], gap="large")
    with col_risk:
        st.markdown(
            "<span class='section-pill'>ANÁLISIS DE RIESGO</span>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            build_risk_gauge(
                prediction["extreme_probability"],
                threshold,
                prediction["alert_level"],
            ),
            width="stretch",
        )
        st.plotly_chart(
            build_hazard_breakdown_chart(prediction["hazard_probabilities"]),
            width="stretch",
        )

    with col_map:
        st.markdown(
            "<span class='section-pill'>PANORAMA NACIONAL EN VIVO</span>",
            unsafe_allow_html=True,
        )
        all_stations = _cached_all_stations(threshold)
        st.plotly_chart(build_chile_stations_map(all_stations), width="stretch")

    if all_stations:
        comp_rows = [
            {
                "Estación": p["city_display_name"],
                "Clima": p["climate_label"],
                "Hoy máx (°C)": p["latest_observed"]["temp_max"],
                "Mañana P50 (°C)": p["predicted_temp_max_c"],
                "Banda P10–P90 (°C)": f"{p['predicted_temp_p10_c']:.1f} – {p['predicted_temp_p90_c']:.1f}",
                "Prob. extremo": f"{p['extreme_probability']:.1%}",
                "Estado": p["alert_level"],
            }
            for p in all_stations
        ]
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    st.divider()
    st.markdown(
        "<span class='section-pill'>METEOGRAMA SINÓPTICO MULTIVARIABLE</span>",
        unsafe_allow_html=True,
    )
    m_ctrl1, m_ctrl2 = st.columns([1.0, 1.5])
    window_days = m_ctrl1.radio(
        "Ventana histórica del meteograma",
        options=[14, 30, 60],
        index=1,
        format_func=lambda d: f"Últimos {d} días",
        horizontal=True,
    )
    secondary_var = m_ctrl2.selectbox(
        "Variable atmosférica secundaria (panel inferior)",
        options=list(SECONDARY_METEO_OPTIONS),
        format_func=lambda k: SECONDARY_METEO_OPTIONS[k][0],
        index=0,
    )

    history_df = _cached_city_history(str(DATASET_ML_PATH), city_key)
    series_df = _merge_history_and_recent(
        history_df,
        prediction["recent_series"],
        window_days=window_days,
    )
    st.plotly_chart(
        build_synoptic_meteogram(series_df, prediction, secondary_var=secondary_var),
        width="stretch",
    )

    st.divider()
    st.markdown(
        "<span class='section-pill'>SIMULADOR INTERACTIVO DE SENSIBILIDAD (WHAT-IF)</span>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "Ajustá las condiciones atmosféricas de **hoy** para explorar cómo responde "
        "el motor MOS ante un frente frío, caída de presión o ingreso de aire cálido:"
    )
    obs = prediction["latest_observed"]
    s1, s2, s3, s4 = st.columns(4)
    delta_temp = s1.slider("Δ Temp. máxima hoy (°C)", -8.0, 8.0, 0.0, step=0.5)
    delta_press = s2.slider("Δ Presión hoy (hPa)", -25.0, 25.0, 0.0, step=1.0)
    default_rain = float(obs.get("precipitation_sum") or 0.0)
    sim_rain = s3.slider(
        "Lluvia hoy (mm)",
        0.0,
        50.0,
        min(50.0, round(default_rain, 1)),
        step=1.0,
    )
    default_cloud = float(obs.get("cloud_cover_pct") or 50.0)
    sim_cloud = s4.slider(
        "Nubosidad hoy (%)",
        0.0,
        100.0,
        min(100.0, round(default_cloud, 0)),
        step=5.0,
    )

    sim_pred = simulate_what_if(
        city=city_key,
        recent_series=prediction["recent_series"],
        delta_temp_max=delta_temp,
        delta_pressure_hpa=delta_press,
        precip_today_mm=sim_rain,
        cloud_cover_today_pct=sim_cloud,
        threshold=threshold,
    )
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric(
        "Temp. D+1 simulada",
        f"{sim_pred['predicted_temp_max_c']:.1f} °C",
        delta=f"{sim_pred['predicted_temp_max_c'] - prediction['predicted_temp_max_c']:+.2f} °C vs base",
    )
    sc2.metric(
        "Banda P10–P90 simulada",
        f"{sim_pred['predicted_temp_p10_c']:.1f} – {sim_pred['predicted_temp_p90_c']:.1f} °C",
    )
    sc3.metric(
        "Prob. extremo simulada",
        f"{sim_pred['extreme_probability']:.1%}",
        delta=f"{(sim_pred['extreme_probability'] - prediction['extreme_probability']) * 100:+.1f} pp",
    )
    sc4.metric("Estado simulado", sim_pred["alert_level"])


def _render_ml_engine_tab(
    metrics: dict[str, Any] | None,
    diagnostics: dict[str, Any] | None,
) -> None:
    """Vista 2: Todo el motor ML, iteraciones, explicabilidad y diagnostico."""
    if metrics is None or diagnostics is None:
        st.info(
            "No se encontraron `models/metrics.json` y `models/diagnostics.json`. "
            "Ejecuta `python -m clima_ml.train`."
        )
        return

    reg = metrics["regression"]
    clf = metrics["classification"]
    reg_w = reg["winner"]
    clf_w = clf["winner"]
    reg_win_m = reg["models"][reg_w]
    clf_win_m = clf["models"][clf_w]

    st.markdown(
        "<span class='section-pill'>RESUMEN DEL MOTOR MOS</span>",
        unsafe_allow_html=True,
    )
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Variables físicas", f"{metrics['feature_count']}")
    k2.metric(
        f"RMSE ({reg_w})",
        f"{reg_win_m['rmse']:.2f} °C",
        delta=f"{reg_win_m['rmse'] - reg['baseline_persistence']['rmse']:+.2f} vs baseline",
        delta_color="inverse",
    )
    k3.metric(
        "Cobertura P10–P90",
        f"{reg['interval_80_coverage']:.1%}",
        delta=f"Ancho {reg['interval_80_avg_width_c']:.1f} °C",
        delta_color="off",
    )
    k4.metric(
        "ROC-AUC (Test)",
        f"{clf_win_m['roc_auc']:.4f}",
        delta=f"{(clf_win_m['roc_auc'] or 0) - (clf['baseline_persistence']['roc_auc'] or 0):+.4f} vs base",
    )
    k5.metric(
        "F1 / Brier",
        f"{clf_win_m['f1']:.3f}",
        delta=f"Brier {clf_win_m['brier']:.4f} · umb. {clf['recommended_threshold']:.0%}",
        delta_color="off",
    )

    st.divider()
    st.markdown(
        "<span class='section-pill'>HISTORIAL DE ITERACIONES Y AJUSTES DEL MODELO</span>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        build_iterations_evolution_chart(
            metrics["iterations"],
            reg["baseline_persistence"],
            clf["baseline_persistence"],
        ),
        width="stretch",
    )

    iter_rows = [
        {
            "Iteración": it["name"],
            "Features": it["feature_count"],
            "MAE (°C)": it["regression"]["mae"],
            "RMSE (°C)": it["regression"]["rmse"],
            "R²": it["regression"]["r2"],
            "F1": it["classification"]["f1"],
            "ROC-AUC": it["classification"]["roc_auc"],
            "PR-AUC": it["classification"]["pr_auc"],
            "Brier": it["classification"]["brier"],
            "Ajuste aplicado": it["description"],
        }
        for it in metrics["iterations"]
    ]
    st.dataframe(pd.DataFrame(iter_rows), width="stretch", hide_index=True)

    st.divider()
    st.markdown(
        "<span class='section-pill'>VALIDACIÓN CRONOLÓGICA Y BENCHMARK DE CANDIDATOS</span>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        build_chronological_split_chart(metrics, diagnostics["city_extreme_rates"]),
        width="stretch",
    )

    t_col1, t_col2 = st.columns(2)
    with t_col1:
        reg_rows = [
            {
                "Modelo": "Baseline (persistencia)",
                "MAE": reg["baseline_persistence"]["mae"],
                "RMSE": reg["baseline_persistence"]["rmse"],
                "R²": reg["baseline_persistence"]["r2"],
                "Estado": "Referencia",
            }
        ]
        for name, vals in reg["models"].items():
            reg_rows.append(
                {
                    "Modelo": name,
                    "MAE": vals["mae"],
                    "RMSE": vals["rmse"],
                    "R²": vals["r2"],
                    "Estado": "Ganador" if name == reg_w else "Candidato",
                }
            )
        st.markdown("**Benchmark de Regresión (Holdout Test)**")
        st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)

    with t_col2:
        clf_rows = [
            {
                "Modelo": "Baseline (persistencia)",
                "F1": clf["baseline_persistence"]["f1"],
                "Precision": clf["baseline_persistence"]["precision"],
                "Recall": clf["baseline_persistence"]["recall"],
                "ROC-AUC": clf["baseline_persistence"]["roc_auc"],
                "PR-AUC": clf["baseline_persistence"]["pr_auc"],
                "Brier": clf["baseline_persistence"]["brier"],
                "Estado": "Referencia",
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
                    "PR-AUC": vals["pr_auc"],
                    "Brier": vals["brier"],
                    "Estado": "Ganador" if name == clf_w else "Candidato",
                }
            )
        st.markdown("**Benchmark de Clasificación (Holdout Test)**")
        st.dataframe(pd.DataFrame(clf_rows), width="stretch", hide_index=True)

    st.divider()
    st.markdown(
        "<span class='section-pill'>EXPLICABILIDAD — IMPORTANCIA DE VARIABLES (PERMUTATION IMPORTANCE)</span>",
        unsafe_allow_html=True,
    )
    imp_mode = st.radio(
        "Seleccionar modelo a inspeccionar",
        options=["regression", "classification"],
        format_func=lambda k: (
            "Modelo de Regresión (Temp. máxima D+1)"
            if k == "regression"
            else "Modelo de Clasificación (Evento extremo D+1)"
        ),
        horizontal=True,
    )
    imp_rows = diagnostics[imp_mode]["feature_importance"]
    st.plotly_chart(
        build_feature_importance_chart(
            imp_rows,
            title="Top 12 predictores atmosféricos más influyentes sobre Test",
        ),
        width="stretch",
    )

    st.divider()
    st.markdown(
        "<span class='section-pill'>DIAGNÓSTICO DE REGRESIÓN E INTERVALOS CQR</span>",
        unsafe_allow_html=True,
    )
    reg_points = diagnostics["regression"]["test_points"]
    r_col1, r_col2 = st.columns(2)
    with r_col1:
        st.plotly_chart(build_reg_actual_vs_pred_chart(reg_points), width="stretch")
    with r_col2:
        st.plotly_chart(build_reg_residuals_by_city_chart(reg_points), width="stretch")

    band_city = st.selectbox(
        "Inspeccionar cobertura de banda P10–P90 en Test por ciudad",
        options=list(CITIES),
        index=list(CITIES).index("santiago"),
        format_func=lambda k: CITIES[k].display_name,
    )
    st.plotly_chart(
        build_quantile_band_sample_chart(reg_points, band_city),
        width="stretch",
    )

    st.divider()
    st.markdown(
        "<span class='section-pill'>DIAGNÓSTICO DE CLASIFICACIÓN, CALIBRACIÓN Y SIMULADOR DE UMBRAL</span>",
        unsafe_allow_html=True,
    )
    clf_diag = diagnostics["classification"]
    st.plotly_chart(
        build_roc_pr_curves_chart(
            clf_diag["roc_curve"],
            clf_diag["pr_curve"],
            clf_win_m,
            clf["baseline_persistence"],
        ),
        width="stretch",
    )

    cal_col, cm_col = st.columns(2)
    with cal_col:
        st.plotly_chart(
            build_calibration_chart(clf_diag["calibration_curve"]),
            width="stretch",
        )
    with cm_col:
        test_thresh = st.slider(
            "Probar umbral de decisión sobre Holdout Test",
            min_value=0.10,
            max_value=0.85,
            value=float(clf["recommended_threshold"]),
            step=0.02,
            help="Recalcula en vivo la matriz de confusión, F1, Precision y Recall sobre Test.",
        )
        cm_fig, cm_stats = build_confusion_matrix_figure(
            clf_diag["test_points"],
            threshold=test_thresh,
        )
        st.plotly_chart(cm_fig, width="stretch")
        if cm_stats:
            st.caption(
                f"**F1:** `{cm_stats['f1']:.3f}` · "
                f"**Precision:** `{cm_stats['precision']:.3f}` · "
                f"**Recall:** `{cm_stats['recall']:.3f}` · "
                f"**Tasa falsas alarmas (FPR):** `{cm_stats['fpr']:.1%}`"
            )

    rules = metrics["extreme_rules"]
    st.info(
        f"**Definición operativa de evento extremo (D+1):** ola de calor "
        f"(`temp_max >= {rules['heat_threshold_c']:.0f} °C`), helada "
        f"(`temp_min <= {rules['frost_threshold_c']:.0f} °C`) o lluvia fuerte "
        f"(`precipitation_sum >= {rules['heavy_rain_mm']:.0f} mm`). "
        f"Entrenado en `{metrics['trained_at_utc']}`."
    )


def render_app() -> None:
    """Punto de entrada visual de ClimaLab Chile."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    if not REG_MODEL_PATH.is_file() or not CLF_MODEL_PATH.is_file():
        st.title("ClimaLab Chile — Pronóstico MOS & Motor ML")
        st.warning(
            "Todavía no existen modelos entrenados en `models/`. Ejecuta estos pasos "
            "antes de iniciar la interfaz:"
        )
        st.code(
            "python -m clima_ml.extract\n"
            "python -m clima_ml.features\n"
            "python -m clima_ml.train",
            language="powershell",
        )
        return

    rec_threshold = get_recommended_threshold(METRICS_PATH)

    st.sidebar.markdown("## 🌤️ ClimaLab Chile")
    st.sidebar.caption("Post-procesamiento MOS + ML sobre Open-Meteo")
    city_key = st.sidebar.selectbox(
        "Estación meteorológica",
        options=list(CITIES),
        index=list(CITIES).index("santiago"),
        format_func=lambda k: f"{CITIES[k].display_name} ({CITIES[k].climate_label})",
    )
    threshold = st.sidebar.slider(
        "Umbral de probabilidad de Alerta",
        min_value=0.10,
        max_value=0.80,
        value=float(min(0.80, max(0.10, round(rec_threshold, 2)))),
        step=0.02,
        help=f"Umbral óptimo encontrado en validación cronológica: {rec_threshold:.0%}.",
    )
    if st.sidebar.button(
        "Actualizar datos en vivo (Open-Meteo)",
        type="primary",
        width="stretch",
    ):
        _cached_prediction.clear()
        _cached_all_stations.clear()
        st.rerun()

    st.sidebar.divider()
    st.sidebar.markdown(
        f"**Umbrales físicos de evento extremo**\n"
        f"- 🔥 Ola de calor: `≥ {HEAT_THRESHOLD_C:.0f} °C`\n"
        f"- ❄️ Helada: `≤ {FROST_THRESHOLD_C:.0f} °C`\n"
        f"- 🌧️ Lluvia fuerte: `≥ {HEAVY_RAIN_MM:.0f} mm`"
    )

    try:
        with st.spinner(
            f"Consultando condiciones atmosféricas en vivo para {CITIES[city_key].display_name}..."
        ):
            prediction = _cached_prediction(city_key, threshold)
    except (OpenMeteoError, FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"No se pudo obtener el pronóstico en vivo: {exc}")
        return

    tab_weather, tab_engine = st.tabs(
        ["🌤️ Clima y Pronóstico", "⚙️ Motor ML y Diagnóstico"]
    )
    with tab_weather:
        _render_weather_tab(city_key, threshold, prediction)
    with tab_engine:
        metrics = _cached_json(str(METRICS_PATH))
        diagnostics = _cached_json(str(DIAGNOSTICS_PATH))
        _render_ml_engine_tab(metrics, diagnostics)


if __name__ == "__main__":
    render_app()
