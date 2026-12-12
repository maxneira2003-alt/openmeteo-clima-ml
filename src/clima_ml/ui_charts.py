"""Graficos interactivos en Plotly para ambas vistas del sistema climatico ML."""

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from clima_ml.config import CITIES, FROST_THRESHOLD_C, HEAT_THRESHOLD_C

_PALETTE = {
    "sky": "#0284C7",
    "sky_light": "#38BDF8",
    "slate": "#0F172A",
    "muted": "#475569",
    "heat": "#DC2626",
    "amber": "#D97706",
    "rain": "#0891B2",
    "emerald": "#16A34A",
    "indigo": "#4F46E5",
    "grid": "#E2E8F0",
}

SECONDARY_METEO_OPTIONS: dict[str, tuple[str, str]] = {
    "surface_pressure_hpa": ("Presión superficial (hPa)", "#4F46E5"),
    "humidity_mean": ("Humedad relativa media (%)", "#0284C7"),
    "solar_radiation_mj": ("Radiación solar (MJ/m²)", "#D97706"),
    "cloud_cover_pct": ("Nubosidad media (%)", "#64748B"),
    "wind_gusts_max": ("Ráfagas máx. de viento (km/h)", "#7C3AED"),
}


def _apply_daylight_layout(
    fig: go.Figure, *, height: int = 380, title: str = ""
) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"size": 15, "color": _PALETTE["slate"]}}
        if title
        else None,
        height=height,
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0.88)",
        font={"family": "Segoe UI, Roboto, sans-serif", "color": _PALETTE["slate"]},
        margin={"l": 35, "r": 25, "t": 50 if title else 25, "b": 35},
    )
    return fig


def build_risk_gauge(
    probability: float,
    threshold: float,
    alert_level: str,
) -> go.Figure:
    """Velocimetro interactivo de probabilidad calibrada de evento extremo."""
    pct = round(probability * 100.0, 1)
    thresh_pct = round(threshold * 100.0, 1)
    caution_pct = round(max(threshold * 0.65, 0.20) * 100.0, 1)

    bar_color = _PALETTE["emerald"]
    if alert_level == "Alerta":
        bar_color = _PALETTE["heat"]
    elif alert_level == "Precaución":
        bar_color = _PALETTE["amber"]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 34, "color": _PALETTE["slate"]}},
            title={
                "text": f"Riesgo de evento extremo D+1<br><span style='font-size:12px;color:#475569'>Umbral activo: {thresh_pct:.0f}%</span>",
                "font": {"size": 14},
            },
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#CBD5E1",
                "steps": [
                    {"range": [0, caution_pct], "color": "rgba(22, 163, 74, 0.16)"},
                    {
                        "range": [caution_pct, thresh_pct],
                        "color": "rgba(217, 119, 6, 0.20)",
                    },
                    {"range": [thresh_pct, 100], "color": "rgba(220, 38, 38, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": _PALETTE["slate"], "width": 3},
                    "thickness": 0.8,
                    "value": thresh_pct,
                },
            },
        )
    )
    fig = _apply_daylight_layout(fig, height=295)
    fig.update_layout(margin={"l": 38, "r": 38, "t": 65, "b": 15})
    return fig


def build_hazard_breakdown_chart(hazard_probs: dict[str, float]) -> go.Figure:
    """Barras horizontales con la probabilidad individual de cada amenaza climatica."""
    labels = [
        "Ola de calor (>= 33 °C)",
        "Helada (<= 0 °C)",
        "Lluvia fuerte (>= 20 mm)",
    ]
    values = [
        round(hazard_probs.get("heat", 0.0) * 100.0, 1),
        round(hazard_probs.get("frost", 0.0) * 100.0, 1),
        round(hazard_probs.get("rain", 0.0) * 100.0, 1),
    ]
    colors = [_PALETTE["heat"], _PALETTE["sky"], _PALETTE["rain"]]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_xaxes(
        range=[0, max(100.0, max(values) + 15.0)], title="Probabilidad (%)"
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_daylight_layout(
        fig,
        height=210,
        title="Riesgo por tipo de amenaza (D+1)",
    )


def build_stations_map(station_predictions: list[dict[str, Any]]) -> go.Figure:
    """Mapa interactivo de Sudamerica comparando todas las estaciones en vivo."""
    if not station_predictions:
        return _apply_daylight_layout(
            go.Figure(), height=500, title="Red de estaciones"
        )

    lats = [p["latitude"] for p in station_predictions]
    lons = [p["longitude"] for p in station_predictions]
    temps = [p["predicted_temp_max_c"] for p in station_predictions]
    labels = [
        f"{p['city_display_name']} {p['predicted_temp_max_c']:.0f}°"
        for p in station_predictions
    ]
    hover = [
        (
            f"<b>{p['city_display_name']}, {p.get('country', '')}</b> "
            f"({p['climate_label']})<br>"
            f"Temp. máx. D+1: <b>{p['predicted_temp_max_c']:.1f} °C</b><br>"
            f"Banda P10–P90: {p['predicted_temp_p10_c']:.1f} a {p['predicted_temp_p90_c']:.1f} °C<br>"
            f"Prob. extremo: {p['extreme_probability']:.1%} ({p['alert_level']})"
        )
        for p in station_predictions
    ]

    fig = go.Figure(
        go.Scattermap(
            lat=lats,
            lon=lons,
            mode="markers+text",
            text=labels,
            textposition="top center",
            textfont={"size": 11, "color": _PALETTE["slate"]},
            hovertext=hover,
            hoverinfo="text",
            marker={
                "size": 15,
                "color": temps,
                "colorscale": "RdYlBu_r",
                "cmin": 5,
                "cmax": 36,
                "showscale": True,
                "colorbar": {"title": "°C D+1", "thickness": 14},
            },
        )
    )
    fig.update_layout(
        map={
            "style": "open-street-map",
            "center": {"lat": -23.5, "lon": -62.0},
            "zoom": 1.75,
        },
        height=500,
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        title={
            "text": f"Red Sudamérica ({len(station_predictions)} estaciones · D+1)",
            "font": {"size": 15, "color": _PALETTE["slate"]},
        },
        paper_bgcolor="rgba(255,255,255,0)",
    )
    return fig


def build_synoptic_meteogram(
    series_df: pd.DataFrame,
    prediction: dict[str, Any],
    secondary_var: str = "surface_pressure_hpa",
) -> go.Figure:
    """Meteograma interactivo de 2 paneles: temperatura + P10-P90 y fisica atmosferica."""
    sec_label, sec_color = SECONDARY_METEO_OPTIONS.get(
        secondary_var,
        ("Presión superficial (hPa)", _PALETTE["indigo"]),
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.62, 0.38],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
        subplot_titles=(
            f"Temperatura observada y pronóstico probabilístico P10–P90 ({prediction['city_display_name']})",
            f"Precipitación diaria y {sec_label.lower()}",
        ),
    )

    dates = series_df["date"].astype(str).tolist()
    t_max = series_df["temp_max"].tolist()
    t_min = series_df["temp_min"].tolist()
    precip = series_df["precipitation_sum"].fillna(0.0).tolist()

    # Banda termica observada (max - min)
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=t_max,
            mode="lines+markers",
            name="Temp. máxima obs. (°C)",
            line={"color": _PALETTE["heat"], "width": 2.3},
            marker={"size": 5},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=t_min,
            mode="lines",
            name="Temp. mínima obs. (°C)",
            line={"color": _PALETTE["sky"], "width": 1.8, "dash": "dot"},
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.14)",
        ),
        row=1,
        col=1,
    )

    # Cono probabilistico P10 - P50 - P90 para D+1
    last_date = dates[-1] if dates else prediction["reference_date"]
    last_tmax = t_max[-1] if t_max else prediction["predicted_temp_max_c"]
    target_date = prediction["target_date"]
    pred_mid = prediction["predicted_temp_max_c"]
    pred_low = prediction["predicted_temp_p10_c"]
    pred_high = prediction["predicted_temp_p90_c"]

    fig.add_trace(
        go.Scatter(
            x=[last_date, target_date, target_date, last_date],
            y=[last_tmax, pred_high, pred_low, last_tmax],
            fill="toself",
            fillcolor="rgba(217, 119, 6, 0.22)",
            line={"color": "rgba(217, 119, 6, 0.45)", "width": 1},
            name="Banda P10–P90 (80% CQR)",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[last_date, target_date],
            y=[last_tmax, pred_mid],
            mode="lines+markers",
            name=f"Pronóstico D+1 ({pred_mid:.1f} °C)",
            line={"color": _PALETTE["amber"], "width": 2.5, "dash": "dash"},
            marker={
                "size": [5, 14],
                "symbol": ["circle", "star"],
                "color": _PALETTE["amber"],
                "line": {"width": 1.5, "color": _PALETTE["slate"]},
            },
            error_y={
                "type": "data",
                "symmetric": False,
                "array": [0.0, round(pred_high - pred_mid, 2)],
                "arrayminus": [0.0, round(pred_mid - pred_low, 2)],
                "color": _PALETTE["amber"],
                "thickness": 2,
            },
        ),
        row=1,
        col=1,
    )

    max_vis = max([*t_max, pred_high]) if t_max else pred_high
    min_vis = min(t_min) if t_min else 0.0
    if max_vis >= HEAT_THRESHOLD_C - 5.0:
        fig.add_hline(
            y=HEAT_THRESHOLD_C,
            line_dash="dashdot",
            line_color="rgba(220, 38, 38, 0.55)",
            annotation_text="Umbral calor (33 °C)",
            row=1,
            col=1,
        )
    if min_vis <= FROST_THRESHOLD_C + 5.0:
        fig.add_hline(
            y=FROST_THRESHOLD_C,
            line_dash="dashdot",
            line_color="rgba(2, 132, 199, 0.55)",
            annotation_text="Umbral helada (0 °C)",
            row=1,
            col=1,
        )

    # Panel inferior: precipitacion + variable atmosferica secundaria
    fig.add_trace(
        go.Bar(
            x=dates,
            y=precip,
            name="Precipitación (mm)",
            marker_color="rgba(8, 145, 178, 0.55)",
        ),
        row=2,
        col=1,
        secondary_y=False,
    )

    if secondary_var in series_df.columns and series_df[secondary_var].notna().any():
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=series_df[secondary_var].tolist(),
                mode="lines+markers",
                name=sec_label,
                line={"color": sec_color, "width": 2.0},
                marker={"size": 4},
            ),
            row=2,
            col=1,
            secondary_y=True,
        )

    fig.update_yaxes(title_text="°C", gridcolor=_PALETTE["grid"], row=1, col=1)
    fig.update_yaxes(
        title_text="Lluvia (mm)",
        gridcolor=_PALETTE["grid"],
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.update_yaxes(title_text=sec_label, row=2, col=1, secondary_y=True)
    fig.update_layout(
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.14},
    )
    return _apply_daylight_layout(fig, height=560)


def build_iterations_evolution_chart(
    iterations: list[dict[str, Any]],
    baseline_reg: dict[str, Any],
    baseline_clf: dict[str, Any],
) -> go.Figure:
    """Muestra la evolucion real de metricas desde Baseline hasta la Iteracion 4."""
    labels = ["Baseline", *[f"Iter. {it['iteration']}" for it in iterations]]
    rmse_vals = [
        baseline_reg["rmse"],
        *[it["regression"]["rmse"] for it in iterations],
    ]
    mae_vals = [
        baseline_reg["mae"],
        *[it["regression"]["mae"] for it in iterations],
    ]
    f1_vals = [
        baseline_clf["f1"],
        *[it["classification"]["f1"] for it in iterations],
    ]
    roc_vals = [
        baseline_clf["roc_auc"],
        *[it["classification"]["roc_auc"] for it in iterations],
    ]
    brier_vals = [
        baseline_clf["brier"],
        *[it["classification"]["brier"] for it in iterations],
    ]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Regresión: reducción de error (menor es mejor)",
            "Clasificación: discriminación y F1 (mayor es mejor)",
        ),
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=rmse_vals,
            name="RMSE (°C)",
            marker_color=_PALETTE["sky"],
            text=[f"{v:.2f}" for v in rmse_vals],
            textposition="outside",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=mae_vals,
            name="MAE (°C)",
            marker_color=_PALETTE["sky_light"],
            text=[f"{v:.2f}" for v in mae_vals],
            textposition="outside",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=roc_vals,
            mode="lines+markers+text",
            name="ROC-AUC",
            line={"color": _PALETTE["indigo"], "width": 2.6},
            text=[f"{v:.3f}" if v is not None else "" for v in roc_vals],
            textposition="top center",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=f1_vals,
            mode="lines+markers+text",
            name="F1 Score",
            line={"color": _PALETTE["emerald"], "width": 2.6},
            text=[f"{v:.3f}" for v in f1_vals],
            textposition="bottom center",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=brier_vals,
            mode="lines+markers",
            name="Brier Score (↓ mejor)",
            line={"color": _PALETTE["amber"], "width": 2.0, "dash": "dot"},
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(gridcolor=_PALETTE["grid"], row=1, col=1)
    fig.update_yaxes(range=[0, 1.05], gridcolor=_PALETTE["grid"], row=1, col=2)
    fig.update_layout(barmode="group", legend={"orientation": "h", "y": -0.2})
    return _apply_daylight_layout(fig, height=400)


def build_chronological_split_chart(
    metrics: dict[str, Any],
    city_extreme_rates: dict[str, float],
) -> go.Figure:
    """Visualiza el split temporal estricto (Train-Fit / Val / Test) y tasa por ciudad."""
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.55, 0.45],
        subplot_titles=(
            "Partición cronológica estricta (cero fuga temporal)",
            "Prevalencia de eventos extremos por ciudad (%)",
        ),
    )

    splits = [
        (
            "Train-Fit",
            metrics["train_fit_rows"],
            metrics["train_fit_date_range"],
            _PALETTE["sky"],
        ),
        (
            "Validación (Calibración/CQR)",
            metrics["val_rows"],
            metrics["val_date_range"],
            _PALETTE["amber"],
        ),
        (
            "Holdout Test (Futuro)",
            metrics["test_rows"],
            metrics["test_date_range"],
            _PALETTE["emerald"],
        ),
    ]
    for name, count, drange, color in splits:
        fig.add_trace(
            go.Bar(
                x=[count],
                y=["Línea temporal"],
                orientation="h",
                name=f"{name} ({drange[0]} → {drange[1]})",
                marker_color=color,
                text=f"{name}<br>{count} filas",
                textposition="inside",
                hovertemplate=f"<b>{name}</b><br>Filas: {count}<br>Rango: {drange[0]} a {drange[1]}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    city_names = [
        CITIES[c].display_name if c in CITIES else c for c in city_extreme_rates
    ]
    city_pcts = [round(v * 100.0, 2) for v in city_extreme_rates.values()]
    fig.add_trace(
        go.Bar(
            x=city_names,
            y=city_pcts,
            marker_color=_PALETTE["rain"],
            text=[f"{v:.1f}%" for v in city_pcts],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(tickangle=-35, row=1, col=2)
    fig.update_layout(barmode="stack", legend={"orientation": "h", "y": -0.32})
    fig.update_yaxes(
        title_text="% días extremos", gridcolor=_PALETTE["grid"], row=1, col=2
    )
    return _apply_daylight_layout(fig, height=380)


def build_feature_importance_chart(
    importance_rows: list[dict[str, Any]],
    title: str,
) -> go.Figure:
    """Barras horizontales de Permutation Importance sobre Test."""
    if not importance_rows:
        return _apply_daylight_layout(go.Figure(), height=360, title=title)

    top = importance_rows[:12]
    features = [row["feature"] for row in top]
    means = [row["importance_mean"] for row in top]
    stds = [row["importance_std"] for row in top]

    fig = go.Figure(
        go.Bar(
            x=means,
            y=features,
            orientation="h",
            marker_color=_PALETTE["sky"],
            error_x={"type": "data", "array": stds, "color": _PALETTE["muted"]},
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(
        title="Importancia por permutación (Test)", gridcolor=_PALETTE["grid"]
    )
    return _apply_daylight_layout(fig, height=400, title=title)


def build_reg_actual_vs_pred_chart(test_points: list[dict[str, Any]]) -> go.Figure:
    """Dispersion real vs predicho en Test coloreada por ciudad."""
    df = pd.DataFrame(test_points)
    if df.empty:
        return _apply_daylight_layout(go.Figure(), height=380, title="Real vs Predicho")

    fig = go.Figure()
    color_cycle = [
        _PALETTE["sky"],
        _PALETTE["heat"],
        _PALETTE["emerald"],
        _PALETTE["indigo"],
    ]
    for idx, (city, grp) in enumerate(df.groupby("city")):
        label = CITIES[str(city)].display_name if str(city) in CITIES else str(city)
        fig.add_trace(
            go.Scatter(
                x=grp["y_true"],
                y=grp["y_pred"],
                mode="markers",
                name=label,
                marker={
                    "size": 6,
                    "opacity": 0.72,
                    "color": color_cycle[idx % len(color_cycle)],
                },
                hovertemplate=(
                    f"<b>{label}</b> (%{{customdata[0]}})<br>"
                    "Real: %{x:.1f} °C<br>Predicho: %{y:.1f} °C<br>"
                    "Banda P10–P90: %{customdata[1]:.1f} a %{customdata[2]:.1f} °C<extra></extra>"
                ),
                customdata=grp[["date", "y_q10", "y_q90"]].to_numpy(),
            )
        )

    lo = float(min(df["y_true"].min(), df["y_pred"].min())) - 1.0
    hi = float(max(df["y_true"].max(), df["y_pred"].max())) + 1.0
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Ideal (y = x)",
            line={"color": _PALETTE["slate"], "dash": "dash", "width": 1.6},
        )
    )
    fig.update_xaxes(
        title="Temperatura real observada (°C)", gridcolor=_PALETTE["grid"]
    )
    fig.update_yaxes(title="Temperatura predicha (°C)", gridcolor=_PALETTE["grid"])
    return _apply_daylight_layout(
        fig, height=390, title="Observado vs Predicho (Holdout Test)"
    )


def build_reg_residuals_by_city_chart(test_points: list[dict[str, Any]]) -> go.Figure:
    """Distribucion de errores residuales (Predicho - Real) por ciudad."""
    df = pd.DataFrame(test_points)
    if df.empty:
        return _apply_daylight_layout(
            go.Figure(), height=390, title="Residuales por ciudad"
        )

    fig = go.Figure()
    for city, grp in df.groupby("city"):
        label = CITIES[str(city)].display_name if str(city) in CITIES else str(city)
        fig.add_trace(
            go.Box(
                y=grp["residual"],
                name=label,
                boxmean="sd",
                marker_color=_PALETTE["sky"],
            )
        )
    fig.add_hline(y=0.0, line_dash="dash", line_color=_PALETTE["heat"])
    fig.update_xaxes(tickangle=-35)
    fig.update_yaxes(
        title="Error residual: Predicho - Real (°C)", gridcolor=_PALETTE["grid"]
    )
    return _apply_daylight_layout(
        fig, height=400, title="Distribución de errores por estación"
    )


def build_quantile_band_sample_chart(
    test_points: list[dict[str, Any]],
    city: str,
) -> go.Figure:
    """Serie temporal en Test mostrando el intervalo P10-P90 CQR vs temperatura real."""
    df = pd.DataFrame(test_points)
    sub = (
        df.loc[df["city"] == city].sort_values("date").tail(90) if not df.empty else df
    )
    city_name = CITIES[city].display_name if city in CITIES else city
    if sub.empty:
        return _apply_daylight_layout(
            go.Figure(), height=360, title=f"Bandas P10–P90 ({city_name})"
        )

    inside = (sub["y_true"] >= sub["y_q10"]) & (sub["y_true"] <= sub["y_q90"])
    cov_pct = inside.mean() * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sub["date"],
            y=sub["y_q90"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub["date"],
            y=sub["y_q10"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(2, 132, 199, 0.18)",
            line={"width": 0},
            name="Banda 80% CQR (P10–P90)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub["date"],
            y=sub["y_pred"],
            mode="lines",
            name="Predicción puntual",
            line={"color": _PALETTE["sky"], "width": 2.0},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub["date"],
            y=sub["y_true"],
            mode="markers",
            name="Temperatura real",
            marker={
                "size": 6,
                "color": [
                    _PALETTE["slate"] if ok else _PALETTE["heat"] for ok in inside
                ],
            },
        )
    )
    fig.update_yaxes(title="°C", gridcolor=_PALETTE["grid"])
    return _apply_daylight_layout(
        fig,
        height=370,
        title=f"Validación de banda P10–P90 en últimos 90 días de Test — {city_name} (cobertura: {cov_pct:.1f}%)",
    )


def build_roc_pr_curves_chart(
    roc_data: dict[str, Any],
    pr_data: dict[str, Any],
    clf_metrics: dict[str, Any],
    baseline_clf: dict[str, Any],
) -> go.Figure:
    """Curvas ROC y Precision-Recall interactivas comparando Modelo vs Baseline."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Curva ROC (discriminación global)",
            "Curva Precision-Recall (eventos raros)",
        ),
    )
    if roc_data.get("model"):
        fig.add_trace(
            go.Scatter(
                x=roc_data["model"]["fpr"],
                y=roc_data["model"]["tpr"],
                mode="lines",
                name=f"Modelo calibrado (AUC={clf_metrics['roc_auc']})",
                line={"color": _PALETTE["sky"], "width": 2.6},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=roc_data["baseline"]["fpr"],
                y=roc_data["baseline"]["tpr"],
                mode="lines",
                name=f"Baseline persistencia (AUC={baseline_clf['roc_auc']})",
                line={"color": _PALETTE["muted"], "width": 2.0, "dash": "dash"},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                showlegend=False,
                line={"color": "#CBD5E1", "dash": "dot"},
            ),
            row=1,
            col=1,
        )

    if pr_data.get("model"):
        fig.add_trace(
            go.Scatter(
                x=pr_data["model"]["recall"],
                y=pr_data["model"]["precision"],
                mode="lines",
                name=f"Modelo (PR-AUC={clf_metrics['pr_auc']})",
                line={"color": _PALETTE["emerald"], "width": 2.6},
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=pr_data["baseline"]["recall"],
                y=pr_data["baseline"]["precision"],
                mode="lines",
                name=f"Baseline (PR-AUC={baseline_clf['pr_auc']})",
                line={"color": _PALETTE["amber"], "width": 2.0, "dash": "dash"},
            ),
            row=1,
            col=2,
        )

    fig.update_xaxes(
        title="Tasa de falsos positivos (FPR)", gridcolor=_PALETTE["grid"], row=1, col=1
    )
    fig.update_yaxes(
        title="Sensibilidad (TPR / Recall)", gridcolor=_PALETTE["grid"], row=1, col=1
    )
    fig.update_xaxes(title="Recall", gridcolor=_PALETTE["grid"], row=1, col=2)
    fig.update_yaxes(title="Precision", gridcolor=_PALETTE["grid"], row=1, col=2)
    fig.update_layout(legend={"orientation": "h", "y": -0.24})
    return _apply_daylight_layout(fig, height=390)


def build_calibration_chart(cal_data: dict[str, Any]) -> go.Figure:
    """Diagrama de confiabilidad (calibracion probabilistica) sobre Test."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Calibración perfecta",
            line={"color": _PALETTE["muted"], "dash": "dash"},
        )
    )
    if cal_data.get("mean_predicted"):
        fig.add_trace(
            go.Scatter(
                x=cal_data["mean_predicted"],
                y=cal_data["fraction_positive"],
                mode="lines+markers",
                name="Modelo calibrado (Platt)",
                line={"color": _PALETTE["indigo"], "width": 2.5},
                marker={"size": 9},
            )
        )
    fig.update_xaxes(
        title="Probabilidad predicha media", range=[0, 1], gridcolor=_PALETTE["grid"]
    )
    fig.update_yaxes(
        title="Frecuencia real observada", range=[0, 1], gridcolor=_PALETTE["grid"]
    )
    return _apply_daylight_layout(
        fig, height=360, title="Curva de calibración probabilística"
    )


def build_confusion_matrix_figure(
    test_points: list[dict[str, Any]],
    threshold: float,
) -> tuple[go.Figure, dict[str, float]]:
    """Recalcula matriz de confusion y metricas en vivo para cualquier umbral en Test."""
    df = pd.DataFrame(test_points)
    if df.empty:
        return _apply_daylight_layout(
            go.Figure(), height=360, title="Matriz de confusión"
        ), {}

    y_true = df["y_true"].to_numpy(dtype=int)
    y_pred = (df["y_prob"].to_numpy(dtype=float) >= threshold).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    matrix = [[tn, fp], [fn, tp]]
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Pred: Normal (0)", "Pred: Extremo (1)"],
            y=["Real: Normal (0)", "Real: Extremo (1)"],
            colorscale="Blues",
            text=[[f"VN: {tn}", f"FP: {fp}"], [f"FN: {fn}", f"VP: {tp}"]],
            texttemplate="%{text}",
            textfont={"size": 15},
            showscale=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    live_stats = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
    return (
        _apply_daylight_layout(
            fig,
            height=360,
            title=f"Matriz de confusión en Test (umbral = {threshold:.0%})",
        ),
        live_stats,
    )
