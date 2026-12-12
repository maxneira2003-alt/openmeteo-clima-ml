"""Capa de extraccion de variables atmosfericas diarias desde Open-Meteo."""

import argparse
import json
import logging
import math
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests

from clima_ml.config import (
    ARCHIVE_LAG_DAYS,
    CITIES,
    CORE_DAILY_API_VARIABLES,
    DAILY_API_VARIABLES,
    DEFAULT_HISTORY_YEARS,
    DEFAULT_TIMEOUT,
    DEFAULT_TZ,
    OPENMETEO_ARCHIVE_URL,
    OPENMETEO_FORECAST_URL,
    RAW_DATA_DIR,
    RECENT_PAST_DAYS,
)

logger = logging.getLogger(__name__)


class OpenMeteoError(Exception):
    """Error base al consumir la API de Open-Meteo."""


class ApiRequestError(OpenMeteoError):
    """Error de red, timeout o codigo HTTP distinto de 200."""


class InvalidResponseError(OpenMeteoError):
    """Error por respuesta no JSON o estructura diaria incompleta."""


def _today_default() -> date:
    return datetime.now(ZoneInfo(DEFAULT_TZ)).date()


def resolve_archive_date_range(
    start_date: date | None = None,
    end_date: date | None = None,
    years: int = DEFAULT_HISTORY_YEARS,
    today: date | None = None,
) -> tuple[date, date]:
    """Calcula y valida el rango [start_date, end_date] para datos historicos."""
    if isinstance(years, bool) or not isinstance(years, int) or years <= 0:
        raise ValueError("El parametro 'years' debe ser un entero positivo.")

    ref_today = today if today is not None else _today_default()
    resolved_end = (
        end_date
        if end_date is not None
        else ref_today - timedelta(days=ARCHIVE_LAG_DAYS)
    )
    resolved_start = (
        start_date
        if start_date is not None
        else resolved_end - timedelta(days=years * 365)
    )

    if resolved_start >= resolved_end:
        raise ValueError(
            "La fecha de inicio debe ser estrictamente anterior a la fecha de fin."
        )
    return resolved_start, resolved_end


def validate_daily_payload(payload: object) -> dict[str, Any]:
    """Verifica que el JSON de Open-Meteo contenga el bloque 'daily' valido."""
    if not isinstance(payload, dict):
        raise InvalidResponseError(
            "La respuesta de Open-Meteo debe ser un objeto JSON."
        )

    daily = payload.get("daily")
    if not isinstance(daily, dict):
        raise InvalidResponseError(
            "La respuesta de Open-Meteo no contiene bloque 'daily'."
        )

    times = daily.get("time")
    if not isinstance(times, list) or len(times) == 0:
        raise InvalidResponseError(
            "El bloque 'daily.time' debe ser una lista no vacia."
        )

    expected_len = len(times)
    for var_name in CORE_DAILY_API_VARIABLES:
        series = daily.get(var_name)
        if not isinstance(series, list) or len(series) != expected_len:
            raise InvalidResponseError(
                f"Variable diaria obligatoria invalida en Open-Meteo: {var_name!r}."
            )

    for var_name in DAILY_API_VARIABLES:
        if var_name in daily:
            series = daily[var_name]
            if not isinstance(series, list) or len(series) != expected_len:
                raise InvalidResponseError(
                    f"Variable atmosferica desalineada en Open-Meteo: {var_name!r}."
                )

    return payload


def _request_openmeteo_raw(
    url: str,
    params: dict[str, Any],
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = 2,
    retry_wait_seconds: float = 15.0,
) -> Any:
    """Ejecuta GET contra Open-Meteo con reintento controlado ante HTTP 429."""
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("El parametro 'timeout' debe ser un numero positivo.")

    logger.info("Consultando Open-Meteo (%s) con params=%s", url, params)
    for attempt in range(max_retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
        except requests.Timeout as exc:
            raise ApiRequestError(
                f"Timeout al consultar Open-Meteo tras {timeout}s."
            ) from exc
        except requests.RequestException as exc:
            raise ApiRequestError(
                f"Error de red al consultar Open-Meteo: {exc}"
            ) from exc

        if response.status_code == 429 and attempt < max_retries:
            wait_s = retry_wait_seconds * (attempt + 1)
            logger.warning(
                "Open-Meteo respondio HTTP 429 (rate limit); reintentando en %.0fs...",
                wait_s,
            )
            time.sleep(wait_s)
            continue

        if response.status_code != 200:
            snippet = (response.text or "")[:200].strip()
            raise ApiRequestError(
                f"Open-Meteo devolvio codigo HTTP {response.status_code}: {snippet}"
            )

        try:
            return response.json()
        except ValueError as exc:
            raise InvalidResponseError(
                "La respuesta de Open-Meteo no es JSON valido."
            ) from exc

    raise ApiRequestError("Se excedio el numero maximo de reintentos en Open-Meteo.")


def _request_openmeteo(
    url: str,
    params: dict[str, Any],
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Ejecuta una consulta GET individual contra Open-Meteo validando el esquema."""
    payload = _request_openmeteo_raw(url, params=params, timeout=timeout)
    return validate_daily_payload(payload)


def _request_openmeteo_batch(
    url: str,
    city_keys: list[str],
    base_params: dict[str, Any],
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, dict[str, Any]]:
    """Consulta multiples ciudades en una sola peticion HTTP batch de Open-Meteo."""
    if len(city_keys) == 1:
        cfg = CITIES[city_keys[0]]
        params = {
            **base_params,
            "latitude": cfg.latitude,
            "longitude": cfg.longitude,
            "timezone": cfg.timezone,
        }
        return {city_keys[0]: _request_openmeteo(url, params=params, timeout=timeout)}

    params = {
        **base_params,
        "latitude": ",".join(str(CITIES[k].latitude) for k in city_keys),
        "longitude": ",".join(str(CITIES[k].longitude) for k in city_keys),
        "timezone": ",".join(CITIES[k].timezone for k in city_keys),
    }
    raw_payload = _request_openmeteo_raw(url, params=params, timeout=timeout)
    if not isinstance(raw_payload, list) or len(raw_payload) != len(city_keys):
        raise InvalidResponseError(
            "Respuesta batch inesperada de Open-Meteo para multiples ciudades."
        )
    return {
        key: validate_daily_payload(item)
        for key, item in zip(city_keys, raw_payload, strict=True)
    }


def _validate_city_key(city: str) -> str:
    if city not in CITIES:
        valid = ", ".join(CITIES)
        raise ValueError(f"Ciudad desconocida: {city!r}. Validas: {valid}.")
    return city


def fetch_city_archive(
    city: str,
    start_date: date,
    end_date: date,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Descarga el historico diario atmosferico de una ciudad desde Open-Meteo."""
    city_key = _validate_city_key(city)
    if start_date >= end_date:
        raise ValueError("start_date debe ser anterior a end_date.")

    cfg = CITIES[city_key]
    params = {
        "latitude": cfg.latitude,
        "longitude": cfg.longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": ",".join(DAILY_API_VARIABLES),
        "timezone": cfg.timezone,
    }
    return _request_openmeteo(OPENMETEO_ARCHIVE_URL, params=params, timeout=timeout)


def fetch_city_recent(
    city: str,
    past_days: int = RECENT_PAST_DAYS,
    forecast_days: int = 1,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Descarga los ultimos dias reales de una ciudad desde Open-Meteo Forecast API."""
    city_key = _validate_city_key(city)
    if isinstance(past_days, bool) or not isinstance(past_days, int) or past_days < 7:
        raise ValueError("El parametro 'past_days' debe ser un entero >= 7.")
    if (
        isinstance(forecast_days, bool)
        or not isinstance(forecast_days, int)
        or forecast_days < 0
    ):
        raise ValueError("El parametro 'forecast_days' debe ser un entero >= 0.")

    cfg = CITIES[city_key]
    params = {
        "latitude": cfg.latitude,
        "longitude": cfg.longitude,
        "past_days": past_days,
        "forecast_days": forecast_days,
        "daily": ",".join(DAILY_API_VARIABLES),
        "timezone": cfg.timezone,
    }
    return _request_openmeteo(OPENMETEO_FORECAST_URL, params=params, timeout=timeout)


def fetch_cities_recent_batch(
    cities: list[str] | None = None,
    past_days: int = RECENT_PAST_DAYS,
    forecast_days: int = 1,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, dict[str, Any]]:
    """Descarga los ultimos dias de multiples ciudades en una sola peticion HTTP."""
    selected = list(cities) if cities is not None else list(CITIES)
    if not selected:
        raise ValueError("Debe especificarse al menos una ciudad.")
    for city in selected:
        _validate_city_key(city)
    if isinstance(past_days, bool) or not isinstance(past_days, int) or past_days < 7:
        raise ValueError("El parametro 'past_days' debe ser un entero >= 7.")
    if (
        isinstance(forecast_days, bool)
        or not isinstance(forecast_days, int)
        or forecast_days < 0
    ):
        raise ValueError("El parametro 'forecast_days' debe ser un entero >= 0.")

    base_params = {
        "past_days": past_days,
        "forecast_days": forecast_days,
        "daily": ",".join(DAILY_API_VARIABLES),
    }
    return _request_openmeteo_batch(
        OPENMETEO_FORECAST_URL,
        city_keys=selected,
        base_params=base_params,
        timeout=timeout,
    )


def run_extract(
    cities: list[str] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    years: int = DEFAULT_HISTORY_YEARS,
    raw_dir: str | Path = RAW_DATA_DIR,
    timeout: float = DEFAULT_TIMEOUT,
    today: date | None = None,
    batch_size: int = 7,
) -> Path:
    """Descarga el historico de las ciudades en lotes batch y guarda JSON crudo."""
    selected_cities = list(cities) if cities is not None else list(CITIES)
    if not selected_cities:
        raise ValueError("Debe especificarse al menos una ciudad.")
    for city in selected_cities:
        _validate_city_key(city)

    resolved_start, resolved_end = resolve_archive_date_range(
        start_date=start_date,
        end_date=end_date,
        years=years,
        today=today,
    )

    base_params = {
        "start_date": resolved_start.isoformat(),
        "end_date": resolved_end.isoformat(),
        "daily": ",".join(DAILY_API_VARIABLES),
    }
    city_payloads: dict[str, dict[str, Any]] = {}
    if batch_size <= 1:
        for city in selected_cities:
            city_payloads[city] = fetch_city_archive(
                city=city,
                start_date=resolved_start,
                end_date=resolved_end,
                timeout=timeout,
            )
    else:
        for idx in range(0, len(selected_cities), batch_size):
            chunk = selected_cities[idx : idx + batch_size]
            city_payloads.update(
                _request_openmeteo_batch(
                    OPENMETEO_ARCHIVE_URL,
                    city_keys=chunk,
                    base_params=base_params,
                    timeout=timeout,
                )
            )

    extracted_at = datetime.now(UTC).replace(microsecond=0)
    bundle = {
        "metadata": {
            "source": "open-meteo-archive",
            "extracted_at_utc": extracted_at.isoformat(),
            "start_date": resolved_start.isoformat(),
            "end_date": resolved_end.isoformat(),
            "timezone": "local_per_city",
            "cities": selected_cities,
            "variables": DAILY_API_VARIABLES,
        },
        "cities": city_payloads,
    }

    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    ts_slug = extracted_at.strftime("%Y%m%dT%H%M%SZ")
    filename = (
        f"openmeteo_archive_{resolved_start.strftime('%Y%m%d')}_"
        f"{resolved_end.strftime('%Y%m%d')}_ext{ts_slug}.json"
    )
    output_path = target_dir / filename
    output_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")

    total_days = sum(len(p["daily"]["time"]) for p in city_payloads.values())
    logger.info(
        "Extraccion completada: %d ciudades, %d registros diarios (%d variables) -> %s",
        len(city_payloads),
        total_days,
        len(DAILY_API_VARIABLES),
        output_path,
    )
    return output_path


def _parse_date_arg(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Fecha invalida: {value!r}. Usa formato YYYY-MM-DD."
        ) from exc


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI para la extraccion historica."""
    parser = argparse.ArgumentParser(
        prog="python -m clima_ml.extract",
        description="Descarga datos atmosfericos diarios historicos desde Open-Meteo.",
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        choices=list(CITIES),
        default=None,
        help="Lista de ciudades a descargar (por defecto: todas).",
    )
    parser.add_argument(
        "--start-date",
        type=_parse_date_arg,
        default=None,
        help="Fecha inicial YYYY-MM-DD (por defecto: 3 anos atras).",
    )
    parser.add_argument(
        "--end-date",
        type=_parse_date_arg,
        default=None,
        help="Fecha final YYYY-MM-DD (por defecto: hace 2 dias).",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=DEFAULT_HISTORY_YEARS,
        help="Anos de historia si no se indica --start-date (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Carpeta destino para el JSON crudo (por defecto: data/raw).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="Timeout HTTP en segundos (por defecto: %(default)s).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Activa logs detallados (nivel DEBUG).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada CLI para la capa de extraccion."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        output_path = run_extract(
            cities=args.cities,
            start_date=args.start_date,
            end_date=args.end_date,
            years=args.years,
            raw_dir=args.raw_dir,
            timeout=args.timeout,
        )
    except (OpenMeteoError, ValueError, OSError) as exc:
        logger.error("Error en la extraccion: %s", exc)
        return 1

    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
