"""Lanzador Python para abrir la app Streamlit de clima ML en el navegador.

Uso directo desde terminal o con F5 en Spyder:
    python run_app.py
"""

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
APP_PATH = PROJECT_ROOT / "app.py"


def resolve_python_executable(project_root: Path = PROJECT_ROOT) -> str:
    """Usa el Python del entorno virtual local si existe; si no, sys.executable."""
    candidates = [
        project_root / ".venv" / "Scripts" / "python.exe",
        project_root / ".venv" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def build_streamlit_command(
    *,
    port: int = 8501,
    python_executable: str | None = None,
) -> list[str]:
    """Construye el comando Streamlit en modo headless (sin prompt de onboarding)."""
    exe = python_executable or resolve_python_executable()
    return [
        exe,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1",
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]


def is_port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    """Comprueba si un puerto TCP local acepta conexiones."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def is_streamlit_healthy(host: str, port: int, timeout: float = 1.0) -> bool:
    """Verifica si ya existe una instancia saludable de Streamlit en host:port."""
    try:
        with urllib.request.urlopen(
            f"http://{host}:{port}/_stcore/health", timeout=timeout
        ) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError):
        return False


def wait_for_server(
    process: subprocess.Popen[bytes],
    host: str,
    port: int,
    timeout_seconds: float = 20.0,
) -> bool:
    """Espera hasta que Streamlit escuche en el puerto o finalice."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        if is_port_open(host, port):
            return True
        time.sleep(0.25)
    return False


def build_arg_parser() -> argparse.ArgumentParser:
    """Parser CLI para personalizar el puerto o desactivar la apertura del navegador."""
    parser = argparse.ArgumentParser(
        prog="python run_app.py",
        description="Inicia la aplicacion web de pronostico climatico ML en Streamlit.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Puerto HTTP local (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Inicia Streamlit sin abrir el navegador automaticamente.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Arranca Streamlit y abre la aplicacion en el navegador."""
    args = build_arg_parser().parse_args(argv)
    if not APP_PATH.is_file():
        print(f"No se encontro {APP_PATH}", file=sys.stderr)
        return 1

    host = "127.0.0.1"
    url = f"http://localhost:{args.port}"
    if is_streamlit_healthy(host, args.port):
        print(f"La aplicacion ya estaba corriendo en {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        return 0

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(SRC_DIR)
    )

    python_exe = resolve_python_executable()
    cmd = build_streamlit_command(port=args.port, python_executable=python_exe)
    print(f"Iniciando Pronostico Climatico ML con {python_exe} ...", flush=True)

    process = subprocess.Popen(
        cmd,
        env=env,
        cwd=str(PROJECT_ROOT),
        stdin=subprocess.DEVNULL,
    )
    try:
        ready = wait_for_server(process, host, args.port, timeout_seconds=20.0)
        if not ready:
            if process.poll() is not None:
                print(
                    f"Streamlit se detuvo antes de iniciar (codigo {process.returncode}).",
                    file=sys.stderr,
                )
                return int(process.returncode)
            print(f"Intenta abrir manualmente {url}", flush=True)
        else:
            print(f"Aplicacion lista en {url}", flush=True)
            print(
                "Presiona Ctrl+C (o Detener en Spyder) para cerrar el servidor.",
                flush=True,
            )
            if not args.no_browser:
                webbrowser.open(url)
        return int(process.wait())
    except KeyboardInterrupt:
        print("\nDeteniendo servidor Streamlit...", flush=True)
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
