"""The ``apex`` command: check the laptop, start the dashboard, get lap data, forecast.

Only the standard library is imported here, so ``apex doctor`` works, and says
what is missing, when the other packages are not installed. Every command runs
in the repository folder, wherever it is called from.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import importlib
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = os.name == "nt"
SETUP = r"powershell -ExecutionPolicy Bypass -File .\setup_laptop.ps1" if WINDOWS else "bash setup_laptop.sh"
APEX = r".\.venv\Scripts\apex" if WINDOWS else ".venv/bin/apex"   # as typed in the project folder
DASHBOARD_PORT, API_PORT = 8501, 8000
FEATURES = "runs/walk_forward_championship/input_features.parquet"
REPO_FILES = ("runs", FEATURES, "scripts/race_weekend.py", "streamlit_dashboard.py")
DATA_DIRS = ("data/processed", "data/raw", "data/manual", "runs", ".fastf1-cache")
REQUIRED = ("numpy", "pandas", "sklearn", "scipy", "pyarrow", "joblib")
OPTIONAL = {"lightgbm": "forecasts and the benchmark", "streamlit": "the dashboard", "fastapi": "the API",
            "uvicorn": "the API", "fastf1": "FastF1 lap data", "pytest": "apex test", "httpx": "apex test"}
JOLPICA = "https://api.jolpi.ca/ergast/f1/2024.json"
OPENF1 = "https://api.openf1.org/v1/meetings?year=2024"
FASTF1 = ("https://livetiming.formula1.com/static/2024/Index.json",
          "https://livetiming-mirror.fastf1.dev/static/2024/Index.json")   # FastF1 tries both
TIMEOUT_S = 6
STOP_TIMEOUT_S = 8


# --- doctor -----------------------------------------------------------------

def _import_error(name: str) -> str | None:
    """None if the package imports, otherwise what is wrong with it."""
    if importlib.util.find_spec(name) is None:
        return "not installed"
    try:
        importlib.import_module(name)
    except Exception as error:   # e.g. OSError: LightGBM without OpenMP
        return f"installed but does not load ({type(error).__name__})"
    return None


def check_packages():
    for name in REQUIRED:
        problem = _import_error(name)
        yield ("FAIL", f"package {name}: {problem}. Run: {SETUP}") if problem else ("OK", f"package {name}")
    for name, use in OPTIONAL.items():
        problem = _import_error(name)
        fix = f"Run: {SETUP}"
        if problem and name == "lightgbm" and sys.platform == "darwin":
            fix += " (if it still does not load: brew install libomp)"
        yield ("WARN", f"package {name}: {problem}; needed for {use}. {fix}") if problem else ("OK", f"package {name}")


def check_files():
    for name in REPO_FILES:
        if (ROOT / name).exists():
            yield "OK", f"found {name}"
        else:
            yield "FAIL", f"{name} is missing from {ROOT}. Get the complete project again (docs/LAPTOP.md, step 1)"
    for name in DATA_DIRS:
        try:
            if name != "runs":   # an empty runs/ would hide that the results are missing
                (ROOT / name).mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=ROOT / name):
                pass
            yield "OK", f"can write to {name}"
        except OSError:
            yield "FAIL", f"cannot write to {ROOT / name}. Move the project to a folder you own, such as Documents"
    free = shutil.disk_usage(ROOT).free / 1e9
    status = "OK" if free >= 5 else "WARN" if free >= 0.5 else "FAIL"
    yield status, f"{free:.1f} GB free disk" + ("" if status == "OK" else ". Free some space; 5 GB is comfortable")


def port_in_use(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def check_ports():
    for port, name, command in ((DASHBOARD_PORT, "dashboard", "apex dashboard --port 8511"),
                                (API_PORT, "API", "apex api --port 8010")):
        if port_in_use(port):
            yield "WARN", (f"port {port} ({name}) is in use: APEX may already be running at "
                           f"http://localhost:{port}. To use another port: {command}")
        else:
            yield "OK", f"port {port} ({name}) is free"


def http_status(url: str) -> int | str:
    """The HTTP status, or a short reason why there was no answer. Error texts
    are left out: they can hold a proxy address with its password."""
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "apex-f1-research"})
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code
    except Exception as error:   # no network is a warning, never a traceback
        reason = getattr(error, "reason", error)
        if isinstance(reason, ssl.SSLError):
            hint = "; run 'Install Certificates.command' in Applications/Python" if sys.platform == "darwin" else ""
            return f"secure connection failed{hint}"
        return "no answer in time" if isinstance(reason, TimeoutError) else "no connection"


def check_network():
    with ThreadPoolExecutor() as pool:
        jolpica, openf1, *fastf1 = pool.map(http_status, (JOLPICA, OPENF1, *FASTF1))
    for status, name, use in ((jolpica, "api.jolpi.ca", "results and qualifying"),
                              (openf1, "api.openf1.org", "lap data from 2023, no account")):
        if status == 200:
            yield "OK", f"{name} answers ({use})"
        else:
            why = "too many requests" if status == 429 else f"HTTP {status}" if isinstance(status, int) else status
            yield "WARN", f"{name}: {why} ({use}). Check your internet connection, or try again later"

    account = {name: bool(os.environ.get(name)) for name in ("F1_USERNAME", "F1_PASSWORD")}
    said = ", ".join(f"{name} is {'set' if there else 'not set'}" for name, there in account.items())
    instead = "OpenF1 has laps from 2023 without an account: apex laps --source openf1"
    if 200 in fastf1:
        yield "OK", f"FastF1 lap timing answers without an account ({said})"
    elif fastf1[0] in (401, 403):
        if all(account.values()):
            yield "OK", f"FastF1 lap timing answers and asks for an F1 account ({said}; sign-in not tested)"
        else:
            yield "WARN", f"FastF1 lap timing needs an F1 account ({said}). {instead}"
    else:
        why = f"HTTP {fastf1[0]}" if isinstance(fastf1[0], int) else fastf1[0]
        yield "WARN", f"FastF1 lap timing: {why} ({said}). {instead}"


def check_laps():
    good = []
    for path in sorted((ROOT / "data/processed").glob("laps_*.parquet")):
        season = path.stem.removeprefix("laps_")
        try:
            import pyarrow.parquet as parquet
            good.append(f"{season} ({parquet.read_metadata(path).num_rows:,} laps)")
        except ImportError:
            good.append(season)
        except Exception:   # a download that was cut off
            yield "WARN", f"lap data {path.name} cannot be read. Get it again: apex laps {season}"
    if good:
        yield "OK", "lap data: " + ", ".join(good)
    else:
        yield "WARN", "no lap data yet; the Season hub works without it. To get it: apex laps"


def check_python():
    version = ".".join(str(part) for part in sys.version_info[:3])
    if sys.version_info >= (3, 10):
        yield "OK", f"Python {version}"
    else:
        yield "FAIL", f"Python {version} is too old. Install 3.10 or newer from https://www.python.org/downloads/"


def doctor(_args=None, _extra=()) -> int:
    print(f"APEX in {ROOT}\n")
    counts = {"OK": 0, "WARN": 0, "FAIL": 0}
    for check in (check_python, check_packages, check_files, check_ports, check_network, check_laps):
        for status, message in check():
            counts[status] += 1
            print(f"{status:<4}  {message}", flush=True)
    print(f"\n{counts['OK']} OK, {counts['WARN']} WARN, {counts['FAIL']} FAIL. "
          + ("Fix the FAIL lines first." if counts["FAIL"] else f"Ready. Start with: {APEX} start"))
    return 1 if counts["FAIL"] else 0


# --- servers ----------------------------------------------------------------

def child_env() -> dict:
    return {**os.environ, "PYTHONUTF8": os.environ.get("PYTHONUTF8", "1")}


def dashboard_command(port: int, browser: bool = True) -> list[str]:
    command = [sys.executable, "-m", "streamlit", "run", str(ROOT / "streamlit_dashboard.py"),
               "--server.port", str(port), "--server.address", "127.0.0.1", "--browser.serverAddress", "localhost",
               "--browser.gatherUsageStats", "false", "--server.showEmailPrompt", "false"]
    return command if browser else command + ["--server.headless", "true"]


def api_command(port: int) -> list[str]:
    return [sys.executable, "-m", "uvicorn", "apex.api.app:app", "--host", "127.0.0.1", "--port", str(port)]


def _stop(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    deadline = time.monotonic() + STOP_TIMEOUT_S
    for process in processes:
        try:
            process.wait(max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


def serve(servers: list[tuple[str, int, str, list[str]]]) -> int:
    """Run servers (name, port, page, command) until Ctrl+C or until one stops; then stop them all."""
    for name, port, _, _ in servers:
        if port_in_use(port):
            print(f"Port {port} is in use. APEX may already be running: http://localhost:{port}\n"
                  f"To use another port for the {name}: apex start --help", file=sys.stderr)
            return 1
    for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK"):   # the last two exist on one system each
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _interrupt)
    processes, waiting = [], list(servers)
    try:
        for _, _, _, command in servers:
            processes.append(subprocess.Popen(command, cwd=ROOT, env=child_env()))
        while True:
            for (name, *_), process in zip(servers, processes):
                if process.poll() is not None:
                    print(f"The {name} stopped (exit code {process.returncode}).", file=sys.stderr)
                    return exit_code(process.returncode) or 1
            for server in [server for server in waiting if port_in_use(server[1])]:
                waiting.remove(server)
                print(f"The {server[0]} is ready: http://localhost:{server[1]}{server[2]}   (Ctrl+C stops it)", flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping APEX.", flush=True)
        return 0
    finally:
        for name in ("SIGINT", "SIGTERM"):   # a second Ctrl+C must not leave a server behind
            signal.signal(getattr(signal, name), signal.SIG_IGN)
        _stop(processes)


# --- commands ---------------------------------------------------------------

def exit_code(returncode: int) -> int:
    return 128 - returncode if returncode < 0 else returncode   # killed by a signal: the shell convention


def run(command: list[str], **options) -> int:
    try:
        return exit_code(subprocess.run(command, cwd=ROOT, env=child_env(), **options).returncode)
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to carry on.", file=sys.stderr)
        return 130


def script(name: str, *arguments: str, **options) -> int:
    code = run([sys.executable, str(ROOT / "scripts" / f"{name}.py"), *arguments], **options)
    if code not in (0, 2, 130):
        print(f"\n{name}.py failed (exit code {code}). To check the connection and the setup: apex doctor", file=sys.stderr)
    return code


def laps(args, _extra) -> int:
    this_year = date.today().year
    years = args.years or [this_year - 1, this_year]
    # Without an account FastF1 would ask for one on the keyboard; "auto" should move on to OpenF1.
    options = {"stdin": subprocess.DEVNULL} if args.source == "auto" else {}
    return script("build_dataset", "season", *map(str, years), "--source", args.source,
                  "--sessions", args.sessions, **options)


def update(args, _extra) -> int:
    """Add the season's finished races to the model's table, then score the forecasts made for them."""
    season = str(args.season or date.today().year)
    return script("append_rounds", "--season", season) or script("score_forecasts")


def forecast(args, _extra) -> int:
    command = ["--race-id", args.race_id]
    if args.track:
        command += ["--track", args.track]
    if args.grid:
        command += ["--grid", *args.grid]
    if args.pre_weekend:
        command.append("--pre-weekend")
    if args.out:
        command += ["--out", str(Path(args.out).resolve())]   # relative to where the user is, not the project
    return script("race_weekend", *command)


def port_number(text: str) -> int:
    port = int(text)
    if not 1 <= port <= 65535:
        raise ValueError
    return port


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="apex", description="APEX on your laptop. Guide: docs/LAPTOP.md")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name, help, action, needs=()):
        sub = commands.add_parser(name, help=help, description=help)
        sub.set_defaults(action=action, needs=needs)
        return sub

    def dashboard(a):
        return "dashboard", a.dashboard_port, "", dashboard_command(a.dashboard_port, not a.no_browser)

    def api(a):
        return "API", a.api_port, "/docs", api_command(a.api_port)

    add("doctor", "check that this computer is ready", doctor)
    for name, help, servers, needs in (
        ("start", "start the dashboard and the API; Ctrl+C stops both", (dashboard, api), ("streamlit", "fastapi", "uvicorn")),
        ("dashboard", "start the dashboard", (dashboard,), ("streamlit",)),
        ("api", "start the strategy API", (api,), ("fastapi", "uvicorn")),
    ):
        sub = add(name, help, lambda a, _extra, servers=servers: serve([server(a) for server in servers]), needs)
        if dashboard in servers:
            sub.add_argument("--port" if name != "start" else "--dashboard-port", dest="dashboard_port",
                             type=port_number, default=DASHBOARD_PORT)
            sub.add_argument("--no-browser", action="store_true", help="do not open a browser window")
        if api in servers:
            sub.add_argument("--port" if name != "start" else "--api-port", dest="api_port",
                             type=port_number, default=API_PORT)
    sub = add("laps", "download lap data into data/processed", laps, REQUIRED)
    sub.add_argument("years", type=int, nargs="*", metavar="YEAR", help="default: last season and this one")
    sub.add_argument("--source", choices=("auto", "fastf1", "openf1"), default="auto",
                     help="auto: FastF1, or OpenF1 (2023 on, no account) when FastF1 has no laps")
    sub.add_argument("--sessions", choices=("all", "race-only"), default="race-only")
    sub = add("update", "add finished races to the model's data and score the stored forecasts", update, REQUIRED)
    sub.add_argument("--season", type=int, help="default: this year")
    sub = add("forecast", "forecast a race", forecast, (*REQUIRED, "lightgbm"))
    sub.add_argument("race_id", metavar="RACE_ID", help="year_round, for example 2027_1")
    sub.add_argument("--track", help="event name, if the race is not on the published schedule yet")
    sub.add_argument("--grid", nargs="+", metavar="DRIVER=SLOT", help="penalties, for example ANT=6 LEC=PIT")
    sub.add_argument("--pre-weekend", action="store_true", help="ignore qualifying even if it is out")
    sub.add_argument("--out", help="output folder (default: runs/forecast_<race id>...)")
    add("benchmark", "compare the race model with public kinds of model (extra options go to the script)",
        lambda _args, extra: script("benchmark_models", *extra), (*REQUIRED, "lightgbm"))
    add("test", "run the tests (extra options go to pytest)",
        lambda _args, extra: run([sys.executable, "-m", "pytest", *extra]), ("pytest",))
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if extra and args.command not in ("benchmark", "test"):
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if not (ROOT / "scripts").is_dir():   # installed without -e, or the folder is incomplete
        print(f"The APEX project files are not in {ROOT}. In the project folder, run: {SETUP}", file=sys.stderr)
        return 1
    missing = [name for name in args.needs if importlib.util.find_spec(name) is None]
    if missing:
        print(f"Not installed: {', '.join(missing)}. In {ROOT}, run: {SETUP}", file=sys.stderr)
        return 1
    return args.action(args, extra)


if __name__ == "__main__":
    sys.exit(main())
