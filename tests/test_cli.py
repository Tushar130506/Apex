"""The ``apex`` command. No test uses the network or starts a real server."""
from datetime import date
import os
from pathlib import Path
import subprocess
import sys

import pytest

from apex import cli

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def calls(monkeypatch):
    """Record the commands that would run."""
    seen = []

    def fake_run(command, **options):
        seen.append((command, options))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    return seen


@pytest.fixture
def offline(monkeypatch):
    def refuse(*_args, **_options):
        raise cli.urllib.error.URLError(OSError("proxy http://user:proxy-secret@host failed"))

    monkeypatch.setattr(cli.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(cli, "port_in_use", lambda port: False)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A complete project in a folder with spaces."""
    root = tmp_path / "my F1 project"
    for name in ("scripts", "data/processed", Path(cli.FEATURES).parent):
        (root / name).mkdir(parents=True)
    for name in (cli.FEATURES, "scripts/race_weekend.py", "streamlit_dashboard.py"):
        (root / name).write_text("")
    monkeypatch.setattr(cli, "ROOT", root)
    return root


def test_root_is_the_repository():
    assert cli.ROOT == REPO


def test_laps_command(calls):
    assert cli.main(["laps", "2024", "2025", "--source", "openf1", "--sessions", "all"]) == 0
    command, options = calls[0]
    assert command == [sys.executable, str(REPO / "scripts/build_dataset.py"), "season", "2024", "2025",
                       "--source", "openf1", "--sessions", "all"]
    assert options["cwd"] == REPO and "stdin" not in options


def test_laps_defaults_never_wait_for_a_password(calls):
    cli.main(["laps"])
    command, options = calls[0]
    this_year = date.today().year
    assert command[3:] == [str(this_year - 1), str(this_year), "--source", "auto", "--sessions", "race-only"]
    assert options["stdin"] == subprocess.DEVNULL


def test_forecast_command(calls, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.main(["forecast", "2026_22", "--grid", "ANT=6", "LEC=PIT", "--out", "my forecast"])
    cli.main(["forecast", "2026_22", "--pre-weekend"])
    assert calls[0][0][2:] == ["--race-id", "2026_22", "--grid", "ANT=6", "LEC=PIT",
                               "--out", str(tmp_path.resolve() / "my forecast")]
    assert calls[1][0][2:] == ["--race-id", "2026_22", "--pre-weekend"]


def test_benchmark_and_test_pass_extra_options_on(calls):
    cli.main(["benchmark", "--seasons", "2025"])
    cli.main(["test", "-q", "-k", "points"])
    assert calls[0][0][1:] == [str(REPO / "scripts/benchmark_models.py"), "--seasons", "2025"]
    assert calls[1][0][1:] == ["-m", "pytest", "-q", "-k", "points"]
    with pytest.raises(SystemExit) as error:
        cli.main(["laps", "--sorce", "openf1"])
    assert error.value.code == 2


def test_server_commands(monkeypatch):
    started = []
    monkeypatch.setattr(cli, "serve", lambda servers: started.append(servers) or 0)
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    cli.main(["start", "--dashboard-port", "8511", "--api-port", "8010", "--no-browser"])
    cli.main(["dashboard", "--port", "8512"])
    cli.main(["api", "--port", "8011"])
    assert [[server[1] for server in servers] for servers in started] == [[8511, 8010], [8512], [8011]]
    for servers in started:
        for _, port, _, command in servers:
            assert command[0] == sys.executable and "127.0.0.1" in command and str(port) in command
    with pytest.raises(SystemExit):
        cli.main(["api", "--port", "99999"])


def test_busy_port_is_explained(monkeypatch, capsys):
    monkeypatch.setattr(cli, "port_in_use", lambda port: True)
    assert cli.serve([("dashboard", 8501, "", ["never-run"])]) == 1
    assert "Port 8501 is in use" in capsys.readouterr().err


def test_exit_code_and_spaces_in_path(project):
    script = project / "scripts" / "build_dataset.py"
    script.write_text("import os, sys\nassert os.getcwd().endswith('my F1 project')\n"
                      "sys.exit(7 if sys.argv[2] == '2024' else 0)")
    assert cli.main(["laps", "2024"]) == 7
    assert cli.main(["laps", "2025"]) == 0
    assert cli.exit_code(-9) == 137


def test_missing_package(monkeypatch, capsys):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    assert cli.main(["dashboard"]) == 1
    message = capsys.readouterr().err
    assert "streamlit" in message and "setup_laptop" in message


def test_incomplete_project(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    assert cli.main(["doctor"]) == 1
    assert "project files are not in" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_doctor_offline_warns_and_hides_secrets(project, offline, monkeypatch, capsys):
    monkeypatch.setenv("F1_USERNAME", "someone@example.com")
    monkeypatch.setenv("F1_PASSWORD", "hunter2-secret")
    (project / "data/processed/laps_2025.parquet").write_text("cut off")
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    for line in ("WARN  api.jolpi.ca: no connection", "WARN  api.openf1.org: no connection",
                 "WARN  FastF1 lap timing: no connection", "WARN  lap data laps_2025.parquet cannot be read"):
        assert line in out
    assert "F1_USERNAME is set, F1_PASSWORD is set" in out
    assert not any(secret in out for secret in ("someone", "hunter2", "proxy-secret"))


def test_doctor_lists_lap_seasons(project, capsys):
    import pandas as pd
    pd.DataFrame({"lap": [1, 2]}).to_parquet(project / "data/processed/laps_2024.parquet")
    assert list(cli.check_laps()) == [("OK", "lap data: 2024 (2 laps)")]


def test_doctor_fails_on_missing_essentials(project, offline, monkeypatch, capsys):
    real = cli._import_error
    monkeypatch.setattr(cli, "_import_error", lambda name: "not installed" if name in ("numpy", "streamlit") else real(name))
    (project / cli.FEATURES).unlink()
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "FAIL  package numpy: not installed" in out
    assert "WARN  package streamlit: not installed" in out
    assert f"FAIL  {cli.FEATURES} is missing" in out


@pytest.mark.parametrize("answers, account, expected", [
    ((200, 200, 200, 403), {}, "OK"),
    ((200, 200, 401, 200), {}, "OK"),
    ((200, 200, 401, "no connection"), {}, "WARN"),
    ((200, 200, 401, 401), {"F1_USERNAME": "a", "F1_PASSWORD": "b"}, "OK"),
    ((200, 200, "no answer in time", 500), {"F1_USERNAME": "a", "F1_PASSWORD": "b"}, "WARN"),
])
def test_fastf1_check(monkeypatch, answers, account, expected):
    for name in ("F1_USERNAME", "F1_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    for name, value in account.items():
        monkeypatch.setenv(name, value)
    by_url = dict(zip((cli.JOLPICA, cli.OPENF1, *cli.FASTF1), answers))
    monkeypatch.setattr(cli, "http_status", by_url.get)
    assert [status for status, _ in cli.check_network()] == ["OK", "OK", expected]


def test_cli_starts_without_heavy_packages():
    code = "import sys, apex.cli; print([m for m in ('numpy', 'pandas', 'streamlit', 'fastf1') if m in sys.modules])"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    assert result.stdout.strip() == "[]", result.stderr


def test_windows_setup_script_is_ascii():
    (REPO / "setup_laptop.ps1").read_bytes().decode("ascii")


def test_update_appends_then_scores_and_stops_on_failure(monkeypatch):
    calls, codes = [], {"append_rounds": 0}
    monkeypatch.setattr(cli, "script", lambda name, *args, **_: calls.append((name, *args)) or codes.get(name, 0))
    assert cli.main(["update", "--season", "2027"]) == 0
    assert calls == [("append_rounds", "--season", "2027"), ("score_forecasts",)]
    calls.clear()
    codes["append_rounds"] = 1
    assert cli.main(["update"]) == 1
    assert [call[0] for call in calls] == ["append_rounds"]


def test_forecast_passes_the_track(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "script", lambda *args, **_: calls.append(args) or 0)
    cli.main(["forecast", "2027_1", "--track", "Australian Grand Prix", "--pre-weekend"])
    assert calls == [("race_weekend", "--race-id", "2027_1", "--track", "Australian Grand Prix", "--pre-weekend")]
