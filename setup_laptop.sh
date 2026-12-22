#!/usr/bin/env bash
# Set up APEX on macOS or Linux. Safe to run again: bash setup_laptop.sh
set -u
cd "$(dirname "$0")" || exit 1

fail() { printf '\nSETUP STOPPED: %s\n' "$1" >&2; exit 1; }

case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) fail "on Windows use setup_laptop.ps1 (see docs/LAPTOP.md)." ;; esac
[ -f pyproject.toml ] || fail "pyproject.toml is not here; run this from the complete project."

CHECK='import sys; sys.exit(not (sys.version_info >= (3, 10) and sys.maxsize > 2**32))'
VENV=.venv/bin/python

if [ -x "$VENV" ]; then
    "$VENV" -c "$CHECK" || fail "the .venv folder has a broken or old Python. Delete .venv and run this again."
fi
if ! "$VENV" -m pip --version >/dev/null 2>&1; then
    PYTHON=
    for name in python3 python python3.14 python3.13 python3.12 python3.11 python3.10; do
        if command -v "$name" >/dev/null 2>&1 && "$name" -c "$CHECK" >/dev/null 2>&1; then PYTHON=$name; break; fi
    done
    [ -n "$PYTHON" ] || fail "no 64-bit Python 3.10 or newer. Install it from https://www.python.org/downloads/ and run this again."
    echo "Creating .venv with $("$PYTHON" --version)"
    "$PYTHON" -m venv .venv || fail "could not create .venv. On Ubuntu or Debian: sudo apt install python3-venv, then run this again."
fi

echo "Installing packages (a few minutes the first time)"
"$VENV" -m pip install --disable-pip-version-check -q -e ".[ml,fastf1,app,dashboard,dev]" \
    || fail "packages did not install. Check the internet connection and run this again."

echo
"$VENV" -m apex.cli doctor || fail "see the FAIL lines above."

cat <<'TEXT'

Setup is done. Start the dashboard and the API (Ctrl+C stops them):

    .venv/bin/apex start

Then open http://localhost:8501. Guide: docs/LAPTOP.md
TEXT
