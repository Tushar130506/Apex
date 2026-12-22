# Run APEX on your laptop

You need about 5 GB of free disk and 64-bit [Python](https://www.python.org/downloads/)
3.10 or newer. On Windows, tick **Add python.exe to PATH** in the Python installer.
Everything is installed inside the project folder (`.venv`), nothing system-wide.

## 1. Get the code

With [Git](https://git-scm.com/downloads):

```
git clone https://github.com/tushar130506/apex.git
cd apex
```

Without Git: open <https://github.com/tushar130506/apex>, choose **Code > Download ZIP**,
unzip it, and open a terminal in the folder that contains `setup_laptop.ps1`.

## 2. Set up (once)

**Windows**, in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_laptop.ps1
```

Windows blocks downloaded scripts by default. `-ExecutionPolicy Bypass` allows
scripts for this one PowerShell process only; your computer's setting does not change.

**macOS or Linux**, in a terminal:

```bash
bash setup_laptop.sh
```

It ends with a check of your computer. `OK` is fine, `WARN` is something optional,
`FAIL` must be fixed, and the line says how. You can run setup again at any time.

## 3. Start

| Windows | macOS or Linux |
|---|---|
| `.\.venv\Scripts\apex start` | `.venv/bin/apex start` |

- Dashboard: <http://localhost:8501>
- Strategy API: <http://localhost:8000/docs>

Only your own computer can open them. Press **Ctrl+C** in the terminal to stop both.
The Season hub works straight away, without lap data or an account.

In the rest of this page, `apex` means the command in the table above:
`.\.venv\Scripts\apex` or `.venv/bin/apex`.

## 4. Get lap data (optional)

No account is needed for 2023 and later; the laps come from [OpenF1](https://openf1.org):

```
apex laps 2025 2026 --source openf1
```

`apex laps` alone gets last season and this one, trying FastF1 first and then OpenF1.
Add `--sessions all` for practice, qualifying and sprints too (much slower). Files go to
`data/processed/`. If it stops, run it again: finished downloads are kept.

For seasons before 2023, FastF1 needs an F1 account. Set it in the same terminal first,
and never write it into a project file:

| Windows (PowerShell) | macOS or Linux |
|---|---|
| `$env:F1_USERNAME = "you@example.com"` | `export F1_USERNAME="you@example.com"` |
| `$env:F1_PASSWORD = "your password"` | `export F1_PASSWORD='your password'` |

```
apex laps 2022 --source fastf1
```

## 5. Other commands

| Command | What it does |
|---|---|
| `apex doctor` | Checks the computer and says what to fix |
| `apex dashboard` / `apex api` | Starts only one of the two (`--port` changes the port) |
| `apex update` | After a race weekend: adds finished races to the model's data and scores the forecasts made for them |
| `apex forecast 2027_1` | Forecasts the next race (`year_round`); uses the grid once qualifying is out. Before the season's schedule is published add `--track "Australian Grand Prix"` |
| `apex forecast 2027_1 --grid ANT=6 LEC=PIT` | The same, with grid penalties |
| `apex benchmark` | Compares the race model with public kinds of model |
| `apex test` | Runs the tests |

A forecast is saved over the stored one for that race in `runs/`; add `--out my_forecast`
to save it elsewhere.

## 6. Keep it up to date

After a race weekend run `apex update`, and `apex laps` for the lap views.

To get a newer version of APEX, stop it, run `git pull` in the project folder and run
setup again (step 2). If Git says your changes would be overwritten, run `git stash`
first: `apex update` can recreate what it added. With the ZIP, download it again into a new folder and
copy your old `data` folder across.

## If something goes wrong

Run `apex doctor` first.

| You see | Do this |
|---|---|
| `running scripts is disabled on this system` | Use the full command in step 2, starting with `powershell -ExecutionPolicy Bypass` |
| `no 64-bit Python 3.10 or newer`, or the Microsoft Store opens | Install Python from python.org, open a **new** terminal, run setup again |
| `could not create .venv` on Ubuntu or Debian | `sudo apt install python3-venv` |
| `packages did not install` | Stop APEX, check the internet connection, run setup again. If Python came out in the last few months, try the version before it |
| `The .venv folder has a broken or old Python` | Delete the `.venv` folder and run setup again |
| You moved or renamed the project folder | Run setup again |
| `Port 8501 is in use` | APEX may already be running: open <http://localhost:8501>. Otherwise `apex start --dashboard-port 8511 --api-port 8010` |
| `lightgbm ... does not load` on a Mac | `brew install libomp` ([Homebrew](https://brew.sh)) |
| `lightgbm ... does not load` on Windows | Install the [Visual C++ runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe) |
| `secure connection failed` on a Mac | Run `Install Certificates.command` in Applications/Python |
| `no connection` or `too many requests` | Check the internet connection, or wait an hour; the dashboard still works |
| `FastF1 lap timing needs an F1 account` | Nothing to fix for 2023 on: use `--source openf1` |
| `cannot write to ...` | Move the project out of protected or synced folders (Program Files, OneDrive) |
