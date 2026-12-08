# Contributing to PyQt6-DataWizard

This guide covers environment setup, how the version folders fit together, and what a pull request should contain.

## Setup

Use Python 3.8 or newer (the version in `pixi.toml` and the README). From the repository root, either path below works.

### pip

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

`requirements.txt` lists the libraries the examples import: PyQt6, pandas, matplotlib, scikit-learn, seaborn, and statsmodels. pandas is pinned to `>=2.1,<2.2` because the V1 tests import `pandas._testing.makeMixedDataFrame`, which pandas 2.2 removed. statsmodels is required by `seaborn.residplot(lowess=True)` in V5 and V6.

Tests also need pytest and pytest-qt. `requirements-dev.txt` includes `-r requirements.txt` plus those two packages:

```bash
pip install -r requirements-dev.txt
```

### Pixi

`pixi.toml` lists the same runtime packages, including the pandas 2.1 pin and statsmodels, for linux-64, osx-64, osx-arm64, and win-64.

```bash
pixi install
```

`pixi run test` uses the `test` environment (pytest and pytest-qt) and sets `QT_QPA_PLATFORM=offscreen` and `PYTEST_QT_API=pyqt6`. It does not set `PYTHONPATH`. See [Running tests](#running-tests).

## Project layout

`V1_*` through `V6_*` are progressive tutorial steps. A change to one version should not break an earlier one. Each folder keeps its own readme and `data.csv`:

- `V1_BasicDataHandling` — `basic_data_handling.py`, `README.md`, `data.csv`
- `V2_DataVisualization` — `DataVisualization.py`, `README.md`, `data.csv`
- `V3_MenuToolbarIntegration` — `MenuToolbarIntegration.py`, `Readme.md`, `data.csv`
- `V4_DataValidation` — `DataValidation.py`, `Readme.md`, `data.csv`
- `V5_MachineLearning` — `MachineLearning.py`, `MainWindow.py`, `Readme.md`, `data.csv`
- `V6_MachineLearningTabs` — `MachineLearningTabs.py`, `Readme.md`, `data.csv`, `testData.csv`

`ml_worker.py` in the repo root is shared by V5 and V6. `tests/` holds the pytest modules. `Screenshots/` holds `v1.png` through `v6.png`.

## Running an example

Each script opens `data.csv` from the current working directory, so run it from its version folder. From the repo root:

```bash
cd V5_MachineLearning && python MachineLearning.py
```

That starts `V5_MachineLearning/MachineLearning.py`. The same pattern applies to the other version scripts (for V5's main window, `python MainWindow.py` from that same folder).

## Running tests

From the repo root, after `pip install -r requirements-dev.txt`:

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=V1_BasicDataHandling pytest tests/ -v
```

On Windows (cmd):

```bat
set QT_QPA_PLATFORM=offscreen
set PYTHONPATH=V1_BasicDataHandling
pytest tests/ -v
```

`PYTHONPATH=V1_BasicDataHandling` is required. `tests/test_V1_basicDataHandling.py` imports `basic_data_handling`, and that module lives in `V1_BasicDataHandling/`. `.github/workflows/tests.yml` sets the same variable and runs `python -m pytest tests/ -v` on Python 3.10, 3.11, and 3.12.

`tests/conftest.py` sets `QT_QPA_PLATFORM=offscreen`, `MPLBACKEND=Agg`, and `PYTEST_QT_API=pyqt6` when they are unset, so headless runs still use the offscreen Qt plugin.

With Pixi, pass that import path into the existing task:

```bash
PYTHONPATH=V1_BasicDataHandling pixi run test
```

The workflow installs dependencies with `python -m pip install -r requirements-dev.txt`. That pulls pytest, pytest-qt, seaborn, statsmodels, and the pandas 2.1 pin from the requirements files. Keep that pin: installing pandas 2.2 or newer makes the three V1 tests that import `pandas._testing.makeMixedDataFrame` fail.

## Style

Follow PEP 8. Add module and class docstrings, as the existing scripts do. Do not hard-code absolute paths. Resolve locations from `__file__` (see `_REPO_ROOT` in `V5_MachineLearning/MachineLearning.py`) or load `data.csv` from the working directory.

## Pull requests

- One topic per pull request.
- Name the branch for the change, for example `fix/v5-qthread`.
- Reference the issue in the description (`Closes #7`).
- For a UI change, attach a screenshot.

## Adding a version folder

A new `V7_*` folder should include:

- a readme (`README.md` or `Readme.md`) and a `data.csv`, matching the earlier versions
- a screenshot under `Screenshots/` (existing files are `Screenshots/v1.png` through `Screenshots/v6.png`)
- a test module under `tests/`, alongside `tests/test_V1_basicDataHandling.py` and `tests/test_ml_worker.py`

Leave the behavior of V1–V6 as it is.
