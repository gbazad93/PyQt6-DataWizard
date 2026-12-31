# Tests Directory README

## Overview
This directory contains the unit tests for the PyQt6-DataWizard project. Unit tests are essential tools for ensuring that individual components of our application perform as expected. They help us identify bugs early in the development process, improve code quality, and ensure that new changes do not break existing functionality.

## Purpose of Unit Testing
Unit testing involves isolating individual parts (units) of the program to verify that each part works correctly on its own. This helps in:
- Detecting and fixing bugs early
- Facilitating changes and simplifying integration
- Providing documentation on what the code is supposed to do
- Ensuring that the system behaves as intended after changes or enhancements

## Test modules
The suite currently includes:

- `tests/test_V1_basicDataHandling.py` — CSV loading, table population, table styling, and CSV export for V1.
- `tests/test_V2_dataVisualization.py` — CSV loading into the table, table read/save, and plot refresh for V2.
- `tests/test_V3_menuToolbarIntegration.py` — menu and toolbar actions, the slots they call, and icons loaded from `graphics/` for V3.
- `tests/test_V4_dataValidation.py` — the column-2 `QStyledItemDelegate`: numeric input is written to the model, and non-numeric input is rejected with a warning.
- `tests/test_V5_machineLearning.py` — preprocessing of the bundled `data.csv`, train/test split shapes for the slider ratio, and finite scores after SVR training.
- `tests/test_V6_machineLearningTabs.py` — that each tab is built, that model selection switches the estimator among SVR, Decision Tree, Random Forest, and K-NN, and that training a second-tab model does not change the SVR test split.
- `tests/test_graphics_icons.py` — the repository `graphics/` icons used by V3–V5 exist and load.
- `tests/test_ml_worker.py` — background training on a `QThread` leaves the GUI thread free, and Train and Test stay disabled until the worker finishes or errors.

`tests/conftest.py` sets `QT_QPA_PLATFORM=offscreen`, `MPLBACKEND=Agg`, and `PYTEST_QT_API=pyqt6` when they are unset, so headless runs still use the offscreen Qt plugin.

## How to Run Tests
We use `pytest` for running unit tests. From the repository root, install the development requirements (the runtime packages plus pytest and pytest-qt):

```bash
pip install -r requirements-dev.txt
```

Then run the suite with the offscreen Qt platform:

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=V1_BasicDataHandling pytest tests/ -v
```

On Windows (cmd):

```bat
set QT_QPA_PLATFORM=offscreen
set PYTHONPATH=V1_BasicDataHandling
pytest tests/ -v
```

`PYTHONPATH=V1_BasicDataHandling` is required. `tests/test_V1_basicDataHandling.py` imports `basic_data_handling`, and that module lives in `V1_BasicDataHandling/`.

With Pixi, after `pixi install`, pass that import path into the existing task:

```bash
PYTHONPATH=V1_BasicDataHandling pixi run test
```

A successful run collects these modules and reports each test as it finishes. See [CONTRIBUTING.md](../CONTRIBUTING.md) for more detail on setup and CI.
