# PyQt6-DataWizard

## Introduction
Welcome to PyQt6-DataWizard! This repository serves as a step-by-step guide to mastering PyQt6 through progressive examples, from basic data handling to advanced UI integrations with menus and toolbars, as well as machine learning integration. Each version builds upon the last, introducing new features and complexities in a structured manner. Whether you're a beginner looking to learn PyQt6 or a professional seeking to enhance your skills, these examples are crafted to provide practical insights into PyQt6 applications.

## Why PyQt6-DataWizard?
PyQt6-DataWizard stands out by offering a step-by-step progression in PyQt6 development, catering to both beginners and advanced users. It goes beyond basic tutorials by integrating real-world functionalities like machine learning, data validation, and customizable interfaces.


## Installation and Setup
To get started, ensure you have Python 3.8 or higher installed. From the repository root, install the packages the examples import:

```bash
pip install -r requirements.txt
```

`requirements.txt` lists PyQt6, pandas, matplotlib, scikit-learn, seaborn, and statsmodels with minimum versions. To run the tests, install the development requirements as well (the runtime packages plus pytest and pytest-qt):

```bash
pip install -r requirements-dev.txt
```

The same packages can be installed with [Pixi](https://pixi.sh). `pixi.toml` lists them for linux-64, osx-64, osx-arm64, and win-64. `pixi install` installs the runtime packages. `pixi run test` uses a test environment that also includes pytest and pytest-qt:

```bash
pixi install
pixi run test
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to run examples, tests, and pull requests.

## Repository Structure

This repository is organized into several folders, each representing a different version of the application to demonstrate the progressive complexity of using PyQt6:

- **Versioned Folders**:
  - `V1_BasicDataHandling`: This folder contains examples and utilities for basic data handling functionalities, including reading and writing CSV files.
  - `V2_DataVisualization`: Dedicated to showcasing how to visualize data using PyQt6, integrating various charting libraries.
  - `V3_MenuToolbarIntegration`: Focuses on enhancing the user interface with advanced menus and toolbars, and integrating icons from the graphics folder to improve navigation and aesthetics.
  - `V4_DataValidation`: This version introduces data validation capabilities within the application. It utilizes `QStyledItemDelegate` to ensure that input fields within tables accept only numeric values.
  - `V5_MachineLearning`: Expands the application's functionality by adding a machine learning module. This version includes a separate window that allows users to train and test Support Vector Regression models.
  - `V6_MachineLearningTabs`: Introduces a tabbed interface for performing multiple machine learning algorithms. Tab 1 focuses on SVR. Tab 2 allows users to select and configure Decision Tree, Random Forest, and K-NN models. Tab 3 is an empty tab for additional use cases.
  - More folders will follow as the application evolves to include more advanced features and integrations.

- **Tests Folder**: Contains unit tests for the project's various components, highlighting the importance of testing in ensuring that each part of the application functions as expected, thus maintaining robustness and reliability.

- **Screenshots**: Visual previews of each version are provided to give insights into the features developed in each stage of the project.
- **Screenshots**: The `graphics` folder contains a collection of icons and other graphical resources used throughout the PyQt6-DataWizard project. 


## Screenshots

Below are screenshots from each version of the project, giving you a glimpse into the progression and features added at each step.

<table>
  <tr>
    <td align="center">
      <a href="V1_BasicDataHandling">
        <img src="Screenshots/v1.png" alt="Basic Data Handling" width="400"><br>
        Basic Data Handling
      </a>
    </td>
    <td align="center">
      <a href="V2_DataVisualization">
        <img src="Screenshots/v2.png" alt="Data Visualization" width="400"><br>
        Data Visualization
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="V3_MenuToolbarIntegration">
        <img src="Screenshots/v3.png" alt="Menu and Toolbar Integration" width="400"><br>
        Menu Toolbar Integration
      </a>
    </td>
    <td align="center">
      <a href="V4_DataValidation">
        <img src="Screenshots/v4.png" alt="Data Validation" width="400"><br>
        Data Validation
      </a>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center"> <!-- This cell spans both columns -->
      <a href="V5_MachineLearning">
        <img src="Screenshots/v5.png" alt="Machine Learning" width="800"><br>
        Machine Learning
      </a>
    </td>
  </tr>
   <tr>
    <td colspan="2" align="center"> <!-- This cell spans both columns -->
      <a href="V6_MachineLearningTabs">
        <img src="Screenshots/v6.png" alt="Multi-Tab Machine Learning (SVR, RN, DT, K-NN)" width="800"><br>
        Multi-Tab Machine Learning (SVR, RN, DT, K-NN)
      </a>
    </td>
  </tr>
</table>


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=gbazad93/PyQt6-DataWizard&type=Date)](https://star-history.com/#gbazad93/PyQt6-DataWizard&Date)
