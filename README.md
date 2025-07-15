# Predicting Diabetes Risk Using BRFSS Survey Data (2019-2023)

[![CI](https://github.com/shaolinpat/brfss_diabetes_modeling/actions/workflows/ci.yml/badge.svg)](https://github.com/shaolinpat/brfss_diabetes_modeling/actions/workflows/ci.yml)
[![Coverage (flag)](https://img.shields.io/codecov/c/github/shaolinpat/brfss_diabetes_modeling.svg?flag=flower_classifier&branch=main)](https://codecov.io/gh/shaolinpat/brfss_diabetes_modeling)  
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shaolinpat/brfss_diabetes_modeling/blob/main/notebooks/00_logistic_regression_all_years.ipynb?force_reload=true)



This project uses publicly available BRFSS survey data (2019-2023) to build machine learning models that predict the likelihood of diabetes based on demographic, behavioral, and health factors. We explore both logistic regression and XGBoost classifiers, optimize classification thresholds for public health priorities, and interpret model decisions with SHAP.


---

## Table of Contents

- [Project Goals](#project-goals)
- [Notebooks](#notebooks)
- [Methose](#methods)
- [Highlights](#highlights)
- [Key Model Results](#key-model-results)
- [File Layout](#file-layout)
- [Future Work](#future-work)
- [Google Colab](#google-colab)
- [Quick Start](#quick-start)
- [Quick Verify](#quick-verify)
- [License](#license)

---

## Notebooks

| Notebook                            | Description                                                                                     |
|-------------------------------------|-------------------------------------------------------------------------------------------------|
| `00_logistic_regression_all_years` | Logistic regression on 2019-2023 BRFSS data with SMOTE balancing and F2/F0.5 threshold tuning   |
| `01_xgboost_2022_2023`             | XGBoost modeling on both 2019-2023 and 2022–2023 data, with tuning, SHAP, and model comparison |


---

## Methods

- **Data Source**: CDC Behavioral Risk Factor Surveillance System (BRFSS)
- **Preprocessing**:
  - Missing value handling
  - Feature engineering (binary indicators, categorical mapping)
  - SMOTE resampling to balance the target class
- **Models**:
  - Logistic Regression (baseline)
  - XGBoost (with and without hyperparameter tuning)
- **Evaluation**:
  - Threshold optimization (F2 for recall, F0.5 for precision)
  - Precision-recall curves, confusion matrices, classification reports
- **Interpretability**:
  - SHAP summary plots, waterfall plots, and dependence plots

---

## Highlights

- **Best Model**: Tuned XGBoost on 2022–2023 BRFSS using F2 threshold
- **Threshold tuning** helps target recall or precision depending on screening goals
- **SHAP analysis** confirms medically sensible behavior (age, BMI, arthritis, etc.)

---

## Key Model Results

**Table:** Summary of model performance (F2 threshold)

| Model                    | Years      | Threshold Type | Precision | Recall | F1 Score | F2 Score |
|--------------------------|------------|----------------|-----------|--------|----------|----------|
| Logistic Regression      | 2019–2023  | F2              | 0.31      | 0.72   | 0.43     | 0.61     |
| XGBoost (Untuned)        | 2022–2023  | F2              | 0.30      | 0.75   | 0.43     | 0.63     |
| XGBoost (Tuned)          | 2022–2023  | F2              | 0.27      | 0.84   | 0.41     | 0.64     |

> Use the F2-optimal threshold for screening contexts where recall matters most  
> Use SHAP visualizations to audit and explain predictions

----

## File Layout

```
brfss_diabetes_modeling/
├── brfss_diabetes/                      # Python package
│   ├── __init__.py
│   ├── cleaning.py
│   ├── config.py
│   ├── evaluation.py
│   ├── io.py
│   └── preprocessing.py
├── data/                                # Cleaned and subset BRFSS data (raw data excluded)   
│   ├── cleaned/
│   │   ├── brfss_cleaned_2019.csv
│   │   ├── brfss_cleaned_2020.csv
│   │   ├── brfss_cleaned_2021.csv
│   │   ├── brfss_cleaned_2022.csv
│   │   └── brfss_cleaned_2023.csv
│   └── subset/
│       ├── brfss_subset_2019.csv
│       ├── brfss_subset_2020.csv
│       ├── brfss_subset_2021.csv
│       ├── brfss_subset_2022.csv
│       └── brfss_subset_2023.csv
├── images/                              # Evaluation plots and SHAP visualizations
│   ├── 00_classification_report_logreg_2019_2023_f2.png
│   ├── 01_confusion_matrix_xgb_tuned_2022_2023_f2.png
│   └── ...
├── notebooks/                           # Jupyter notebooks (LogReg and XGBoost workflows)
│   ├── 00_logistic_regression_all_years.ipynb
│   ├── 01_xgboost_2022_2023.ipynb
├── scripts/                             # Utility scripts for setup and data processing
│   ├── clean_data.py
│   ├── load_data.py
│   └── register_kernel.sh
├── src/                                 # Placeholder for future utils or source code
│   └── __init__.py
├── tests/                               # Unit tests for all pipeline modules
│   ├── __init__.py
│   ├── test_cleaning.py
│   ├── test_evaluation.py
│   ├── test_io.py
│   └── test_preprocessing.py
├── .codecov.yml
├── .gitignore
├── environment.yml
├── LICENSE
├── README.md
├── requirements-colab.txt
├── requirements.txt
└── setup.py

```

Note: Raw BRFSS .XPT and PDF files are not included in this repository due to size. You can download them directly from the CDC [here](https://www.cdc.gov/brfss/annual_data/annual_data.htm).

---

## Future Work

- Monitor model drift using future BRFSS releases
- Add calibration curves and subgroup performance
- Build a Streamlit app for diabetes risk scoring

---

**Note:** A BRFSS survey *wave* refers to a single year of data collection. This project focuses on the 2019–2023 waves, with detailed modeling on the 2022–2023 subset for more recent insights.


---


## Google Colab
Try it now with no setup:

Open **Notebook 00** first to set up the environment:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shaolinpat/brfss_diabetes_modeling/blob/main/notebooks/00_logistic_regression_all_years.ipynb)

It will:

- Clone the GitHub repo
- Install all dependencies
- Set up `brfss_diabetes` as a local package

Set verbose=True or verbose=False in the third cell to control how much diagnostic output to generate.

Once complete, open **Notebook 01**:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shaolinpat/brfss_diabetes_modeling/blob/main/notebooks/01_xgboost_2022_2023.ipynb)

Again, set verbose=True or verbose=False in the second cell to control how much diagnostic output to generate.

---

## Quick Start
_(Run each command below at the command line, not inside Python or Jupyter)_

### Run Locally with Conda

### 1. Clone this repo
```bash
git clone git@github.com:shaolinpat/brfss_diabetes_modeling.git  
cd brfss_diabetes_modeling
```

### 2. Create and activate the environment

```bash
conda env create -f environment.yml
conda activate brfss_env
bash scripts/register_kernel.sh
```

### 3. Launch the notebook
```bash
# Option 1: Run the notebooks in your default web browser
jupyter notebook notebooks/00_logistic_regression_all_years.ipynb
jupyter notebook notebooks/01_xgboost_2022_2023.ipynb

# Option 2: Open them directly in VS Code (if installed and in your PATH)
code notebooks/00_logistic_regression_all_years.ipynb
code notebooks/01_xgboost_2022_2023.ipynb
```
Again, in these Notebooks set verbose=True or verbose=False to control the amount of diagnositic output to generate. 

---

## Quick Verify

To make sure everything runs end-to-end.

_(Run the command below at the command line)_
```bash
scripts/verify_run.sh
```
--

## License

This project is licensed under the [MIT License](LICENSE).


*Built with scikit-learn 1.6 · Streamlit 1.33 · Python 3.11*