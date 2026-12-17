# Agribusiness ML Internship

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg?logo=python&logoColor=white)](https://python.org)
[![Tests](https://img.shields.io/badge/Tests-25%20Passed-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A four-week end-to-end machine learning project analyzing global crop yield drivers using FAO and World Bank agricultural data.

## Dataset

* **Source:** [Crop Yield Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset)
* **Original Compilers:** Food and Agriculture Organization (FAO) & World Bank Open Data
* **Domain & Scope:** Multi-country, multi-year historical agricultural records combining:
  * **Crop Yield** (`hg/ha_yield` across crop types `Item` and countries `Area`)
  * **Pesticide Usage** (`pesticides_tonnes`)
  * **Rainfall** (`average_rain_fall_mm_per_year`)
  * **Temperature** (`avg_temp` in °C)
* **Expected Raw Files in `data/raw/`:** `yield_df.csv` (and/or individual source tables: `yield.csv`, `pesticides.csv`, `rainfall.csv`, `temp.csv`).

## Project Structure

* `data/raw/`: Original downloaded Kaggle CSV files. **Read-only — never modify or overwrite these files.**
* `data/interim/`: Intermediate merged, deduplicated, or partially transformed datasets.
* `data/processed/`: Final cleaned datasets (`cleaned_crop_yield.csv`) ready for EDA and ML modeling.
* `docs/`: Public project documentation and milestone progress summaries.
* `notebooks/`: Weekly exploratory and prototyping notebooks (`01_week1_cleaning.ipynb`, `02_week2_eda.ipynb`, `03_week3_modelling.ipynb`, `04_week4_findings.ipynb`).
* `src/`: Reusable, modular Python scripts for data preprocessing, visualization, modeling, and `.docx` report generation.
* `reports/`: Final weekly `.docx` deliverables (`week1_report.docx` – `week4_report.docx`) and high-resolution saved charts (`reports/figures/`).
* `tests/`: Automated `pytest` unit tests validating data schemas, cleaning logic, and model pipelines.
* `week Objective/`: Markdown specification files defining each week's tasks, constraints, and evaluation criteria.

## Environment & Setup

This project uses [uv](https://docs.astral.sh/uv/) with **Python 3.11.18**:

```bash
uv venv --python 3.11.18
uv sync
```

## Verification

```bash
uv run pytest
uv run mypy
uv run flake8
```
