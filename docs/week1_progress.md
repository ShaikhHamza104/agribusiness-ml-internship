# Week 1 Progress & Documentation Summary

**Project:** `agribusiness-ml-internship`  
**Role:** Machine Learning Data Analyst Intern  
**Repository:** `https://github.com/ShaikhHamza104/agribusiness-ml-internship.git`  
**Outputs:** `data/processed/cleaned_crop_yield.csv` & `reports/week1_report.docx`

---

## Part 1: Week 1 Milestone Checklist (Phase-Based)

### Phase 1: Environment Setup & Dataset Selection (`Done`)
* [x] Set up Python `3.11.18` environment with `uv` (`pyproject.toml`, `uv.lock`), including `pandas-stubs`, `scikit-learn`, `scipy`, `python-docx`, `pytest`, `mypy`, and `flake8`.
* [x] Organize clean project folders (`data/raw/`, `data/interim/`, `data/processed/`, `src/`, `tests/`, `notebooks/`, `reports/`, `docs/`) and configure `.gitignore` to keep local-only configs, secrets, and `dist/` build artifacts out of GitHub.
* [x] Place raw Kaggle CSVs into `data/raw/` (`pesticides.csv`, `rainfall.csv`, `temp.csv`, `yield.csv`, `yield_df.csv`) under strict read-only rules.
* [x] Connect GitHub remote `origin` (`https://github.com/ShaikhHamza104/agribusiness-ml-internship.git`).

### Phase 2: Raw Data Audit & Per-Table Cleaning (`Done`)
* [x] Audit shapes, dtypes, nulls, and duplicate keys across all 5 raw CSV files in `notebooks/01_week1_cleaning.ipynb`.
* [x] Prove that `yield_df.csv` (`28,242 × 8`) only contains `13,130` unique `(area, item, year)` keys (all already present in `yield.csv`) alongside `2,310` duplicates and multi-station temperature fan-out, so we rebuilt directly from the 4 raw source tables.
* [x] Implement `read_csv()`, `standardize_data()`, `clean_pesticides()`, `clean_rainfall()`, `clean_temperature()`, and `clean_yield()` in `src/data_cleaning.py` with the 31-country `AREA_MAPPING` lookup.

### Phase 3: Panel Merging, Validation & Code Quality (`Done`)
* [x] Merge all 4 cleaned tables on `(area, year)` via `build_master_panel()` and `run_pipeline()`, saving `data/processed/cleaned_crop_yield.csv` (`15,794` rows × `7` columns, `119` countries, `10` crops, `1990–2013`, `0` nulls, `0` duplicates).
* [x] Enforce fail-fast `ValueError`/`KeyError`/`FileNotFoundError` validation, structured `logging`, explicit `.copy()` non-mutation, Google-style docstrings, and pass `uv run flake8` + `uv run mypy`.

### Phase 4: Outliers, Scaling Readiness, Summary Stats & Unit Tests (`Done`)
* [x] Implement `summarize_per_crop_outliers()`, `summarize_numeric_features()`, and `summarize_scaling_comparison()` in `src/data_cleaning.py`.
* [x] Verify per-crop `1.5*IQR` bounds (`476` flagged rows / `3.0%` per crop vs. `1,013` / `6.4%` globally) and retain valid real-world extremes (e.g., Belgium/New Zealand potato yields, China Mainland pesticide totals).
* [x] Verify `StandardScaler` and `MinMaxScaler` readiness while keeping `cleaned_crop_yield.csv` unscaled for Week 2 EDA and leakage-free Week 3 `Pipeline` modeling.
* [x] Write 17 unit tests in `tests/test_data_cleaning.py` and pass `uv run pytest` (`17 passed`).

### Phase 5: Technical Report Generation (`Done`)
* [x] Build reusable `python-docx` report helpers in `src/utils.py`.
* [x] Create `src/week1_report.py` and generate `reports/week1_report.docx` (`31` paragraphs, `6` tables) covering methodology, raw-vs-cleaned audit, challenges & solutions, per-crop outliers, scaling readiness, descriptive statistics, and cleaned dataset sample.

### Phase 6: Final Repo Check & Push to GitHub (`Done`)
* [x] Update `README.md` notebook/folder references (`docs/`, `01_week1_cleaning.ipynb`–`04_week4_findings.ipynb`) and fix closing code block.
* [x] Skip placeholder `week2`–`week4` `.docx` files until those weeks are generated.
* [x] Run final `uv run pytest && uv run mypy && uv run flake8` check and verify `git status`.
* [x] Commit and push completed Week 1 deliverables (`src/`, `tests/`, `notebooks/`, `data/processed/`, `reports/week1_report.docx`, `docs/week1_progress.md`) to `origin/main`.

---

## Part 2: Week 1 Documentation Q&A (Questions 1–9)

### 1) First Task Focus
My first task as a Machine Learning Data Analyst intern is **data collection, cleaning, preprocessing, and technical documentation**—turning messy raw agribusiness tables into a validated dataset ready for Week 2 exploration and Week 3 modeling.

### 2) Public Dataset Selected & Why
I chose the **Crop Yield Prediction Dataset** on Kaggle (`patelris/crop-yield-prediction-dataset`), which combines real-world open data from:
* **FAOSTAT:** `yield.csv` (`56,717 × 12`) and `pesticides.csv` (`4,349 × 7`).
* **World Bank Open Data:** `rainfall.csv` (`6,727 × 3`).
* **Berkeley Earth:** `temp.csv` (`71,311 × 3`).
* **Pre-merged comparison table:** `yield_df.csv` (`28,242 × 8`).

**Why this dataset:** Reconciling 4 separate raw tables instead of relying on one pre-merged file demonstrates real multi-source data engineering (fixing country-name mismatches, disguised missing markers, and join fan-out).

### 3) Agribusiness Topics & Variables Covered
The dataset covers **global crop yields and climate/agricultural drivers** across `119` countries from `1990–2013`:
* **Crop Yield (`hg/ha_yield`):** Harvest yield across `10` crops (`cassava`, `maize`, `plantains and others`, `potatoes`, `rice, paddy`, `sorghum`, `soybeans`, `sweet potatoes`, `wheat`, `yams`).
* **Pesticide Usage (`pesticides_tonnes`):** National active-ingredient pesticide consumption in tonnes.
* **Weather Patterns:** Annual rainfall (`average_rain_fall_mm_per_year` in mm/year) and average temperature (`avg_temp` in °C).

### 4) Cleaning & Preprocessing Workflow Implemented
1. Audited each raw CSV in `data/raw/` without modifying original files.
2. Standardized headers to lowercase `snake_case` and trimmed/lowercased text values (`standardize_data`) using `.copy()`.
3. Cleaned each source table independently (`clean_pesticides`, `clean_rainfall`, `clean_temperature`, `clean_yield`) and aligned `31` mismatched country names via `AREA_MAPPING`.
4. Aggregated `rainfall.csv` and `temp.csv` to unique `(area, year)` keys and inner-joined all 4 tables with `validate="many_to_one"`, saving `data/processed/cleaned_crop_yield.csv` (`15,794 × 7`, `+2,664` rows / `+20.3%` over `yield_df.csv`).

### 5) Missing Values, Duplicates, Outliers & Normalization
* **Missing Values:** Coerced `'..'` strings (`5` in `Bahamas` `1985–1991`, `1` in `Monaco` `1985`) alongside `774` blank rainfall rows (`780` total across `25` empty territories and `Bahamas`) and dropped them; dropped `2` isolated `0.0` pesticide rows (`1994`) and `8` yields `<= 0`; cleared `1,377` pre-1990 temperature nulls by filtering `1990+`.
* **Duplicates:** Removed `6,958` exact duplicates in `temp.csv`, averaged multi-station readings per `(area, year)`, and avoided `yield_df.csv`'s `2,310` duplicates and station fan-out (`0` duplicate keys in the final table).
* **Outliers:** Evaluated `1.5*IQR` outliers **per crop (`item`)** (`476` rows / `3.0%` vs. `1,013` / `6.4%` globally) and retained valid agricultural extremes rather than artificially clipping top-producing countries.
* **Normalization / Scaling:** Verified `StandardScaler` and `MinMaxScaler` behavior via `summarize_scaling_comparison()`, while keeping `cleaned_crop_yield.csv` in real units so Week 2 EDA stays readable and Week 3 fits scalers strictly inside a `Pipeline` after `train_test_split`.

### 6) Key Challenges & How They Were Resolved
* **Incomplete `yield_df.csv`:** Rebuilt from the 4 raw tables, expanding coverage from `101` to `119` countries and recovering `+2,664` unique rows.
* **Country Name Mismatches:** Mapped `31` World Bank/Berkeley Earth names (e.g., `'china'` → `'china, mainland'`, `'united states'` → `'united states of america'`) to FAOSTAT names.
* **Hidden Nulls & Messy Headers:** Stripped leading spaces (`' Area'`), coerced `'..'` strings, and masked `<= 0` placeholders.
* **Multi-Station Fan-Out:** Aggregated temperature readings per `(area, year)` and enforced `validate="many_to_one"`.

### 7) Statistical Summary (`cleaned_crop_yield.csv`, `n = 15,794`)

| Feature | Mean | Median (50%) | Std Dev | Min | Max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `year` | `2001.63` | `2001.00` | `7.02` | `1990.00` | `2013.00` |
| `hg/ha_yield` | `69,310.80` | `39,361.00` | `77,059.13` | `50.00` | `501,412.00` |
| `average_rain_fall_mm_per_year` | `1,149.23` | `1,083.00` | `715.57` | `51.00` | `3,240.00` |
| `pesticides_tonnes` | `32,882.40` | `2,414.51` | `153,718.62` | `0.04` | `1,806,000.00` |
| `avg_temp` | `19.57` | `20.48` | `6.86` | `1.30` | `30.42` |

### 8) Final Deliverable
**`reports/week1_report.docx`** generated programmatically via `src/week1_report.py` and `src/utils.py`, containing the methodology, raw-vs-cleaned audit table, challenges & solutions, per-crop outlier analysis, scaling check, statistical summary, and first 15 rows of `data/processed/cleaned_crop_yield.csv`.

### 9) Alignment with Evaluation Criteria
* **Dataset Complexity:** Reconciles 4 messy multi-source tables (`FAOSTAT`, `World Bank`, `Berkeley Earth`) rather than relying on `yield_df.csv`.
* **Thoroughness of Cleaning:** Modular `src/` code passing `uv run pytest` (`17 passed`), `uv run mypy` (`0` errors), and `uv run flake8` (`0` errors).
* **Clarity of Report:** Concise milestone log, plain-English notebook (`notebooks/01_week1_cleaning.ipynb`), and structured Word report (`reports/week1_report.docx`).
