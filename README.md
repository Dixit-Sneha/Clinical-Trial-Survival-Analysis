# Clinical Trial Survival Analysis

A Python survival analysis project analyzing the VA Lung Cancer clinical trial dataset (`veteran.csv`, 137 patients across 274 start-stop rows) using Kaplan-Meier estimation, Log-Rank hypothesis testing, Cox Proportional Hazards regression, and Time-Varying Cox modeling.

## Project Overview

The analysis evaluates treatment outcomes between `standard` and `test` therapies while properly retaining right-censored patients (`128` observed events and `9` right-censored subjects) and modeling clinical covariates (`karno`, `diagtime`, `age`, `trt`, `celltype`, `priortherapy`).

## Key Findings (Full 137-Subject Cohort)

- **Kaplan-Meier Median Survival:**
  - `standard` treatment: **103.0 days**
  - `test` treatment: **52.0 days**
- **Log-Rank Test:** `test_statistic = 0.0082`, `p = 0.92773` (no statistically significant difference between overall treatment survival curves at `alpha = 0.05`).
- **Cox Proportional Hazards (`CoxPHFitter`, `n = 137`, `events = 128`, patient `ID` excluded):**
  - **Concordance:** `0.74` (`0.7360`)
  - Strongest covariates: Karnofsky score (`karno`, `p < 0.0001`), squamous cell type (`p < 0.0001`), and large cell type (`p = 0.0087`).
- **Time-Varying Cox (`CoxTimeVaryingFitter`):** Fitted across `137` subjects, `137` start-stop intervals, and `128` events.

## Tech Stack

- **Python 3.12+**
- **Pandas & NumPy** for subject-level and start-stop interval preparation
- **Lifelines** for Kaplan-Meier, Log-Rank, `CoxPHFitter`, and `CoxTimeVaryingFitter`
- **Matplotlib** for survival curves and hazard coefficient plots
- **Pytest & Ruff** for automated verification

## Project Structure

```text
Clinical-Trial-Survival-Analysis-for-Treatment-Efficiancy/
├── .github/workflows/ci.yml              # Ruff lint and pytest CI
├── src/survival_analysis.py              # Subject collapsing, interval prep, and survival models
├── tests/test_survival.py                # Unit tests verifying censoring retention and Cox features
├── Sneha_Dixit_Clinical_Trial.ipynb      # Interactive survival analysis notebook
├── requirements.txt
└── README.md
```

## Setup & Verification

```bash
python -m venv .venv
# Activate virtual environment, then:
pip install -r requirements.txt pytest ruff
ruff check src/ tests/
pytest tests/ -v
```

To run the notebook:

```bash
jupyter notebook Sneha_Dixit_Clinical_Trial.ipynb
```
