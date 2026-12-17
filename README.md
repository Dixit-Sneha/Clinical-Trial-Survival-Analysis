# Clinical Trial Survival Analysis

An installable Python biostatistics and survival modeling package analyzing the VA Lung Cancer clinical trial dataset (`veteran.csv`, 137 patients across 274 start-stop rows) using Kaplan-Meier estimation, Restricted Mean Survival Time (RMST), Log-Rank testing, Cox Proportional Hazards regression with Schoenfeld PH assumption diagnostics, and Time-Varying Cox modeling.

## Key Capabilities

- **Censoring-Safe Data Preparation**: Collapses baseline (`TIME=0`) and follow-up (`TIME>0`) records while retaining all `9` right-censored patients (`137` total subjects, `128` observed events).
- **Non-Parametric & Subgroup Survival**: Kaplan-Meier median survival curves overall and across treatment, histology (`celltype`), and Karnofsky (`karno`) strata, plus **Restricted Mean Survival Time (RMST)**.
- **Semi-Parametric Regression & Diagnostics**: `CoxPHFitter` (with patient `ID` excluded), **Schoenfeld residual proportional hazards testing** (`proportional_hazard_test`), and `CoxTimeVaryingFitter`.
- **Reproducible CLI Pipeline (`clinical-survival`)**: Exports structured JSON (`survival_report.json`) and Cox hazard coefficient tables (`cox_summary.csv`).

## Verified Findings (Full 137-Subject Cohort)

- **Kaplan-Meier Median Survival:** `standard` = **103.0 days**, `test` = **52.0 days**
- **Log-Rank Test:** `test_statistic = 0.0082`, `p = 0.92773`
- **Cox Proportional Hazards (`n = 137`, `events = 128`, L2 `penalizer = 0.05`):** Concordance `0.74` (`0.7392`); regularized fit prevents collinear/complete-separation convergence issues while preserving risk factor rankings (`karno`, `celltype_squamous`, `celltype_large`)
- **Time-Varying Cox:** `137` subjects, `137` periods, `128` events

## Project Structure

```text
Clinical-Trial-Survival-Analysis/
├── .github/workflows/ci.yml              # Ruff lint and pytest CI
├── src/
│   ├── survival_analysis.py              # KM, RMST, Log-Rank, CoxPH, Schoenfeld PH, Time-Varying Cox
│   └── cli.py                            # CLI pipeline generating JSON/CSV reports and KM/Cox visuals
├── tests/test_survival.py                # Unit and CLI tests
├── visuals/                              # Generated Kaplan-Meier and Cox hazard-ratio charts
├── Sneha_Dixit_Clinical_Trial.ipynb      # Interactive survival notebook
├── pyproject.toml                        # Installable package & tool config
├── requirements.txt
```

## Installation & Usage

```bash
python -m venv .venv
# Activate virtual environment, then:
pip install -e . pytest ruff

# Run CLI report
python -m src.cli --tau 365 --output-dir outputs --visuals-dir visuals

# Verify code quality and tests
ruff check src/ tests/
python -m pytest tests/ -v
```

## Visuals

![Kaplan-Meier Survival Curves by Treatment Arm](visuals/kaplan_meier_by_treatment.png)

![Regularized Cox Proportional Hazards Log-Hazard Coefficients](visuals/cox_coefficients.png)
