from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from lifelines.utils import restricted_mean_survival_time

DEFAULT_DATASET_URL = (
    "https://samatrix-data.s3.ap-south-1.amazonaws.com/Statistics-Project/veteran.csv"
)


@dataclass(frozen=True)
class SurvivalSummary:
    subjects: int
    events: int
    censored: int
    median_standard_days: float
    median_test_days: float
    logrank_statistic: float
    logrank_p_value: float
    cox_concordance: float


def prepare_subject_level_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse start/stop rows (TIME=0 entry and TIME>0 outcome) into one row
    per subject while preserving both observed events (Y=1) and right-censored
    patients (Y=0 at TIME>0).
    """
    required_cols = {"ID", "TIME", "Y", "trt", "celltype", "karno", "diagtime", "age", "priortherapy"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    follow_up = df[df["TIME"] > 0].copy()
    if follow_up.empty:
        raise ValueError("Dataset contains no follow-up rows with TIME > 0.")

    return follow_up.sort_values(["ID", "TIME"]).groupby("ID", as_index=False).last()


def prepare_time_varying_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build start-stop intervals (start=0 from baseline row, stop/event from
    follow-up row) retaining all subjects including right-censored patients.
    """
    df_start = df[df["TIME"] == 0].rename(columns={"TIME": "start"}).drop(columns=["Y"])
    df_stop = df[df["TIME"] > 0][["ID", "TIME", "Y"]].rename(
        columns={"TIME": "stop", "Y": "event"}
    )
    merged = pd.merge(df_start, df_stop, on="ID", how="inner")
    return pd.get_dummies(
        merged,
        columns=["trt", "celltype", "priortherapy"],
        drop_first=True,
    )


def compute_rmst_by_treatment(
    subjects: pd.DataFrame,
    horizon_days: float = 365.0,
) -> dict[str, float]:
    """Compute Restricted Mean Survival Time (RMST) up to horizon_days per treatment arm."""
    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive.")
    kmf = KaplanMeierFitter()
    rmst: dict[str, float] = {}
    for arm in sorted(subjects["trt"].unique()):
        sub = subjects[subjects["trt"] == arm]
        kmf.fit(sub["TIME"], event_observed=sub["Y"], label=str(arm))
        rmst[str(arm)] = float(restricted_mean_survival_time(kmf, t=horizon_days))
    return rmst


def check_proportional_hazards(
    cph: CoxPHFitter,
    df_wide: pd.DataFrame,
    alpha: float = 0.05,
) -> dict[str, dict[str, float | bool]]:
    """Run Schoenfeld residual proportional hazards test for each fitted Cox covariate."""
    ph = proportional_hazard_test(cph, df_wide, time_transform="rank")
    results: dict[str, dict[str, float | bool]] = {}
    for cov, row in ph.summary.iterrows():
        p_val = float(row["p"])
        results[str(cov)] = {
            "test_statistic": float(row["test_statistic"]),
            "p_value": p_val,
            "violates_ph": p_val < alpha,
        }
    return results


def compute_subgroup_medians(subjects: pd.DataFrame) -> list[dict[str, object]]:
    """Compute Kaplan-Meier median survival across treatment, cell type, and Karnofsky strata."""
    kmf = KaplanMeierFitter()
    rows: list[dict[str, object]] = []
    work = subjects.copy()
    work["karno_group"] = work["karno"].apply(lambda k: "karno>=60" if k >= 60 else "karno<60")

    for col in ("trt", "celltype", "karno_group"):
        for val in sorted(work[col].unique()):
            sub = work[work[col] == val]
            kmf.fit(sub["TIME"], event_observed=sub["Y"], label=str(val))
            rows.append(
                {
                    "stratum": f"{col}={val}",
                    "n": len(sub),
                    "events": int(sub["Y"].sum()),
                    "median_survival_days": float(kmf.median_survival_time_),
                }
            )
    return rows


def run_survival_analysis(
    df: pd.DataFrame,
) -> tuple[SurvivalSummary, CoxPHFitter, CoxTimeVaryingFitter]:
    """Run Kaplan-Meier, Log-Rank, CoxPH, and Time-Varying Cox on full subject data."""
    subjects = prepare_subject_level_data(df)
    kmf = KaplanMeierFitter()

    medians: dict[str, float] = {}
    for trt_group in ("standard", "test"):
        sub = subjects[subjects["trt"] == trt_group]
        kmf.fit(sub["TIME"], event_observed=sub["Y"], label=trt_group)
        medians[trt_group] = float(kmf.median_survival_time_)

    standard_grp = subjects[subjects["trt"] == "standard"]
    test_grp = subjects[subjects["trt"] == "test"]
    lr = logrank_test(
        standard_grp["TIME"],
        test_grp["TIME"],
        event_observed_A=standard_grp["Y"],
        event_observed_B=test_grp["Y"],
    )

    df_wide = pd.get_dummies(
        subjects.drop(columns=["ID"]),
        columns=["trt", "celltype", "priortherapy"],
        drop_first=True,
    )
    cph = CoxPHFitter(penalizer=0.05)
    cph.fit(df_wide, duration_col="TIME", event_col="Y")

    df_tv = prepare_time_varying_data(df)
    ctv = CoxTimeVaryingFitter(penalizer=0.05)
    ctv.fit(df_tv, id_col="ID", start_col="start", stop_col="stop", event_col="event")

    events = int(subjects["Y"].sum())
    summary = SurvivalSummary(
        subjects=len(subjects),
        events=events,
        censored=len(subjects) - events,
        median_standard_days=medians["standard"],
        median_test_days=medians["test"],
        logrank_statistic=float(lr.test_statistic),
        logrank_p_value=float(lr.p_value),
        cox_concordance=float(cph.concordance_index_),
    )
    return summary, cph, ctv


def generate_full_report(df: pd.DataFrame, horizon_days: float = 365.0) -> tuple[dict[str, object], pd.DataFrame]:
    """Produce a JSON-serializable survival report plus Cox summary DataFrame."""
    subjects = prepare_subject_level_data(df)
    summary, cph, _ = run_survival_analysis(df)
    df_wide = pd.get_dummies(
        subjects.drop(columns=["ID"]),
        columns=["trt", "celltype", "priortherapy"],
        drop_first=True,
    )
    rmst = compute_rmst_by_treatment(subjects, horizon_days=horizon_days)
    ph_checks = check_proportional_hazards(cph, df_wide)
    subgroups = compute_subgroup_medians(subjects)

    report: dict[str, object] = {
        "summary": asdict(summary),
        "rmst_days": {"horizon_days": horizon_days, "by_treatment": rmst},
        "proportional_hazards_test": ph_checks,
        "subgroups": subgroups,
    }
    return report, cph.summary.copy()
