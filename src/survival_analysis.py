from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test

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

    subjects = (
        follow_up.sort_values(["ID", "TIME"])
        .groupby("ID", as_index=False)
        .last()
    )
    return subjects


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
    encoded = pd.get_dummies(
        merged,
        columns=["trt", "celltype", "priortherapy"],
        drop_first=True,
    )
    return encoded


def run_survival_analysis(df: pd.DataFrame) -> tuple[SurvivalSummary, CoxPHFitter, CoxTimeVaryingFitter]:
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
    cph = CoxPHFitter()
    cph.fit(df_wide, duration_col="TIME", event_col="Y")

    df_tv = prepare_time_varying_data(df)
    ctv = CoxTimeVaryingFitter()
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
