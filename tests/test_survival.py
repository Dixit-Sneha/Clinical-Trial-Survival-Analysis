from __future__ import annotations

import pandas as pd
import pytest

from src.survival_analysis import (
    prepare_subject_level_data,
    prepare_time_varying_data,
    run_survival_analysis,
)


def _synthetic_trial_df() -> pd.DataFrame:
    rows = []
    # Include both observed events (Y=1) and right-censored subjects (Y=0 at TIME>0)
    subjects = [
        (1, 72, 1, "standard", "squamous", 60, 7, 69, "no"),
        (2, 411, 1, "standard", "squamous", 70, 5, 64, "yes"),
        (3, 180, 0, "standard", "large", 80, 4, 55, "no"),
        (4, 95, 1, "standard", "adeno", 50, 9, 62, "no"),
        (5, 220, 0, "standard", "smallcell", 75, 6, 58, "yes"),
        (6, 52, 1, "test", "squamous", 40, 10, 61, "no"),
        (7, 133, 1, "test", "large", 75, 3, 65, "no"),
        (8, 300, 0, "test", "large", 85, 2, 50, "no"),
        (9, 43, 1, "test", "smallcell", 30, 11, 49, "yes"),
        (10, 111, 1, "test", "adeno", 60, 5, 64, "no"),
    ]
    for sid, stop, y, trt, cell, karno, diag, age, prior in subjects:
        rows.append(
            {
                "ID": sid,
                "TIME": 0,
                "Y": 0,
                "trt": trt,
                "celltype": cell,
                "karno": karno,
                "diagtime": diag,
                "age": age,
                "priortherapy": prior,
            }
        )
        rows.append(
            {
                "ID": sid,
                "TIME": stop,
                "Y": y,
                "trt": trt,
                "celltype": cell,
                "karno": karno,
                "diagtime": diag,
                "age": age,
                "priortherapy": prior,
            }
        )
    return pd.DataFrame(rows)


def test_prepare_subject_level_data_retains_censored_subjects() -> None:
    df = _synthetic_trial_df()
    subjects = prepare_subject_level_data(df)
    assert len(subjects) == 10
    assert int(subjects["Y"].sum()) == 7
    assert int((subjects["Y"] == 0).sum()) == 3


def test_prepare_time_varying_data_excludes_duplicate_baseline_events() -> None:
    df = _synthetic_trial_df()
    tv = prepare_time_varying_data(df)
    assert len(tv) == 10
    assert (tv["start"] == 0).all()
    assert (tv["stop"] > 0).all()
    assert int(tv["event"].sum()) == 7


def test_run_survival_analysis_excludes_id_covariate() -> None:
    df = _synthetic_trial_df()
    summary, cph, _ = run_survival_analysis(df)
    assert summary.subjects == 10
    assert summary.events == 7
    assert summary.censored == 3
    assert "ID" not in cph.params_.index
    assert 0.0 <= summary.logrank_p_value <= 1.0


def test_missing_columns_raises_value_error() -> None:
    with pytest.raises(ValueError):
        prepare_subject_level_data(pd.DataFrame({"ID": [1], "TIME": [10]}))
