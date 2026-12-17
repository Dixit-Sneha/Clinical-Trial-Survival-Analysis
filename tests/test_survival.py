from __future__ import annotations

import json
import pathlib

import pandas as pd
import pytest

from src.cli import main as cli_main
from src.survival_analysis import (
    check_proportional_hazards,
    compute_rmst_by_treatment,
    compute_subgroup_medians,
    prepare_subject_level_data,
    prepare_time_varying_data,
    run_survival_analysis,
)


def _synthetic_trial_df() -> pd.DataFrame:
    rows = []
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


def test_rmst_subgroups_and_ph_diagnostics() -> None:
    df = _synthetic_trial_df()
    subjects = prepare_subject_level_data(df)
    rmst = compute_rmst_by_treatment(subjects, horizon_days=200.0)
    assert 0.0 < rmst["standard"] <= 200.0
    assert 0.0 < rmst["test"] <= 200.0

    subgroups = compute_subgroup_medians(subjects)
    assert any(row["stratum"] == "trt=standard" for row in subgroups)
    assert any(row["stratum"] == "karno_group=karno>=60" for row in subgroups)

    summary, cph, _ = run_survival_analysis(df)
    assert "ID" not in cph.params_.index
    assert summary.subjects == 10

    df_wide = pd.get_dummies(
        subjects.drop(columns=["ID"]),
        columns=["trt", "celltype", "priortherapy"],
        drop_first=True,
    )
    ph = check_proportional_hazards(cph, df_wide)
    assert "karno" in ph


def test_cli_generates_json_and_csv_reports(tmp_path: pathlib.Path) -> None:
    csv_file = tmp_path / "trial.csv"
    _synthetic_trial_df().to_csv(csv_file, index=False)
    out_dir = tmp_path / "out"
    vis_dir = tmp_path / "visuals"

    rc = cli_main(
        [
            "--csv",
            str(csv_file),
            "--tau",
            "200",
            "--output-dir",
            str(out_dir),
            "--visuals-dir",
            str(vis_dir),
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "survival_report.json").read_text(encoding="utf-8"))
    assert report["summary"]["subjects"] == 10
    assert (out_dir / "cox_summary.csv").exists()
    assert (vis_dir / "kaplan_meier_by_treatment.png").exists()
    assert (vis_dir / "cox_coefficients.png").exists()


def test_missing_columns_raises_value_error() -> None:
    with pytest.raises(ValueError):
        prepare_subject_level_data(pd.DataFrame({"ID": [1], "TIME": [10]}))
