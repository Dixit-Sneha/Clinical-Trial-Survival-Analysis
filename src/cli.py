from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lifelines import KaplanMeierFitter

from src.survival_analysis import (
    DEFAULT_DATASET_URL,
    generate_full_report,
    prepare_subject_level_data,
    run_survival_analysis,
)


def export_visuals(df: pd.DataFrame, visuals_dir: Path) -> None:
    """Save Kaplan-Meier treatment survival curves and Cox PH log(HR) forest plot."""
    visuals_dir.mkdir(parents=True, exist_ok=True)
    subjects = prepare_subject_level_data(df)
    _, cph, _ = run_survival_analysis(df)

    # 1. Kaplan-Meier Survival Curves by Treatment Arm
    fig1, ax1 = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    kmf = KaplanMeierFitter()
    colors = {"standard": "#171715", "test": "#a8432a"}
    for arm in ("standard", "test"):
        sub = subjects[subjects["trt"] == arm]
        if sub.empty:
            continue
        kmf.fit(sub["TIME"], event_observed=sub["Y"], label=f"{arm.title()} (n={len(sub)})")
        kmf.plot_survival_function(ax=ax1, color=colors.get(arm, "#2563eb"), ci_alpha=0.16)
    ax1.set_title("Kaplan-Meier Survival Curves by Treatment Arm")
    ax1.set_xlabel("Follow-up Time (days)")
    ax1.set_ylabel("Survival Probability")
    ax1.grid(alpha=0.25)
    fig1.tight_layout()
    fig1.savefig(visuals_dir / "kaplan_meier_by_treatment.png", bbox_inches="tight")
    plt.close(fig1)

    # 2. Cox Proportional Hazards Coefficients
    fig2, ax2 = plt.subplots(figsize=(9.0, 4.8), dpi=150)
    cph.plot(ax=ax2)
    ax2.set_title("Cox Proportional Hazards Log Hazard Ratios (95% CI)")
    ax2.grid(alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(visuals_dir / "cox_coefficients.png", bbox_inches="tight")
    plt.close(fig2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run clinical trial Kaplan-Meier, RMST, Log-Rank, and Cox PH analysis."
    )
    parser.add_argument("--csv", default=DEFAULT_DATASET_URL, help="Dataset path or URL")
    parser.add_argument("--tau", type=float, default=365.0, help="RMST horizon in days")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--visuals-dir", default="visuals")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.csv)
    report, cox_df = generate_full_report(df, horizon_days=args.tau)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "survival_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    cox_df.to_csv(out_dir / "cox_summary.csv")

    if args.visuals_dir:
        export_visuals(df, Path(args.visuals_dir))

    s = report["summary"]
    print(f"Subjects={s['subjects']} | Events={s['events']} | Censored={s['censored']}")
    print(f"Median Survival: standard={s['median_standard_days']:.1f}d, test={s['median_test_days']:.1f}d")
    print(f"Log-Rank p-value={s['logrank_p_value']:.5f} | Cox Concordance={s['cox_concordance']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
