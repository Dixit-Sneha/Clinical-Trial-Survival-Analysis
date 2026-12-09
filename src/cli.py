from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.survival_analysis import DEFAULT_DATASET_URL, generate_full_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run clinical trial Kaplan-Meier, RMST, Log-Rank, and Cox PH analysis."
    )
    parser.add_argument("--csv", default=DEFAULT_DATASET_URL, help="Dataset path or URL")
    parser.add_argument("--tau", type=float, default=365.0, help="RMST horizon in days")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.csv)
    report, cox_df = generate_full_report(df, horizon_days=args.tau)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "survival_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    cox_df.to_csv(out_dir / "cox_summary.csv")

    s = report["summary"]
    print(f"Subjects={s['subjects']} | Events={s['events']} | Censored={s['censored']}")
    print(f"Median Survival: standard={s['median_standard_days']:.1f}d, test={s['median_test_days']:.1f}d")
    print(f"Log-Rank p-value={s['logrank_p_value']:.5f} | Cox Concordance={s['cox_concordance']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
