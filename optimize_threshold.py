import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent


def find_optimal_cutoff(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    loan_amounts: np.ndarray,
    margin_rate: float = 0.18,
    lgd_rate: float = 0.70,
) -> tuple[float, pd.DataFrame]:
  """Find the optimal PD cut-off threshold that maximizes expected portfolio profit."""
  thresholds = np.linspace(0.05, 0.50, 91)
  records = []

  for t in thresholds:
    approved = y_prob <= t
    good_approved = approved & (y_true == 0)
    bad_approved = approved & (y_true == 1)

    gross_profit = np.sum(loan_amounts[good_approved]) * margin_rate
    credit_loss = np.sum(loan_amounts[bad_approved]) * lgd_rate
    net_profit = gross_profit - credit_loss

    approval_rate = np.mean(approved) * 100
    bad_rate = (
        np.mean(y_true[approved]) * 100 if np.sum(approved) > 0 else 0.0
    )

    records.append({
        "threshold": round(float(t), 3),
        "approval_rate_%": round(float(approval_rate), 2),
        "portfolio_bad_rate_%": round(float(bad_rate), 2),
        "net_profit_mln": round(float(net_profit / 1e6), 2),
    })

  results_df = pd.DataFrame(records)
  best_row = results_df.loc[results_df["net_profit_mln"].idxmax()]
  return float(best_row["threshold"]), results_df


def main():
  parser = argparse.ArgumentParser(
      description="Optimize credit scoring cut-off thresholds."
  )
  parser.add_argument(
      "--margin",
      type=float,
      default=0.18,
      help="Net Interest Margin rate (default: 0.18)",
  )
  parser.add_argument(
      "--lgd",
      type=float,
      default=0.70,
      help="Loss Given Default rate (default: 0.70)",
  )
  args = parser.parse_args()

  models_dir = ROOT_DIR / "Models"
  oof_path = models_dir / "meta_oof_predictions.parquet"

  if not oof_path.exists():
    raise FileNotFoundError(
        f"OOF predictions not found at {oof_path}. Run train_models.py first."
    )

  oof_df = pd.read_parquet(oof_path)
  opt_cutoff, report_df = find_optimal_cutoff(
      y_true=oof_df["TARGET"].values,
      y_prob=oof_df["oof_prob"].values,
      loan_amounts=oof_df["AMT_CREDIT"].values,
      margin_rate=args.margin,
      lgd_rate=args.lgd,
  )

  print(
      f"\n=== Financial Cut-Off Optimization (Margin={args.margin:.0%},"
      f" LGD={args.lgd:.0%}) ==="
  )
  top_thresholds = report_df.sort_values(
      by="net_profit_mln", ascending=False
  ).head(5)
  print(top_thresholds.to_string(index=False))

  threshold_config = {
      "margin_rate": args.margin,
      "lgd_rate": args.lgd,
      "grade_a_max": round(opt_cutoff * 0.30, 4),
      "grade_b_max": round(opt_cutoff * 0.70, 4),
      "reject_cutoff": round(opt_cutoff, 4),
  }

  config_path = models_dir / "threshold_config.json"
  with open(config_path, "w", encoding="utf-8") as f:
    json.dump(threshold_config, f, indent=2)

  print(f"\nOptimal thresholds saved to {config_path}:")
  print(json.dumps(threshold_config, indent=2))


if __name__ == "__main__":
  main()