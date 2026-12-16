"""Test the model on unseen days, then train the final one on everything."""
import json

import joblib
import pandas as pd

from config import BACKTEST_PATH, METRICS_PATH, MODEL_PATH, PRICES_PATH, ensure_directories
from features import FEATURE_COLUMNS, build_panel
from modeling import TRAIN_DAYS, backtest, fit, fit_calibration, summarise, usable, walk_forward


def main():
    ensure_directories()
    panel = build_panel(pd.read_parquet(PRICES_PATH))
    scored = walk_forward(panel)
    bt = backtest(scored)
    metrics = summarise(scored, bt)

    recent = usable(panel)
    recent = recent[recent["Date"] >= recent["Date"].max() - pd.Timedelta(days=TRAIN_DAYS)]
    model = fit(recent)
    joblib.dump({"model": model, "calibration": fit_calibration(scored), "features": FEATURE_COLUMNS}, MODEL_PATH)

    importance = pd.Series(model.feature_importances_, FEATURE_COLUMNS).nlargest(10)
    metrics.update(
        trained_at=pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
        train_rows=int(len(recent)),
        top_features={k: round(float(v), 4) for k, v in importance.items()},
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    bt.to_csv(BACKTEST_PATH, index=False, float_format="%.6f", date_format="%Y-%m-%d")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
