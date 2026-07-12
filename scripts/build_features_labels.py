"""Build the causal feature matrix + fixed-horizon labels and emit both reports."""
from pathlib import Path
import pandas as pd
from src.config import load_params
from src.costs import load_costs
from src.features import build_features
from src.labels import build_labels
from src.splits import walk_forward_folds, write_fold_boundaries
from src.validate import write_features_report, write_labels_report


def main() -> None:
    p = load_params(); costs = load_costs()
    bars = pd.read_parquet(Path(p["bars_dir"]) / f"{p['symbol']}-{p['interval']}.parquet")

    feats = build_features(bars, p)
    labels = build_labels(bars, p, costs)

    feat_dir = Path("data/features"); feat_dir.mkdir(parents=True, exist_ok=True)
    lab_dir = Path("data/labels"); lab_dir.mkdir(parents=True, exist_ok=True)
    fpath = feat_dir / f"{p['symbol']}-{p['interval']}-features.parquet"
    lpath = lab_dir / f"{p['symbol']}-{p['interval']}-labels.parquet"
    feats.to_parquet(fpath, index=False)
    labels.to_parquet(lpath, index=False)

    s = p["splits"]; hb = p["heldout"]["start_ms"]
    folds = walk_forward_folds(bars["open_time"].to_numpy(), hb,
                               k_folds=s["k_folds"], val_block_bars=s["val_block_bars"],
                               purge_bars=s["purge_bars"], embargo_bars=s["embargo_bars"])
    fb = write_fold_boundaries(bars["open_time"].to_numpy(), folds, p["reports_dir"])
    fr = write_features_report(feats, p["reports_dir"])
    lr = write_labels_report(labels, p, p["reports_dir"])
    print(f"wrote {fpath}\nwrote {lpath}\nwrote {fb}\nwrote {fr}\nwrote {lr}")


if __name__ == "__main__":
    main()
