"""Pre-registered cost arithmetic — the only place cost math lives."""
from __future__ import annotations
from pathlib import Path
import yaml


def load_costs(path: str | Path = "config/costs.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def funding_drag(h: int, costs: dict) -> float:
    return costs["funding_avg_per_8h"] * h / costs["funding_bars_per_8h"]


def round_trip_cost(h: int, costs: dict) -> float:
    return costs["round_trip_fixed"] + funding_drag(h, costs)


def theta_economic(h: int, costs: dict) -> float:
    return 2.0 * round_trip_cost(h, costs)


def net_trade_return(r_h: float, h: int, side: int, costs: dict) -> float:
    """Net realized return of a trade. `side`=+1 long, -1 short.
    gross = side * r_h ; fixed round-trip always paid ; funding sign-aware
    (a long PAYS positive funding, a short RECEIVES it)."""
    gross = side * r_h
    return gross - costs["round_trip_fixed"] - side * funding_drag(h, costs)
