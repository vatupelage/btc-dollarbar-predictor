"""Load pre-registered parameters. Single source of truth for config."""
from pathlib import Path
import yaml

_DEFAULT = "config/params.yaml"


def load_params(path: str = _DEFAULT) -> dict:
    with open(Path(path)) as f:
        return yaml.safe_load(f)


PARAMS = load_params() if Path(_DEFAULT).exists() else {}
