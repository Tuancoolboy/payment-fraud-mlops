from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def config(path: str = 'configs/train.yaml') -> dict:
    with (ROOT / path).open() as handle:
        return yaml.safe_load(handle)


def location(value: str) -> Path:
    return ROOT / value
