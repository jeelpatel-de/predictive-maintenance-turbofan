"""Load the NASA C-MAPSS turbofan datasets and build the remaining-useful-life target.

Each row is one engine at one operating cycle (one flight): 3 operating settings + 21 sensors.
Training engines run until failure. Test engines stop some time before failure, and NASA gives
their true remaining useful life (RUL) at the last recorded cycle.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SUBSET_INFO = {
    "FD001": {"conditions": 1, "fault_modes": "HPC degradation"},
    "FD002": {"conditions": 6, "fault_modes": "HPC degradation"},
    "FD003": {"conditions": 1, "fault_modes": "HPC + fan degradation"},
    "FD004": {"conditions": 6, "fault_modes": "HPC + fan degradation"},
}

OP_COLS = ["op1", "op2", "op3"]  # altitude (kft), Mach number, throttle resolver angle
ALL_SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *OP_COLS, *ALL_SENSORS]

# Sensors s1, s5, s6, s10, s16, s18, s19 only reflect the operating condition, not wear:
# they are constant within a flight regime, so they carry no degradation information.
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]

# A healthy engine shows no sign of its exact remaining life, so the target is capped
# ("piece-wise linear" degradation model, standard in the C-MAPSS literature).
RUL_CAP = 125


def _find(data_dir: Path, name: str) -> Path:
    """Data is stored gzip-compressed in the repo; plain .txt files (as NASA ships them) also work."""
    for candidate in (data_dir / f"{name}.txt.gz", data_dir / f"{name}.txt"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{name}.txt(.gz) not found in {data_dir}. See data/README.md.")


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(COLUMNS)]
    df.columns = COLUMNS
    return df


def load_subset(subset: str, data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) for one subset, both with true RUL for every cycle.

    Test RUL per cycle = NASA's RUL at the last cycle + cycles remaining until that last cycle.
    """
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}, expected one of {SUBSETS}")
    train = _read(_find(data_dir, f"train_{subset}"))
    test = _read(_find(data_dir, f"test_{subset}"))
    rul_last = pd.read_csv(_find(data_dir, f"RUL_{subset}"), header=None)[0].to_numpy()

    train["rul"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
    last_cycle = test.groupby("unit")["cycle"].transform("max")
    test["rul"] = rul_last[test["unit"].to_numpy() - 1] + (last_cycle - test["cycle"])

    return _finish(train, subset), _finish(test, subset)


def _finish(df: pd.DataFrame, subset: str) -> pd.DataFrame:
    df = df.assign(subset=subset, engine_id=subset + "-" + df["unit"].astype(str).str.zfill(3),
                   rul_capped=df["rul"].clip(upper=RUL_CAP))
    return df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def load_all(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All four subsets stacked: 709 training engines and 707 test engines."""
    parts = [load_subset(s, data_dir) for s in SUBSETS]
    train = pd.concat([p[0] for p in parts], ignore_index=True)
    test = pd.concat([p[1] for p in parts], ignore_index=True)
    return train, test


def last_cycles(df: pd.DataFrame) -> pd.DataFrame:
    """One row per engine: its last recorded cycle (the point NASA scores test predictions on)."""
    return df.groupby("engine_id", sort=True).tail(1).reset_index(drop=True)


def engine_lives(train: pd.DataFrame) -> pd.Series:
    return train.groupby("engine_id")["cycle"].max()

