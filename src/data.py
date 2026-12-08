"""Dataset downloading, loading, and descriptive inspection utilities."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import pandas as pd
from sklearn.datasets import fetch_california_housing, fetch_openml

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
METRICS_DIR = ROOT_DIR / "results" / "metrics"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata describing one benchmark regression dataset."""

    key: str
    display_name: str
    short_name: str
    raw_filename: str
    target_col: str
    target_label: str
    unit: str
    drop_cols: tuple[str, ...] = ()
    upper_censoring: float | None = None


DATASET_SPECS: dict[str, DatasetSpec] = {
    "concrete": DatasetSpec(
        key="concrete",
        display_name="Concrete Compressive Strength (UCI)",
        short_name="Concrete Strength",
        raw_filename="concrete_compressive_strength.csv",
        target_col="Concrete_compressive_strength",
        target_label="Compressive Strength (MPa)",
        unit="MPa",
    ),
    "energy": DatasetSpec(
        key="energy",
        display_name="Energy Efficiency (UCI)",
        short_name="Energy Efficiency",
        raw_filename="energy_efficiency.csv",
        target_col="Y1",
        target_label="Heating Load (kWh/m²)",
        unit="kWh/m²",
        drop_cols=("Y2",),
    ),
    "california": DatasetSpec(
        key="california",
        display_name="California Housing (scikit-learn)",
        short_name="California Housing",
        raw_filename="california_housing.csv",
        target_col="MedHouseVal",
        target_label="Median House Value ($100k)",
        unit="$100k",
        upper_censoring=5.0,
    ),
}

DATASET_ORDER: tuple[str, ...] = ("concrete", "energy", "california")

_UCI_CONCRETE_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
)
_UCI_ENERGY_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/242/energy+efficiency.zip"
)

_CONCRETE_COLUMNS = [
    "Cement",
    "Blast Furnace Slag",
    "Fly Ash",
    "Water",
    "Superplasticizer",
    "Coarse Aggregate",
    "Fine Aggregate",
    "Age",
    "Concrete_compressive_strength",
]

_ENERGY_COLUMNS = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "Y1", "Y2"]


def get_dataset_spec(dataset_key: str) -> DatasetSpec:
    """Return the DatasetSpec for a supported dataset key."""
    if dataset_key not in DATASET_SPECS:
        supported = ", ".join(DATASET_SPECS)
        raise ValueError(f"Unknown dataset '{dataset_key}'. Expected one of: {supported}")
    return DATASET_SPECS[dataset_key]


def save_dataset(df: pd.DataFrame, filename: str) -> Path:
    """Persist a dataset DataFrame as CSV inside data/raw/."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DATA_DIR / filename
    df.to_csv(path, index=False)
    return path


def _read_excel_from_uci_zip(url: str, expected_ext: str) -> pd.DataFrame:
    """Download a UCI zip archive and read its spreadsheet into a DataFrame."""
    with urlopen(url, timeout=30) as response:
        archive_bytes = response.read()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        matches = [name for name in zf.namelist() if name.lower().endswith(expected_ext)]
        if not matches:
            raise FileNotFoundError(f"No '{expected_ext}' file found in UCI archive: {url}")
        with zf.open(matches[0]) as fh:
            return pd.read_excel(io.BytesIO(fh.read()))


def download_concrete_strength(force: bool = False) -> Path:
    """Ensure Concrete Compressive Strength CSV exists in data/raw/."""
    spec = DATASET_SPECS["concrete"]
    path = RAW_DATA_DIR / spec.raw_filename
    if path.exists() and not force:
        return path

    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=165)
        df = dataset.data.features.copy()
        df[spec.target_col] = dataset.data.targets.iloc[:, 0]
    except Exception:
        try:
            df = _read_excel_from_uci_zip(_UCI_CONCRETE_ZIP_URL, ".xls")
            df.columns = _CONCRETE_COLUMNS
        except Exception:
            openml = fetch_openml(data_id=4353, as_frame=True)
            df = openml.frame.copy()
            df.columns = _CONCRETE_COLUMNS

    return save_dataset(df, spec.raw_filename)


def download_energy_efficiency(force: bool = False) -> Path:
    """Ensure Energy Efficiency CSV exists in data/raw/."""
    spec = DATASET_SPECS["energy"]
    path = RAW_DATA_DIR / spec.raw_filename
    if path.exists() and not force:
        return path

    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=242)
        df = dataset.data.features.copy()
        df = df.join(dataset.data.targets)
    except Exception:
        df = _read_excel_from_uci_zip(_UCI_ENERGY_ZIP_URL, ".xlsx")
        df = df.dropna(how="all", axis=0).dropna(how="all", axis=1)
        df.columns = _ENERGY_COLUMNS

    return save_dataset(df, spec.raw_filename)


def download_california_housing(force: bool = False) -> Path:
    """Ensure California Housing CSV exists in data/raw/."""
    spec = DATASET_SPECS["california"]
    path = RAW_DATA_DIR / spec.raw_filename
    if path.exists() and not force:
        return path

    dataset = fetch_california_housing(as_frame=True)
    return save_dataset(dataset.frame, spec.raw_filename)


def download_all_datasets(force: bool = False) -> dict[str, Path]:
    """Download all three datasets to data/raw/ if not already cached."""
    return {
        "concrete": download_concrete_strength(force=force),
        "energy": download_energy_efficiency(force=force),
        "california": download_california_housing(force=force),
    }


def load_dataset(
    dataset_key: str, force_download: bool = False
) -> tuple[pd.DataFrame, pd.Series]:
    """Load (X, y) for the requested dataset, downloading if missing."""
    spec = get_dataset_spec(dataset_key)
    downloaders = {
        "concrete": download_concrete_strength,
        "energy": download_energy_efficiency,
        "california": download_california_housing,
    }
    raw_path = downloaders[dataset_key](force=force_download)
    df = pd.read_csv(raw_path)

    cols_to_drop = [col for col in spec.drop_cols if col in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    if spec.target_col not in df.columns:
        raise KeyError(
            f"Target column '{spec.target_col}' not found in {raw_path}. "
            f"Columns: {list(df.columns)}"
        )

    X = df.drop(columns=[spec.target_col]).copy()
    y = df[spec.target_col].copy()
    return X, y


def inspect_dataset(
    dataset_key: str, X: pd.DataFrame, y: pd.Series
) -> dict[str, Any]:
    """Compute dimensions, missing/duplicate counts, and target summary stats."""
    spec = get_dataset_spec(dataset_key)
    combined = pd.concat([X, y], axis=1)

    missing_features = int(X.isna().sum().sum())
    missing_target = int(y.isna().sum())
    duplicate_rows = int(combined.duplicated().sum())

    return {
        "dataset_key": dataset_key,
        "dataset_name": spec.display_name,
        "target_col": spec.target_col,
        "target_label": spec.target_label,
        "unit": spec.unit,
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "missing_features": missing_features,
        "missing_target": missing_target,
        "total_missing": missing_features + missing_target,
        "duplicate_rows": duplicate_rows,
        "target_mean": float(y.mean()),
        "target_std": float(y.std(ddof=1)),
        "target_min": float(y.min()),
        "target_q10": float(y.quantile(0.10)),
        "target_q25": float(y.quantile(0.25)),
        "target_median": float(y.median()),
        "target_q75": float(y.quantile(0.75)),
        "target_q90": float(y.quantile(0.90)),
        "target_max": float(y.max()),
        "target_skew": float(y.skew()),
    }


def summarize_datasets(
    save_path: Path | None = METRICS_DIR / "dataset_summary.csv",
    force_download: bool = False,
) -> pd.DataFrame:
    """Inspect all datasets, optionally save CSV summary, and return DataFrame."""
    rows = []
    for key in DATASET_ORDER:
        X, y = load_dataset(key, force_download=force_download)
        rows.append(inspect_dataset(key, X, y))

    summary_df = pd.DataFrame(rows)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(save_path, index=False)
    return summary_df


def main() -> None:
    """Download/load all datasets and print & save dataset_summary.csv."""
    paths = download_all_datasets(force=False)
    for key, path in paths.items():
        print(f"[{key}] raw file ready: {path}")

    summary_df = summarize_datasets()
    print("\n=== Dataset Summary ===")
    display_cols = [
        "dataset_key",
        "n_samples",
        "n_features",
        "total_missing",
        "duplicate_rows",
        "target_min",
        "target_median",
        "target_mean",
        "target_std",
        "target_max",
        "target_skew",
    ]
    print(summary_df[display_cols].to_string(index=False))
    print(f"\nSaved summary to: {METRICS_DIR / 'dataset_summary.csv'}")


if __name__ == "__main__":
    main()
