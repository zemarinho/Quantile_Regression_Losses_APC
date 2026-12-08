
from pathlib import Path

from ucimlrepo import fetch_ucirepo
from sklearn.datasets import fetch_california_housing


# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


def save_dataset(df, filename):
    path = RAW_DATA_DIR / filename
    df.to_csv(path, index=False)
    print(f"Saved: {path}")


def download_concrete_strength():
    dataset = fetch_ucirepo(id=165)

    df = dataset.data.features.copy()
    df["Concrete_compressive_strength"] = (
        dataset.data.targets.iloc[:, 0]
    )

    save_dataset(df, "concrete_compressive_strength.csv")


def download_energy_efficiency():
    dataset = fetch_ucirepo(id=242)

    df = dataset.data.features.copy()
    df = df.join(dataset.data.targets)

    save_dataset(df, "energy_efficiency.csv")


def download_california_housing():
    dataset = fetch_california_housing(as_frame=True)

    save_dataset(dataset.frame, "california_housing.csv")


def main():
    print("Downloading datasets...\n")

    download_concrete_strength()
    download_energy_efficiency()
    download_california_housing()

    print("\nAll datasets downloaded successfully.")


if __name__ == "__main__":
    main()
