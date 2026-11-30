"""Run every chapter in book order and save its outputs."""

import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    names = (
        "01_time_series_eda.ipynb", "03_time_series_preprocessing.ipynb",
        "02_text_eda.ipynb", "04_text_preprocessing.ipynb", "05_text_representations.ipynb",
        "07_weather_backtest.ipynb", "08_supervised_contrastive_minilm.ipynb",
        "06_comparative_report.ipynb",
    )
    for name in names:
        subprocess.run([
            sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
            "--ExecutePreprocessor.timeout=1800", str(root / "book" / name),
        ], cwd=root, check=True)


if __name__ == "__main__":
    main()
