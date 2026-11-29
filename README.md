# Data Preprocessing for Time Series and Text

This project explores preprocessing for hourly air-quality measurements and movie reviews. The first two notebooks use exploratory data analysis to guide the later forecasting and text-classification experiments.

| Student | Student ID |
| --- | --- |
| Nguyễn Minh Khoa | 24127188 |

## Datasets and notebooks

| Part | Dataset | Notebook |
| --- | --- | --- |
| A · Time series | Hourly Beijing air-quality and weather measurements from Aotizhongxin station, March 2013 through February 2017. The target is PM₂.₅ concentration. [UCI source](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) · [Kaggle mirror](https://www.kaggle.com/datasets/sid321axn/beijing-multisite-airquality-data-set) | [Time-series EDA](book/01_time_series_eda.ipynb) |
| B · Text | IMDb movie reviews labeled positive or negative. The notebook uses the 25,000 labeled training reviews and reserves the official test split for later evaluation. [Stanford source](https://ai.stanford.edu/~amaas/data/sentiment/) · [Hugging Face dataset](https://huggingface.co/datasets/stanfordnlp/imdb) | [Text EDA](book/02_text_eda.ipynb) |

## Run locally

From the repository root, create a Python 3.12 environment and start JupyterLab.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open either notebook in `book/` and choose **Kernel → Restart Kernel and Run All Cells**. Each notebook downloads its source data on first run and caches it under `.cache/data/` for subsequent runs.

## Jupyter Book

The notebooks in `book/` will be the source chapters for the Jupyter Book. Build instructions and the GitHub Pages URL will be added when the book is set up.
