# Data Preprocessing for Time Series and Text

This project measures how preprocessing choices affect one-hour PM₂.₅ forecasting and IMDb sentiment analysis. It includes controlled comparisons, error and significance tests, and the two advanced studies on Granger predictability and Sentence Transformer embeddings.

| Student | Student ID |
| --- | --- |
| Nguyễn Minh Khoa | 24127188 |

## Datasets and notebooks

| Part | Dataset | Notebook |
| --- | --- | --- |
| A · Time series | 35,064 hourly air-quality and weather observations from Aotizhongxin station, Beijing, March 2013 through February 2017. The target is PM₂.₅ concentration. [UCI source](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) · [Kaggle mirror](https://www.kaggle.com/datasets/sid321axn/beijing-multisite-airquality-data-set) | [Time-series EDA](book/01_time_series_eda.ipynb) · [Preprocessing, Random Forest and Granger](book/03_time_series_preprocessing.ipynb) |
| B · Text | IMDb movie reviews labeled positive or negative. The project uses the official 25,000-review training and test splits. [Stanford source](https://ai.stanford.edu/~amaas/data/sentiment/) · [Hugging Face dataset](https://huggingface.co/datasets/stanfordnlp/imdb) | [Text EDA](book/02_text_eda.ipynb) · [Cleaning and tokenization](book/04_text_preprocessing.ipynb) · [Word2Vec and MiniLM](book/05_text_representations.ipynb) |

The extensions test [wind and pressure in a rolling-origin backtest](book/07_weather_backtest.ipynb) and [supervised contrastive learning on frozen MiniLM vectors](book/08_supervised_contrastive_minilm.ipynb). The [comparative report](book/06_comparative_report.ipynb) summarizes the measured results and their limitations.

## Run locally

From the repository root, create a Python 3.12 environment and install the notebook and book dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-book.txt
```

Run every notebook in book order, then build the static HTML.

```bash
python scripts/run_notebooks.py
jupyter-book build book --all --warningiserror
```

Open `book/_build/html/index.html` to read the book. You can also start `python -m jupyterlab`, open a notebook in `book/`, and choose **Kernel → Restart Kernel and Run All Cells**.

The first run downloads the original data, English NLTK resources and the pinned MiniLM model into `.cache/`. The IMDb archive is about 84 MB and the MiniLM weights are about 91 MB. The project uses CPU training. Cross-validation, Word2Vec and MiniLM inference take the most time. The time-series and text chapters can be run independently.

The word clouds and Granger graph use Matplotlib. Word2Vec implements skip-gram with negative sampling in PyTorch, and Phillips-Perron uses a NumPy Bartlett estimate and statsmodels regression tools. The sentiment projection implements the supervised contrastive loss directly in PyTorch. The pretrained [MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) is loaded through the Sentence Transformer library named in the assignment.

## Publish on GitHub Pages

In the repository's **Settings → Pages**, select **GitHub Actions** as the source. Push the chapters and their saved outputs to `main` to trigger the [Pages workflow](.github/workflows/pages.yml). It builds the book with the saved notebook outputs. Once the deployment succeeds, the [GitHub Pages book](https://nmk2305.github.io/time-series-text-preprocessing/) is the URL to submit on Moodle.
