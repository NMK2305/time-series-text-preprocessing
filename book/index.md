# Data Preprocessing for Time Series and Text

**Nguyễn Minh Khoa · 24127188**

This book compares preprocessing methods for one-hour PM₂.₅ forecasting and IMDb sentiment analysis. Each study starts with exploratory analysis and evaluates subsequent choices on a defined set of observations.

## Part A · Time series

The Aotizhongxin station supplies four years of hourly air-quality and weather observations. The experiments compare gap recovery, stationarity transformations, decomposition, anomaly detection and chronological forecasting. The advanced section examines Granger predictability among daily pollution and weather variables. [UCI Beijing Multi-Site Air Quality](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)

## Part B · Text

The IMDb study uses the official labeled splits. It evaluates normalization, tokenization, stop-word removal, and word-form reduction before comparing Bag of Words, TF-IDF, and Word2Vec. The advanced section compares TF-IDF with a pretrained MiniLM Sentence Transformer on the same set of reviews. [Stanford IMDb](https://ai.stanford.edu/~amaas/data/sentiment/) · [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Extensions

The [rolling-origin weather study](07_weather_backtest.ipynb) tests whether wind and pressure help one-hour PM₂.₅ forecasts. The [supervised contrastive study](08_supervised_contrastive_minilm.ipynb) tests how a sentiment projection changes the geometry and classification performance of frozen MiniLM vectors.

The [comparative report](06_comparative_report.ipynb) explains what the measured differences support and where the experiments leave uncertainty.
