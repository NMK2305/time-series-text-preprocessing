"""Read the original data and cache public resources locally."""

import hashlib
import json
import ssl
from io import BytesIO
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tarfile import is_tarfile, open as open_tar
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

import pandas as pd

UCI_URL = (
    "https://archive.ics.uci.edu/static/public/501/"
    "beijing+multi+site+air+quality+data.zip"
)
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MINILM_WEIGHTS_SHA256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
MINILM_URL = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{MINILM_REVISION}"
NLTK_DATA_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages"
SENTIMENT_IDS = {"neg": 0, "pos": 1}


def download(url, destination, validate=None):
    """Download to a temporary path so incomplete files do not enter the cache."""
    if destination.is_file() and destination.stat().st_size and (validate is None or validate(destination)):
        return destination

    context = ssl.create_default_context()
    system_ca = Path("/etc/ssl/cert.pem")
    if not context.get_ca_certs() and system_ca.is_file():
        context.load_verify_locations(cafile=str(system_ca))

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        temporary = Path(staging) / destination.name
        with urlopen(url, context=context, timeout=120) as response:
            with temporary.open("wb") as target:
                copyfileobj(response, target)
            expected_size = response.headers.get("Content-Length")
        if expected_size and temporary.stat().st_size != int(expected_size):
            raise OSError(f"Incomplete download for {destination.name}")
        if validate is not None and not validate(temporary):
            raise ValueError(f"Invalid dataset or model file returned for {destination.name}")
        temporary.replace(destination)
    return destination


def load_beijing(cache_dir, station):
    source_path = download(UCI_URL, cache_dir / "beijing-multi-site-air-quality.zip", is_zipfile)
    filename = f"PRSA_Data_{station}_20130301-20170228.csv"
    with ZipFile(source_path) as source:
        inner = next(name for name in source.namelist() if name.endswith(".zip"))
        with ZipFile(BytesIO(source.read(inner))) as observations:
            station_entry = next(name for name in observations.namelist() if Path(name).name == filename)
            with observations.open(station_entry) as handle:
                return pd.read_csv(handle, na_values=["NA"])


def index_beijing(raw):
    timestamps = pd.to_datetime(raw[["year", "month", "day", "hour"]])
    indexed = raw.assign(timestamp=timestamps).set_index("timestamp").sort_index()
    duplicate_count = int(indexed.index.duplicated().sum())
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count} duplicate hourly timestamps.")
    return indexed


def load_imdb(cache_dir, splits):
    """Return labeled reviews in stable file order, separated by official split."""
    requested_splits = tuple(splits)
    if not requested_splits or set(requested_splits) - {"train", "test"}:
        raise ValueError("Choose IMDb splits from 'train' and 'test'.")

    source_path = download(IMDB_URL, cache_dir / "aclImdb_v1.tar.gz", is_tarfile)
    records = {split: [] for split in requested_splits}
    with open_tar(source_path, mode="r|gz") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if len(parts) != 4 or not member.isfile():
                continue
            dataset, split, sentiment, filename = parts
            if dataset != "aclImdb" or split not in records or sentiment not in SENTIMENT_IDS:
                continue
            if not filename.endswith(".txt"):
                continue
            with archive.extractfile(member) as review:
                records[split].append({
                    "file": f"{sentiment}/{filename}",
                    "text": review.read().decode("utf-8"),
                    "label": SENTIMENT_IDS[sentiment],
                })

    frames = {}
    for split, split_records in records.items():
        frame = pd.DataFrame.from_records(split_records, columns=["file", "text", "label"])
        frame = frame.sort_values("file", ignore_index=True)
        if len(frame) != 25_000 or frame["label"].value_counts().to_dict() != {0: 12_500, 1: 12_500}:
            raise ValueError(f"Unexpected label counts for the IMDb {split} split.")
        frames[split] = frame
    return frames


def cache_nltk_data(cache_dir):
    for group, name in (("corpora", "stopwords"), ("corpora", "wordnet"), ("tokenizers", "punkt_tab")):
        relative = f"{group}/{name}.zip"
        download(f"{NLTK_DATA_URL}/{relative}", cache_dir / relative, is_zipfile)
    # Punkt looks up individual text files. Read just the English files from its ZIP.
    english = cache_dir / "tokenizers" / "punkt_tab" / "english"
    english.mkdir(parents=True, exist_ok=True)
    names = ("collocations.tab", "sent_starters.txt", "abbrev_types.txt", "ortho_context.tab")
    with ZipFile(cache_dir / "tokenizers" / "punkt_tab.zip") as archive:
        for name in names:
            target = english / name
            contents = archive.read(f"punkt_tab/english/{name}")
            if target.is_file() and target.read_bytes() == contents:
                continue
            with TemporaryDirectory(dir=english) as staging:
                temporary = Path(staging) / name
                temporary.write_bytes(contents)
                temporary.replace(target)


def valid_minilm_weights(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == MINILM_WEIGHTS_SHA256


def valid_json(path):
    try:
        with path.open(encoding="utf-8") as handle:
            return isinstance(json.load(handle), (dict, list))
    except ValueError:
        return False


def cache_minilm(cache_dir):
    # Only fetch the resources used by the pinned PyTorch model and tokenizer.
    files = (
        "modules.json", "config.json", "config_sentence_transformers.json",
        "sentence_bert_config.json", "1_Pooling/config.json", "model.safetensors",
        "vocab.txt", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    )
    model_dir = cache_dir / f"all-MiniLM-L6-v2-{MINILM_REVISION[:8]}"
    for name in files:
        validator = {".safetensors": valid_minilm_weights, ".json": valid_json}.get(Path(name).suffix)
        download(f"{MINILM_URL}/{name}", model_dir / name, validator)
    return model_dir
