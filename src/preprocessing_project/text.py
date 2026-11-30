"""Text preprocessing, controlled comparisons, and a PyTorch skip-gram model."""

import html
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn import functional as F

HTML = re.compile(r"<!--.*?-->|</?[A-Za-z][^>]*>", re.DOTALL)
URL = re.compile(r"(?:https?://|www\.)[^\s<]+", re.IGNORECASE)
SOCIAL = re.compile(r"(?<!\w)[@#]\w+")
STANDALONE_NUMBERS = re.compile(r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)")
SPECIAL = re.compile(r"[^\w\s.,!?'’-]|_+", re.UNICODE)
WORD_TYPE = re.compile(r"\w+(?:['’]\w+)*")
MULTIPLE_SPACES = re.compile(r"\s+")


def strip_html(text):
    return HTML.sub(" ", html.unescape(text))


def strip_numbers_and_symbols(text):
    # Keep alphanumeric terms such as "3d", contractions and sentence punctuation.
    return SPECIAL.sub(" ", STANDALONE_NUMBERS.sub(" ", text))


def normalize_spaces(text):
    return MULTIPLE_SPACES.sub(" ", text).strip()


NORMALIZATION_STEPS = (
    ("Lowercase", str.lower),
    ("HTML", strip_html),
    ("URLs", lambda text: URL.sub(" ", text)),
    ("Mentions / hashtags", lambda text: SOCIAL.sub(" ", text)),
    ("Symbols / standalone numbers", strip_numbers_and_symbols),
    ("Whitespace", normalize_spaces),
)


def vocabulary_and_lengths(texts):
    vocabulary = set()
    word_lengths = []
    for text in texts:
        tokens = WORD_TYPE.findall(text)
        vocabulary.update(tokens)
        word_lengths.append(len(tokens))
    return vocabulary, np.asarray(word_lengths), np.fromiter(map(len, texts), dtype=int)


def summarize_normalization(texts):
    rows = []
    stages = [("Raw", None), *NORMALIZATION_STEPS]
    previous_vocabulary = set()
    texts = list(texts)
    for stage, transform in stages:
        if transform is not None:
            texts = [transform(text) for text in texts]
        vocabulary, words, characters = vocabulary_and_lengths(texts)
        union = vocabulary | previous_vocabulary
        change = len(vocabulary ^ previous_vocabulary) / len(union) if transform and union else np.nan
        rows.append({
            "Step": stage, "Types": len(vocabulary),
            "Vocabulary changed (%)": 100 * change, "Words mean": words.mean(),
            "Words median": np.median(words), "Words P90": np.quantile(words, 0.9),
            "Chars mean": characters.mean(), "Chars median": np.median(characters),
            "Chars P90": np.quantile(characters, 0.9),
        })
        previous_vocabulary = vocabulary
    return texts, pd.DataFrame(rows).set_index("Step")


def normalize_reviews(texts):
    texts = list(texts)
    for _, transform in NORMALIZATION_STEPS:
        texts = [transform(text) for text in texts]
    return texts


def tokenizer_statistics(train_batches, test_batches):
    vocabulary = set()
    train_documents = 0
    train_length = 0
    for tokens in train_batches:
        vocabulary.update(tokens)
        train_documents += 1
        train_length += len(tokens)
    test_documents = 0
    test_length = 0
    unknown = 0
    for tokens in test_batches:
        test_documents += 1
        test_length += len(tokens)
        unknown += sum(token not in vocabulary for token in tokens)
    return {
        "Vocabulary": len(vocabulary), "Test OOV tokens": unknown,
        "Test tokens": test_length, "Test OOV (%)": 100 * unknown / test_length,
        "Mean train length": train_length / train_documents,
        "Mean test length": test_length / test_documents,
    }


def binary_feature_mutual_information(count_matrix, labels):
    """Compute I(term present; class) in nats for every feature."""
    labels = np.asarray(labels)
    presence = count_matrix.astype(bool)
    n = len(labels)
    present = np.asarray(presence.sum(axis=0)).ravel()
    feature_counts = np.stack((n - present, present))
    information = np.zeros(count_matrix.shape[1])
    for label in np.unique(labels):
        in_class = labels == label
        n_class = in_class.sum()
        present_in_class = np.asarray(presence[in_class].sum(axis=0)).ravel()
        joint_counts = np.stack((n_class - present_in_class, present_in_class))
        expected = feature_counts * (n_class / n)
        nonzero = joint_counts > 0
        terms = np.zeros_like(joint_counts, dtype=float)
        terms[nonzero] = (joint_counts[nonzero] / n) * np.log(joint_counts[nonzero] / expected[nonzero])
        information += terms.sum(axis=0)
    return information


def sentiment_metrics(model, matrix, labels):
    predicted = model.predict(matrix)
    return {
        "Accuracy": accuracy_score(labels, predicted),
        "Macro F1": f1_score(labels, predicted, average="macro"),
        "ROC AUC": roc_auc_score(labels, model.decision_function(matrix))
        if hasattr(model, "decision_function") else roc_auc_score(labels, model.predict_proba(matrix)[:, 1]),
    }


def stratified_sample(labels, size, rng):
    """Select an exactly balanced sample from a binary label array."""
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if size % len(classes):
        raise ValueError("The requested sample must divide evenly across classes.")
    rows = [rng.choice(np.flatnonzero(labels == label), size // len(classes), replace=False)
            for label in classes]
    combined = np.concatenate(rows)
    rng.shuffle(combined)
    return combined


class SkipGram(nn.Module):
    def __init__(self, vocabulary_size, dimensions):
        super().__init__()
        self.center = nn.Embedding(vocabulary_size, dimensions, sparse=True)
        self.context = nn.Embedding(vocabulary_size, dimensions, sparse=True)
        nn.init.uniform_(self.center.weight, -0.5 / dimensions, 0.5 / dimensions)
        nn.init.zeros_(self.context.weight)

    def forward(self, centers, positives, negatives):
        center_vectors = self.center(centers)
        positive_scores = (center_vectors * self.context(positives)).sum(dim=1)
        negative_scores = torch.bmm(self.context(negatives), center_vectors.unsqueeze(2)).squeeze(2)
        return -(F.logsigmoid(positive_scores) + F.logsigmoid(-negative_scores).sum(dim=1)).mean()


def train_skipgram(documents, seed=42, dimensions=100, window=5, negative_count=5,
                   min_count=5, epochs=2, batch_size=2048):
    """Train center and context embeddings on the supplied training documents."""
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)

    counts = Counter(token for document in documents for token in document)
    vocabulary = {token: index for index, token in enumerate(
        sorted(token for token, count in counts.items() if count >= min_count)
    )}
    if len(vocabulary) < 2:
        raise ValueError("Skip-gram negative sampling requires at least two retained words.")
    frequencies = np.array([counts[token] for token in vocabulary], dtype=float)
    frequency_ratio = frequencies / frequencies.sum()
    threshold = 1e-3
    keep_probability = np.minimum(1, (np.sqrt(frequency_ratio / threshold) + 1) * threshold / frequency_ratio)

    lengths = np.array([len(document) for document in documents], dtype=np.int32)
    occurrences = np.fromiter(
        (vocabulary.get(word, -1) for document in documents for word in document),
        dtype=np.int32, count=int(lengths.sum()),
    )
    document_ids = np.repeat(np.arange(len(documents), dtype=np.int32), lengths)
    known = occurrences >= 0
    occurrences = occurrences[known]
    document_ids = document_ids[known]
    occurrence_keep = keep_probability[occurrences]

    noise = torch.as_tensor(frequencies**0.75, dtype=torch.float32)
    model = SkipGram(len(vocabulary), dimensions)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=0.007)
    history = []
    for epoch in range(epochs):
        keep = rng.random(len(occurrences), dtype=np.float32) < occurrence_keep
        ids = occurrences[keep]
        documents_kept = document_ids[keep]

        positions = np.arange(len(ids), dtype=np.int32)
        distance = rng.integers(1, window + 1, size=len(ids), dtype=np.int32)
        directions = 2 * rng.integers(0, 2, size=len(ids), dtype=np.int32) - 1
        context_positions = positions + directions * distance
        within_array = (context_positions >= 0) & (context_positions < len(ids))
        positions = positions[within_array]
        context_positions = context_positions[within_array]
        same_review = documents_kept[positions] == documents_kept[context_positions]
        centers = ids[positions[same_review]]
        contexts = ids[context_positions[same_review]]
        if not len(centers):
            raise ValueError("Skip-gram could not form an in-review context pair.")
        order = rng.permutation(len(centers))

        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            center_batch = torch.as_tensor(centers[rows], dtype=torch.long)
            positive_batch = torch.as_tensor(contexts[rows], dtype=torch.long)
            negatives = torch.multinomial(
                noise, len(rows) * negative_count, replacement=True
            ).reshape(len(rows), negative_count)
            # Draw again when a negative sample equals the observed context.
            collision = negatives == positive_batch[:, None]
            while collision.any():
                negatives[collision] = torch.multinomial(noise, int(collision.sum()), replacement=True)
                collision = negatives == positive_batch[:, None]

            optimizer.zero_grad()
            loss = model(center_batch, positive_batch, negatives)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(rows)

        history.append({"Epoch": epoch + 1, "Positive pairs": len(centers), "Mean loss": total_loss / len(centers)})
        print(f"Word2Vec epoch {epoch + 1}: {len(centers):,} pairs, mean loss {history[-1]['Mean loss']:.4f}",
              flush=True)

    return vocabulary, model.center.weight.detach().numpy().copy(), pd.DataFrame(history).set_index("Epoch")


def mean_review_vectors(documents, vocabulary, embeddings):
    vectors = np.zeros((len(documents), embeddings.shape[1]), dtype=embeddings.dtype)
    empty_count = 0
    for index, document in enumerate(documents):
        known = [vocabulary[token] for token in document if token in vocabulary]
        if known:
            vectors[index] = embeddings[known].mean(axis=0)
        else:
            empty_count += 1
    return vectors, empty_count


def cosine_pair_indices(labels, n_pairs, rng):
    labels = np.asarray(labels)
    negative = np.flatnonzero(labels == 0)
    positive = np.flatnonzero(labels == 1)
    within_class = []
    for group in (negative, positive):
        first = rng.integers(0, len(group), n_pairs // 2)
        offset = rng.integers(1, len(group), n_pairs // 2)
        within_class.append((group[first], group[(first + offset) % len(group)]))
    same_class = tuple(np.concatenate(indices) for indices in zip(*within_class))
    return {"Same class": same_class,
            "Other class": (rng.choice(negative, n_pairs), rng.choice(positive, n_pairs))}


def paired_cosines(matrix, rows):
    left, right = (normalize(matrix[index]) for index in rows)
    if sparse.issparse(left):
        return np.asarray(left.multiply(right).sum(axis=1)).ravel()
    return np.einsum("ij,ij->i", left, right)
