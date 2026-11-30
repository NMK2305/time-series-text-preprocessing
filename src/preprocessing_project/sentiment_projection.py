"""Supervised contrastive adaptation of frozen text embeddings."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity
from torch import nn
from torch.nn import functional as F


class SentimentProjection(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_size, 256), nn.ReLU(), nn.Linear(256, 128))

    def forward(self, vectors):
        return F.normalize(self.layers(vectors), dim=1)


def supervised_contrastive_loss(vectors, labels, temperature=0.07):
    """Average the negative log-probability of the other same-label vectors."""
    scores = vectors @ vectors.T / temperature
    identity = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positives = (labels[:, None] == labels[None, :]) & ~identity
    normalizer = torch.logsumexp(scores.masked_fill(identity, -torch.inf), dim=1)
    positive_means = (scores * positives).sum(dim=1) / positives.sum(dim=1)
    return (normalizer - positive_means).mean()


@torch.no_grad()
def project(model, vectors):
    return model(torch.as_tensor(vectors, dtype=torch.float32)).numpy()


def cosine_alignment(vectors, labels):
    """Return cosine means over distinct same-label and different-label pairs."""
    labels = np.asarray(labels)
    first, second = np.triu_indices(len(labels), k=1)
    pairs = cosine_similarity(vectors)[first, second]
    same_label = labels[first] == labels[second]
    same = pairs[same_label].mean()
    different = pairs[~same_label].mean()
    return {
        "Same-label cosine": float(same),
        "Different-label cosine": float(different),
        "Cosine alignment gap": float(same - different),
    }


def train_projection(vectors, labels, seed, epochs, validation=None):
    """Fit a projection with balanced binary batches and track its training loss."""
    labels = np.asarray(labels)
    rows_by_label = [np.flatnonzero(labels == label) for label in (0, 1)]
    if len(labels) != len(vectors) or not (
        len(rows_by_label[0]) == len(rows_by_label[1]) and 2 * len(rows_by_label[0]) == len(labels)
    ) or len(labels) < 4:
        raise ValueError("Projection training needs equally sized binary classes with at least two reviews per class.")

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    features = torch.as_tensor(vectors, dtype=torch.float32)
    targets = torch.as_tensor(labels)
    model = SentimentProjection(features.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    history = []
    # Divide each class into the same groups and keep at least two positives per batch.
    samples_per_class = len(rows_by_label[0])
    n_batches = min((samples_per_class + 127) // 128, samples_per_class // 2)
    for epoch in range(1, epochs + 1):
        shuffled = [np.array_split(rng.permutation(rows), n_batches) for rows in rows_by_label]
        sum_loss = 0.0
        for negative, positive in zip(*shuffled):
            batch = np.concatenate((negative, positive))
            optimizer.zero_grad()
            loss = supervised_contrastive_loss(model(features[batch]), targets[batch])
            loss.backward()
            optimizer.step()
            sum_loss += loss.item() * len(batch)
        row = {"Epoch": epoch, "Training loss": sum_loss / len(labels)}
        if validation is not None:
            held_vectors, held_labels = validation
            row["Validation alignment gap"] = cosine_alignment(
                project(model, held_vectors), held_labels
            )["Cosine alignment gap"]
        history.append(row)

    return model, pd.DataFrame(history).set_index("Epoch")


def paired_macro_f1_difference(labels, baseline, candidate, rng, repeats=2_000):
    """Stratified test-review bootstrap for two fixed binary classifiers."""
    labels = np.asarray(labels)
    rows_by_class = [np.flatnonzero(labels == label) for label in (0, 1)]
    samples = np.concatenate([
        rng.choice(rows, size=(repeats, len(rows)), replace=True) for rows in rows_by_class
    ], axis=1)
    truth = labels[samples]

    def f1(predictions):
        predictions = np.asarray(predictions)[samples]
        positive_true = truth == 1
        positive_pred = predictions == 1
        true_positive = (positive_true & positive_pred).sum(axis=1)
        true_negative = (~positive_true & ~positive_pred).sum(axis=1)
        positive_count = positive_true.sum(axis=1) + positive_pred.sum(axis=1)
        negative_count = 2 * truth.shape[1] - positive_count
        return true_positive / positive_count + true_negative / negative_count

    difference = f1(candidate) - f1(baseline)
    return np.quantile(difference, [0.025, 0.975])
