import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOTS = "a and b before again being bro cons dec differ only rel rem their these they this time use"
SUFFIXES = (
    "al art ate ation ations ative b ent hn ia ial ible ic ick iel ific "
    "ility in it iz l le ne oc olog on or other rans ull ult ural urn ut"
)
TOKENS = [" " + root for root in ROOTS.split()] + SUFFIXES.split()
BY_INITIAL = defaultdict(list)
for token_id, token in enumerate(TOKENS):
    BY_INITIAL[token[0]].append((token, token_id))


def token_counts(text):
    # Сначала минимизируем число непокрытых букв, затем число фрагментов.
    size = len(text)
    cost = [(0, 0)] * (size + 1)
    step = [None] * size
    for start in range(size - 1, -1, -1):
        missing, pieces = cost[start + 1]
        best = (missing + 1, pieces)
        choice = (start + 1, None)
        for token, token_id in BY_INITIAL.get(text[start], ()):
            if text.startswith(token, start):
                end = start + len(token)
                missing, pieces = cost[end]
                candidate = (missing, pieces + 1)
                if candidate < best:
                    best, choice = candidate, (end, token_id)
        cost[start], step[start] = best, choice

    counts = np.zeros(len(TOKENS), dtype=np.float32)
    index = 0
    while index < size:
        index, token_id = step[index]
        if token_id is not None:
            counts[token_id] += 1
    if not counts.any():
        raise ValueError(f"Не удалось выделить фрагменты в строке {text!r}")
    return counts


def read_table(path, labeled=False):
    features, labels = [], []
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            features.append(token_counts(row["text"]))
            if labeled:
                labels.append({"inside": 0, "outside": 1}[row["class"]])
    return np.stack(features), np.array(labels, dtype=np.int64)


def sector_weights(counts, labels):
    # Два собственных вектора задают начальную группировку фрагментов
    # по тому, какие другие фрагменты встречаются вместе с ними.
    counts = counts.astype(np.float64)
    length = counts.sum(axis=1)
    total = counts.sum(axis=0)
    freq = total / total.sum()
    scale = np.sqrt(freq + 1e-5)
    pairs = counts.T @ counts - np.diag(total)
    covariance = pairs / np.sum(length * (length - 1)) - np.outer(freq, freq)
    values, vectors = np.linalg.eigh(covariance / np.outer(scale, scale))
    coords = vectors[:, -2:] * np.sqrt(np.maximum(values[-2:], 0)) / scale[:, None]

    outside = counts[labels == 1]
    pairs = outside.T @ outside - np.diag(outside.sum(axis=0))
    neighbors = pairs @ coords
    angles = np.arctan2(neighbors[:, 1], neighbors[:, 0])
    phase = np.arange(16) * (2 * np.pi / 16)
    similarity = np.cos(angles[:, None] - phase)
    return torch.tensor(5 * np.column_stack([similarity - .1, similarity - .65]),
                        dtype=torch.float32)


class RingClassifier(nn.Module):
    def __init__(self, sectors=None):
        super().__init__()
        self.use_sectors = sectors is not None
        n = len(TOKENS)
        self.weights = nn.Parameter(sectors.clone() if self.use_sectors
                                    else torch.randn(n, 32) * .3)
        self.count_projection = nn.Linear(n, 24, bias=False)
        self.presence_projection = nn.Linear(n, 24, bias=False)
        pooled_size = 64 if self.use_sectors else 96
        self.classifier = nn.Sequential(
            nn.Linear(pooled_size + 50, 96), nn.LayerNorm(96), nn.SiLU(),
            nn.Dropout(.1), nn.Linear(96, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, counts):
        present = counts.clamp(max=1)
        length = counts.sum(dim=1, keepdim=True)
        if self.use_sectors:
            membership = self.weights.sigmoid()
            groups = [torch.exp(-2 * (counts @ membership)),
                      torch.log1p(present @ membership)]
        else:
            highest = self.weights.masked_fill(~present.bool().unsqueeze(2), -torch.inf)
            weights = 4 * self.weights
            groups = [highest.amax(dim=1),
                      ((counts @ weights.exp()) / length).log() / 4,
                      -((counts @ (-weights).exp()) / length).log() / 4]
        features = groups + [
            self.count_projection(counts) * (12 / length),
            self.presence_projection(present), length * .08,
            present.sum(dim=1, keepdim=True) * .12,
        ]
        return self.classifier(torch.cat(features, dim=1)).flatten()


def original_scores(train_x, train_y, test_x):
    sectors = sector_weights(train_x, train_y)
    x, target, test = map(torch.from_numpy, (train_x, train_y, test_x))
    target = target.float()
    total = torch.zeros(len(test))
    samples = 0

    for seed in range(8):
        torch.manual_seed(670 + seed)
        rng = np.random.default_rng(670 + seed)
        use_sectors = seed % 2 == 0
        model = RingClassifier(sectors if use_sectors else None)
        optimizer = torch.optim.AdamW(
            [{"params": [model.weights], "lr": .01 if use_sectors else .0018},
             {"params": model.count_projection.parameters()},
             {"params": model.presence_projection.parameters()},
             {"params": model.classifier.parameters()}],
            lr=.0018, weight_decay=.03,
        )
        for epoch in range(30):
            if epoch in (14, 23):
                for group in optimizer.param_groups:
                    group["lr"] *= .45
            model.train()
            for batch in np.array_split(rng.permutation(len(x)), max(1, len(x) // 320)):
                optimizer.zero_grad()
                logits = model(x[batch])
                loss = nn.functional.binary_cross_entropy_with_logits(logits, target[batch])
                loss.backward()
                optimizer.step()
            if epoch in (11, 19, 29):
                model.eval()
                with torch.no_grad():
                    total += torch.cat([model(batch) for batch in test.split(512)])
                samples += 1
    return (total / samples).numpy()


def fragment_embeddings(counts, labels):
    """Координаты фрагментов по совместной встречаемости в обучающих кольцах."""
    frequency = (counts.sum(axis=0) + 1) / (counts.sum() + counts.shape[1])
    scale = np.sqrt(frequency)
    normalization = np.outer(scale, scale)
    embeddings = []
    covariances = []
    for subset in (counts, counts[labels == 0], counts[labels == 1]):
        marginal = subset.sum(axis=0) + 1
        marginal /= marginal.sum()
        pairs = subset.T @ subset - np.diag(subset.sum(axis=0))
        covariance = (pairs / pairs.sum() - np.outer(marginal, marginal)) / normalization
        values, vectors = np.linalg.eigh(covariance)
        embeddings.append(vectors[:, -8:] * np.sqrt(values[-8:].clip(min=0)) / scale[:, None])
        covariances.append(covariance)

    values, vectors = np.linalg.eigh(covariances[2] - covariances[1])
    strongest = np.argsort(np.abs(values))[-10:]
    embeddings.append(vectors[:, strongest] * np.sqrt(np.abs(values[strongest])) / scale[:, None])
    log_ratio = np.log((counts[labels == 1].mean(axis=0) + .002)
                       / (counts[labels == 0].mean(axis=0) + .002))
    embeddings.append(log_ratio[:, None])
    return torch.from_numpy(np.concatenate(embeddings, axis=1)).clamp(-1.5, 1.5)


class ExtremaClassifier(nn.Module):
    def __init__(self, sectors):
        super().__init__()
        width = 64
        initial = sectors.repeat(1, width // sectors.shape[1])
        self.weights = nn.Parameter(torch.randn(len(TOKENS), width) * .22 + initial * .5)
        self.classifier = nn.Sequential(
            nn.Linear(2 * len(TOKENS) + 2 + 3 * width, 128),
            nn.LayerNorm(128), nn.SiLU(), nn.Dropout(.12),
            nn.Linear(128, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(.12),
            nn.Linear(96, 1),
        )

    def forward(self, counts):
        present = counts.clamp(max=1)
        length = counts.sum(dim=1, keepdim=True)
        weights = 4 * self.weights
        features = [
            counts * (10 / length), present, length / 10, present.sum(dim=1, keepdim=True) / 10,
            ((counts @ weights.exp()) / length).log() / 4,
            ((counts @ (-weights).exp()) / length).log() / 4,
            (counts @ weights) / length,
        ]
        return self.classifier(torch.cat(features, dim=1)).flatten()


class FragmentRuleClassifier(nn.Module):
    def __init__(self, embeddings):
        super().__init__()
        self.register_buffer("embeddings", embeddings)
        tokens, dimensions = embeddings.shape
        width = 112
        self.required_tokens = nn.Parameter(torch.randn(tokens, width) * .27)
        self.excluded_tokens = nn.Parameter(torch.randn(tokens, width) * .27)
        self.extrema = nn.Parameter(torch.randn(tokens, width) * .27)
        self.required_projection = nn.Parameter(torch.randn(dimensions, width) * .22)
        self.excluded_projection = nn.Parameter(torch.randn(dimensions, width) * .22)
        self.required_bias = nn.Parameter(torch.full((width,), -2.0))
        self.excluded_bias = nn.Parameter(torch.full((width,), -2.5))
        self.count_projection = nn.Linear(2 * tokens, 32, bias=False)
        self.classifier = nn.Sequential(
            nn.Linear(4 * width + 34, 108), nn.LayerNorm(108), nn.SiLU(), nn.Dropout(.18),
            nn.Linear(108, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(.18),
            nn.Linear(64, 1),
        )

    def forward(self, counts):
        present = counts.clamp(max=1)
        length = counts.sum(dim=1, keepdim=True)
        unique = present.sum(dim=1, keepdim=True)
        required = 3 * (self.embeddings @ self.required_projection + self.required_tokens)
        excluded = 3 * (self.embeddings @ self.excluded_projection + self.excluded_tokens)
        required_mass = present @ nn.functional.softplus(required + self.required_bias)
        excluded_mass = present @ nn.functional.softplus(excluded + self.excluded_bias)
        weights = 4 * self.extrema
        features = [
            -torch.expm1(-required_mass) * (-excluded_mass).exp(),
            (-excluded_mass).exp(), (-required_mass).exp() * (-.45 * excluded_mass).exp(),
            ((present @ weights.exp()) / unique).log() / 4,
            self.count_projection(torch.cat([counts * 10 / length, present], dim=1)),
            length * .08, unique * .12,
        ]
        return self.classifier(torch.cat(features, dim=1)).flatten()

    def regularization(self):
        return .12 * (self.required_tokens.square().mean() + self.excluded_tokens.square().mean())


class FragmentAttentionClassifier(nn.Module):
    def __init__(self, embeddings):
        super().__init__()
        self.register_buffer("embeddings", embeddings)
        tokens, dimensions = embeddings.shape
        width, heads = 40, 8
        self.token_features = nn.Parameter(torch.randn(tokens, width) * .19)
        self.embedding_projection = nn.Linear(dimensions, width, bias=False)
        self.attention_projection = nn.Linear(width, heads)
        self.head_bias = nn.Parameter(torch.randn(heads, width) * .18)
        self.token_layer = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Dropout(.07),
            nn.Linear(2 * width, width),
        )
        self.summary_layer = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Dropout(.07),
        )
        self.extrema = nn.Parameter(torch.randn(tokens, 32) * .18)
        self.count_projection = nn.Linear(2 * tokens, 32, bias=False)
        self.classifier = nn.Sequential(
            nn.Linear(heads * width + 4 * width + 98, 112),
            nn.LayerNorm(112), nn.SiLU(), nn.Dropout(.20),
            nn.Linear(112, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(.20),
            nn.Linear(64, 1),
        )

    def forward(self, counts):
        present = counts.clamp(max=1)
        length = counts.sum(dim=1, keepdim=True)
        unique = present.sum(dim=1, keepdim=True)
        tokens = self.token_features + self.embedding_projection(self.embeddings)
        tokens = tokens + self.token_layer(tokens)
        logits = self.attention_projection(tokens).T
        attention = (logits.unsqueeze(0) + (counts.unsqueeze(1) + 1e-6).log()).softmax(dim=2)
        attended = attention @ tokens + self.head_bias
        summary = self.summary_layer(tokens)
        weights = 5 * self.extrema
        features = [
            attended.flatten(1), (present @ summary) / unique, (counts @ summary) / length,
            ((counts @ weights.exp()) / length).log() / 5,
            ((counts @ (-weights).exp()) / length).log() / 5,
            self.count_projection(torch.cat([counts * 10 / length, present], dim=1)),
            length * .08, unique * .12,
        ]
        return self.classifier(torch.cat(features, dim=1)).flatten()


def checkpoint_scores(model, optimizer, train, target, test, *,
                      epochs, batch_size, checkpoints, minimum_lr, penalty=None):
    learning_rates = [group["lr"] for group in optimizer.param_groups]
    scores = torch.zeros(len(test))
    for epoch in range(max(checkpoints)):
        fraction = (1 + np.cos(np.pi * epoch / epochs)) / 2
        multiplier = minimum_lr + (1 - minimum_lr) * fraction
        for group, rate in zip(optimizer.param_groups, learning_rates):
            group["lr"] = rate * multiplier
        model.train()
        for batch in torch.randperm(len(train)).split(batch_size):
            logits = model(train[batch])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, target[batch])
            if penalty is not None:
                loss = loss + penalty()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch + 1 in checkpoints:
            model.eval()
            with torch.no_grad():
                scores += torch.cat([model(batch) for batch in test.split(1024)])
    return scores / len(checkpoints)


def extrema_scores(train, target, test, sectors):
    scores = []
    for seed in range(899, 902):
        torch.manual_seed(seed)
        model = ExtremaClassifier(sectors)
        optimizer = torch.optim.AdamW(
            [{"params": [model.weights], "lr": .006},
             {"params": model.classifier.parameters(), "lr": .002}],
            weight_decay=.03,
        )
        scores.append(checkpoint_scores(model, optimizer, train, target, test,
                                        epochs=44, batch_size=512,
                                        checkpoints=(22, 29, 36, 44), minimum_lr=.20))
    return torch.stack(scores).mean(dim=0).numpy()


def rule_scores(train, target, test, embeddings):
    scores = []
    for seed in range(860, 864):
        torch.manual_seed(seed)
        model = FragmentRuleClassifier(embeddings)
        optimizer = torch.optim.AdamW(
            [{"params": [model.required_tokens, model.excluded_tokens,
                         model.required_projection, model.excluded_projection,
                         model.required_bias, model.excluded_bias, model.extrema], "lr": .006},
             {"params": list(model.classifier.parameters()) + list(model.count_projection.parameters()),
              "lr": .002}],
            weight_decay=.08,
        )
        scores.append(checkpoint_scores(model, optimizer, train, target, test,
                                        epochs=22, batch_size=448, checkpoints=(10, 16, 22),
                                        minimum_lr=.30, penalty=model.regularization))
    return torch.stack(scores).mean(dim=0).numpy()


def attention_scores(train, target, test, embeddings):
    scores = []
    for seed in range(860, 863):
        torch.manual_seed(seed)
        model = FragmentAttentionClassifier(embeddings)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.09)
        scores.append(checkpoint_scores(model, optimizer, train, target, test,
                                        epochs=44, batch_size=448,
                                        checkpoints=(16, 22, 29, 36), minimum_lr=.22))
    return torch.stack(scores).mean(dim=0).numpy()


def predict_scores(train_x, train_y, test_x):
    train = torch.from_numpy(train_x)
    target = torch.from_numpy(train_y).float()
    test = torch.from_numpy(test_x)
    sectors = sector_weights(train_x, train_y)
    embeddings = fragment_embeddings(train_x, train_y)
    return (.15 * original_scores(train_x, train_y, test_x)
            + .25 * extrema_scores(train, target, test, sectors)
            + .25 * rule_scores(train, target, test, embeddings)
            + .35 * attention_scores(train, target, test, embeddings))


def predict(train_x, train_y, test_x):
    return predict_scores(train_x, train_y, test_x) > .05


def main():
    parser = argparse.ArgumentParser(description="Классификация надписей задачи «Зона 67»")
    parser.add_argument("--train", type=Path, default=Path("train.tsv"))
    parser.add_argument("--test", type=Path, default=Path("test.tsv"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train_x, train_y = read_table(args.train, labeled=True)
    test_x, _ = read_table(args.test)
    result = predict(train_x, train_y, test_x)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["class"])
        writer.writerows(("outside" if outside else "inside",) for outside in result)


if __name__ == "__main__":
    main()
