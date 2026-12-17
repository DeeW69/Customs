"""Applique notre K-means aux mesures des grains de blé de seeds.csv."""

import argparse
import csv
import random
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev

from main import KMeans

FEATURES = (
    "area", "perimeter", "compactness", "length", "width",
    "asymmetry_coefficient", "groove_length",
)
DEFAULT_DATASET = Path(__file__).resolve().with_name("seeds.csv")


def load_dataset(path):
    """Lit les sept mesures, la variété et le numéro de ligne du CSV."""
    X, labels, lines = [], [], []
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = set(FEATURES) | {"grain_variety"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Colonnes requises : {', '.join(FEATURES)}, grain_variety")
        for line, row in enumerate(reader, start=2):
            try:
                values = [float(row[name]) for name in FEATURES]
                variety = (row["grain_variety"] or "").strip()
                if not all(isfinite(value) for value in values) or not variety:
                    raise ValueError()
            except (TypeError, ValueError) as error:
                raise ValueError(f"Mesure ou variété invalide à la ligne {line}.") from error
            X.append(values)
            labels.append(variety)
            lines.append(line)
    if not X:
        raise ValueError("Le dataset est vide.")
    return X, labels, lines


def split_indices(labels, validation_ratio, seed):
    """Réserve une fraction de chaque variété pour la validation."""
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio doit être strictement entre 0 et 1.")
    rng = random.Random(seed)
    train, valid = [], []
    for variety in sorted(set(labels)):
        indices = [i for i, label in enumerate(labels) if label == variety]
        if len(indices) < 2:
            raise ValueError(f"Il faut au moins deux grains de variété {variety}.")
        rng.shuffle(indices)
        count = min(len(indices) - 1, max(1, round(len(indices) * validation_ratio)))
        valid.extend(indices[:count])
        train.extend(indices[count:])
    return sorted(train), sorted(valid)


def standardize(X_train, X_valid):
    """Calcule moyenne et écart-type sur train uniquement, puis transforme les deux."""
    means = [mean(column) for column in zip(*X_train)]
    scales = [pstdev(column) or 1.0 for column in zip(*X_train)]

    def transform(points):
        return [[(v - m) / s for v, m, s in zip(row, means, scales)] for row in points]

    return transform(X_train), transform(X_valid)


def run(dataset_path=None, random_state=None, output="resultats.csv", validation_ratio=0.2):
    path = Path(dataset_path) if dataset_path is not None else DEFAULT_DATASET
    if Path(output).resolve() == path.resolve():
        raise ValueError("Le fichier de résultats doit être différent du dataset.")
    X, labels, lines = load_dataset(path)
    # Une graine commune permet de reproduire le découpage et l'initialisation.
    model = KMeans(n_clusters=3, random_state=random_state)
    train, valid = split_indices(labels, validation_ratio, model.random_state)
    X_train, X_valid = standardize([X[i] for i in train], [X[i] for i in valid])
    y_train, y_valid = [labels[i] for i in train], [labels[i] for i in valid]
    print(f"Dataset : {path.resolve()}")
    print(f"Variétés : {dict(Counter(labels))}")
    print(f"Train : {len(train)} grains ; validation : {len(valid)} grains")
    print(f"Variables standardisées par grain : {len(FEATURES)}")

    model.fit(X_train)
    train_clusters = model.predict(X_train)
    valid_clusters = model.predict(X_valid)
    # Les variétés servent à interpréter les groupes après fit(), pas à les former.
    fallback = Counter(y_train).most_common(1)[0][0]
    mapping = {}
    for cluster in range(model.n_clusters):
        counts = Counter(y for y, c in zip(y_train, train_clusters) if c == cluster)
        mapping[cluster] = counts.most_common(1)[0][0] if counts else fallback
        print(f"Cluster {cluster} : {dict(counts)} -> {mapping[cluster]}")
    predictions = [mapping[c] for c in valid_clusters]
    accuracy = sum(a == b for a, b in zip(predictions, y_valid)) / len(y_valid)
    baseline = sum(y == fallback for y in y_valid) / len(y_valid)
    print(f"Exactitude en validation : {accuracy:.1%}")
    print(f"Référence (variété majoritaire de train) : {baseline:.1%}")

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["ligne_csv", *FEATURES, "variete_reelle", "cluster", "variete_predite"])
        for i, cluster, prediction in zip(valid, valid_clusters, predictions):
            writer.writerow([lines[i], *X[i], labels[i], cluster, prediction])
    print(f"Résultats : {destination.resolve()}")
    return model, accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="CSV des grains.")
    parser.add_argument("--seed", type=int, default=None, help="Graine fixe facultative ; aléatoire par défaut.")
    parser.add_argument("--output", default="resultats.csv", help="CSV des résultats de validation.")
    parser.add_argument("--validation-ratio", type=float, default=0.2, help="Fraction réservée à la validation.")
    args = parser.parse_args()
    run(args.dataset, args.seed, args.output, args.validation_ratio)
