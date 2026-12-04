import argparse
import csv
import io
import os
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import functional as TF


def read_csv(archive, name, columns):
    with io.TextIOWrapper(archive.open(name), encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns:
            raise ValueError(f"Unexpected columns in {name}: {reader.fieldnames}")
        rows = list(reader)
    if len({row["Image"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate image filenames in {name}")
    return rows


def image_features(archive, members, network, transform):
    features = []
    with torch.inference_mode():
        for start in range(0, len(members), 16):
            batch = []
            for name in members[start:start + 16]:
                with Image.open(io.BytesIO(archive.read(name))) as image:
                    image = image.convert("RGB")
                    batch.append(transform(image))
            images = torch.stack(batch)
            features.append(((network(images) + network(TF.hflip(images))) / 2).numpy())
    values = np.concatenate(features)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def predict(train, ages, test, candidate):
    kernel, alpha = candidate
    mean_age = ages.mean()
    if kernel == "mean":
        return np.full(len(test), mean_age)
    train_similarity = train @ train.T
    test_similarity = test @ train.T
    if kernel == "rbf":
        train_similarity = np.exp(-4 * np.maximum(0, 1 - train_similarity))
        test_similarity = np.exp(-4 * np.maximum(0, 1 - test_similarity))
    coefficients = np.linalg.solve(train_similarity + alpha * np.eye(len(train)), ages - mean_age)
    return np.clip(test_similarity @ coefficients + mean_age, ages.min(), ages.max())


def main():
    parser = argparse.ArgumentParser(description="Build the CAP6415 age prediction CSV")
    parser.add_argument("archive", type=Path, help="Kaggle competition ZIP file")
    parser.add_argument("output", type=Path, help="CSV path to write")
    parser.add_argument("--weights", type=Path, help="Optional local ResNet-18 weights")
    parser.add_argument("--public", action="store_true", help="Allow mean age for missing images")
    args = parser.parse_args()
    torch.set_num_threads(min(6, os.cpu_count() or 1))

    with ZipFile(args.archive) as archive:
        training = read_csv(archive, "training.csv", ["Image", "Age"])
        testing = read_csv(archive, "test.csv", ["Image"])
        if len(testing) != 96:
            raise ValueError(f"Expected 96 test rows, got {len(testing)}")
        members = {}
        for name in archive.namelist():
            path = PurePosixPath(name)
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                if path.name in members:
                    raise ValueError(f"Duplicate image in archive: {path.name}")
                members[path.name] = name

        train_names = [row["Image"] for row in training]
        test_names = [row["Image"] for row in testing]
        missing = [name for name in test_names if name not in members]
        if missing and not args.public:
            raise SystemExit(f"{len(missing)} test images missing. Use the complete ZIP for final scoring.")
        available = [name for name in test_names if name in members]
        print(f"{len(training)} labeled images, {len(available)} test images, {len(missing)} missing", flush=True)

        weights = ResNet18_Weights.DEFAULT
        network = resnet18(weights=None if args.weights else weights)
        if args.weights:
            network.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
        network.fc = torch.nn.Identity()
        network.eval()
        features = image_features(
            archive, [members[name] for name in train_names + available],
            network, weights.transforms(),
        )

    ages = np.array([float(row["Age"]) for row in training])
    train_features = features[:len(training)]
    test_features = features[len(training):]
    candidates = [("mean", 0), ("linear", 0.1), ("linear", 1), ("linear", 10),
                  ("rbf", 0.1), ("rbf", 1), ("rbf", 10)]
    indices = np.arange(len(training))
    groups = np.array_split(np.random.default_rng(42).permutation(indices), 5)
    folds = [(np.setdiff1d(indices, check), check) for check in groups]
    scores = {}
    for candidate in candidates:
        estimates = np.empty_like(ages)
        for fit, check in folds:
            estimates[check] = predict(train_features[fit], ages[fit], train_features[check], candidate)
        scores[candidate] = np.sqrt(np.mean((estimates - ages) ** 2))
        print(f"{candidate} cross-validation RMSE: {scores[candidate]:.3f}", flush=True)

    selected = min(scores, key=scores.get)
    print(f"Selected {selected}, mean age for missing images: {ages.mean():.3f}", flush=True)
    estimates = predict(train_features, ages, test_features, selected) if available else []
    by_name = dict(zip(available, estimates))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Image", "Age"])
        writer.writerows((name, f"{by_name.get(name, ages.mean()):.2f}") for name in test_names)
    print(f"Wrote {len(test_names)} prediction rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
