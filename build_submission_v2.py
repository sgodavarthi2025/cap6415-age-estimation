"""Reproduce the second CAP6415 submission using pretrained image features."""
import argparse
import csv
import io
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModel, AutoModelForImageClassification

from build_submission import read_csv


MODELS = {
    "dino": "facebook/dinov2-small",
    "age": "nateraw/vit-age-classifier",
}


REVISIONS = {
    "dino": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
    "age": "4b5acc345d9692c3ff4f45d250531afd3a3da0ef",
}


def extract(archive, files, label, source, revision):
    processor = AutoImageProcessor.from_pretrained(source, revision=revision)
    model_class = AutoModelForImageClassification if label == "age" else AutoModel
    model = model_class.from_pretrained(source, revision=revision).eval()
    features = []
    patches = []
    logits = []
    for start in range(0, len(files), 16):
        images = []
        for filename in files[start:start + 16]:
            with Image.open(io.BytesIO(archive.read(filename))) as image:
                images.append(image.convert("RGB"))
        with torch.inference_mode():
            outputs = model(**processor(images=images, return_tensors="pt"),
                            output_hidden_states=(label == "age"))
        tokens = (outputs.hidden_states[-1] if label == "age" else outputs.last_hidden_state)
        features.append(tokens[:, 0].numpy())
        patches.append(tokens[:, 1:].mean(dim=1).numpy())
        if label == "age":
            logits.append(outputs.logits.softmax(dim=-1).numpy())
        if start % 96 == 0:
            print(f"{label}: {min(start + 16, len(files))}/{len(files)} images", flush=True)
    result = {label: np.concatenate(features), f"{label}_patch": np.concatenate(patches)}
    if logits:
        result["age_probabilities"] = np.concatenate(logits)
    return result


def similarity(features):
    normalized = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    return np.clip(normalized @ normalized.T, -1, 1).astype(np.float64)


def fit_predict(kernel, ages, fit, check, alpha):
    matrix = kernel[np.ix_(fit, fit)] + alpha * np.eye(len(fit))
    center = ages[fit].mean()
    weights = np.linalg.solve(matrix, ages[fit] - center)
    return np.clip(kernel[np.ix_(check, fit)] @ weights + center, ages[fit].min(), ages[fit].max())


def select_model(features, ages):
    dino = (similarity(features["dino"]) + similarity(features["dino_patch"])) / 2
    age = (similarity(features["age"]) + similarity(features["age_patch"])) / 2
    probabilities = features["age_probabilities"]
    distances = np.square(probabilities[:, None] - probabilities).sum(axis=-1)
    sources = {
        "DINOv2": dino,
        "Age ViT": age,
        "DINOv2 + age ViT": (dino + age) / 2,
        "Age probabilities": 1 - distances / 2,
        "All features": 0.4 * dino + 0.4 * age + 0.2 * (1 - distances / 2),
    }
    indices = np.arange(len(ages))
    groups = np.array_split(np.random.default_rng(42).permutation(indices), 5)
    folds = [(np.setdiff1d(indices, check), check) for check in groups]
    candidates = []
    for name, sim in sources.items():
        for gamma in (0, 1, 3, 8):
            kernel = np.exp(-2 * gamma * np.maximum(0, 1 - sim)) if gamma else sim
            for alpha in (0.01, 0.05, 0.2, 1.0):
                estimates = np.empty_like(ages)
                for fit, check in folds:
                    estimates[check] = fit_predict(kernel, ages, fit, check, alpha)
                score = np.sqrt(np.mean((estimates - ages) ** 2))
                candidates.append((score, name, gamma, alpha, kernel, estimates))
        best = min(x[0] for x in candidates if x[1] == name)
        print(f"{name} best local RMSE: {best:.3f}", flush=True)
    candidates.sort(key=lambda candidate: candidate[0])
    best = candidates[0]
    distinct = [next(x for x in candidates if x[1] == name) for name in sources]
    ensemble = sorted(distinct, key=lambda x: x[0])[:3]
    ensemble_score = np.sqrt(np.mean((np.mean([x[5] for x in ensemble], axis=0) - ages) ** 2))
    print(f"Best single: {best[1:4]}, RMSE {best[0]:.3f}; ensemble: {ensemble_score:.3f}", flush=True)
    return (ensemble, ensemble_score) if ensemble_score < best[0] else ([best], best[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--model-root", type=Path, help="Optional directory with both downloaded models")
    args = parser.parse_args()
    torch.set_num_threads(6)
    with ZipFile(args.archive) as archive:
        training = read_csv(archive, "training.csv", ["Image", "Age"])
        testing = read_csv(archive, "test.csv", ["Image"])
        members = {PurePosixPath(n).name: n for n in archive.namelist() if n.lower().endswith(".jpg")}
        test_names = [row["Image"] for row in testing]
        available = [n for n in test_names if n in members]
        if len(test_names) != 96 or not available:
            raise SystemExit("Expected 96 test identifiers and at least one available test image.")
        if len(available) < len(test_names) and not args.public:
            raise SystemExit("Use the complete archive for final scoring.")
        files = [members[row["Image"]] for row in training] + [members[n] for n in available]
        features = {}
        for label, model in MODELS.items():
            source = str(args.model_root / model.split("/")[1]) if args.model_root else model
            revision = None if args.model_root else REVISIONS[label]
            features.update(extract(archive, files, label, source, revision))

    ages = np.array([float(row["Age"]) for row in training])
    models, score = select_model(features, ages)
    if score >= 9.264:
        raise SystemExit("The new model did not beat the previous local score.")
    print(f"Selected local RMSE: {score:.3f}", flush=True)
    fit = np.arange(len(ages))
    check = np.arange(len(ages), len(ages) + len(available))
    predictions = np.mean([fit_predict(m[4], ages, fit, check, m[3]) for m in models], axis=0)
    by_name = dict(zip(available, predictions))
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Image", "Age"])
        writer.writerows((n, f"{by_name.get(n, ages.mean()):.2f}") for n in test_names)


if __name__ == "__main__":
    main()
