"""Train and validate the third CAP6415 submission."""
import argparse
import csv
import hashlib
import io
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModel, AutoModelForImageClassification
from build_submission import read_csv
from build_submission_v2 import MODELS, REVISIONS, similarity, select_model

MODELS = {**MODELS, "base": "facebook/dinov2-base"}
REVISIONS = {**REVISIONS, "base": "f9e44c814b77203eaa57a6bdbbd535f21ede1415"}


def extract(archive, files, label, source, revision):
    processor = AutoImageProcessor.from_pretrained(source, revision=revision)
    model_class = AutoModelForImageClassification if label == "age" else AutoModel
    model = model_class.from_pretrained(source, revision=revision).eval()
    result = {}
    for start in range(0, len(files), 16):
        images, crops = [], []
        for filename in files[start:start + 16]:
            with Image.open(io.BytesIO(archive.read(filename))) as picture:
                image = picture.convert("RGB")
            w, h = image.size
            images.append(image)
            crops.append(image.crop((round(w*.11), round(h*.03), round(w*.89), round(h*.81))))
        views = [("whole", images)] if label == "base" else [("whole", images), ("crop", crops)]
        for view, batch in views:
            with torch.inference_mode():
                output = model(**processor(images=batch, return_tensors="pt"),
                               output_hidden_states=True)
            for depth in (-1, -4, -7):
                tokens = output.hidden_states[depth]
                if label != "age" and depth == -1:
                    tokens = output.last_hidden_state
                values = torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1).numpy()
                result.setdefault((view, depth), []).append(values)
            if label == "age":
                result.setdefault((view, 0), []).append(output.logits.softmax(-1).numpy())
        if start % 96 == 0:
            print(f"{label}: {min(start+16,len(files))}/{len(files)}", flush=True)
    return {f"{label}_{view}_{depth}": np.concatenate(parts)
            for (view, depth), parts in result.items()}


def run_model(kernel, ages, fit, check, alpha, mode):
    train = ages[fit]
    mean = train.mean()
    train_kernel = kernel[np.ix_(fit, fit)]
    check_kernel = kernel[np.ix_(check, fit)]
    system = train_kernel + alpha * np.eye(len(fit))
    if mode == "ridge":
        estimates = check_kernel @ np.linalg.solve(system, train - mean) + mean
    else:
        levels = np.unique(train)
        widths = float(mode)
        targets = np.exp(-0.5 * ((train[:, None] - levels) / widths) ** 2)
        targets /= targets.sum(1, keepdims=True)
        center = targets.mean(0)
        posterior = np.maximum(check_kernel @ np.linalg.solve(system, targets - center) + center, 0)
        posterior = posterior ** 2
        posterior /= np.maximum(posterior.sum(1, keepdims=True), 1e-12)
        estimates = posterior @ levels
    return np.clip(estimates, train.min(), train.max())


def candidates(features, ages):
    s = {key: similarity(value) for key, value in features.items() if not key.endswith("_0")}
    for view in ("whole", "crop"):
        p = features[f"age_{view}_0"]
        s[f"prob_{view}"] = 1 - np.square(p[:, None] - p).sum(-1) / 2
    whole = (s["dino_whole_-1"] + s["age_whole_-1"]) / 2
    crop = (s["dino_crop_-1"] + s["age_crop_-1"]) / 2
    middle = np.mean([value for key, value in s.items() if key.endswith(("_-4","_-7"))], axis=0)
    prob = (s["prob_whole"] + s["prob_crop"]) / 2
    kernels = {
        "whole": .8 * whole + .2 * s["prob_whole"],
        "multi-view": .45 * whole + .45 * crop + .1 * prob,
        "multi-layer": .3 * whole + .25 * crop + .35 * middle + .1 * prob,
        "larger backbone": .3 * s["base_whole_-1"] + .3 * whole + .3 * crop + .1 * prob,
        "age-focused": .45 * s["age_whole_-1"] + .35 * s["age_crop_-1"] + .2 * prob,
    }
    relaxed = .26 * whole + .20 * crop + .18 * middle + .24 * s["base_whole_-1"] + .12 * prob
    kernels["all views"] = relaxed
    kernels["texture weighted"] = .55 * middle + .25 * relaxed + .20 * s["age_crop_-1"]
    fit_all = np.arange(len(ages))
    folds = [(np.setdiff1d(fit_all, check), check) for seed in (42, 137)
             for check in np.array_split(np.random.default_rng(seed).permutation(fit_all), 5)]
    scores = []
    for name, sim in kernels.items():
        for gamma in (.5, 1.5, 4):
            kernel = np.exp(-2 * gamma * np.maximum(0, 1 - sim))
            for alpha in (.005, .03, .15):
                for mode in ("ridge", "3", "6"):
                    outputs = [run_model(kernel, ages, fit, check, alpha, mode)
                                            for fit, check in folds]
                    error = [np.mean(np.concatenate([
                        (outputs[i] - ages[folds[i][1]]) ** 2 for i in range(j,j+5)])) ** .5
                             for j in (0,5)]
                    scores.append((float(np.mean(error)), name, gamma, alpha, mode, kernel, outputs, error))
        best = min(row for row in scores if row[1] == name)
        print(f"{name}: {best[:5]}, fold-seed RMSEs {best[-1]}", flush=True)
    ranked = sorted(scores, key=lambda item: item[0])
    best = ranked[0]
    distinct = sorted([next(row for row in ranked if row[1] == name) for name in kernels],
                      key=lambda item: item[0])
    original = {}
    for label in ("dino", "age"):
        whole_features = features[f"{label}_whole_-1"]
        original[label], original[label + "_patch"] = np.hsplit(whole_features, 2)
    original["age_probabilities"] = features["age_whole_0"]
    prior_models, _ = select_model(original, ages)
    prior = [(0, "Version 2 " + m[1], m[2], m[3], "ridge", m[4],
              [run_model(m[4], ages, fit, check, m[3], "ridge") for fit, check in folds], ())
             for m in prior_models]

    def ensemble_errors(members):
        return [np.mean(np.concatenate([
            (np.mean([item[6][i] for item in members], axis=0) - ages[folds[i][1]]) ** 2
            for i in range(j, j + 5)])) ** .5 for j in (0, 5)]

    prior_error = ensemble_errors(prior)
    print(f"Version 2 comparator on both splits: {prior_error}", flush=True)
    choices = [[best], distinct[:2], distinct[:3], distinct[:4],
               distinct[:2] + prior, distinct[:4] + prior]
    ensemble, error = min(((group, ensemble_errors(group)) for group in choices),
                          key=lambda item: np.mean(item[1]))
    print(f"Selected: {[row[1:5] for row in ensemble]}, RMSEs {error}", flush=True)
    return ensemble, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    with ZipFile(args.archive) as archive:
        training = read_csv(archive, "training.csv", ["Image", "Age"])
        testing = read_csv(archive, "test.csv", ["Image"])
        members = {PurePosixPath(n).name: n for n in archive.namelist() if n.lower().endswith(".jpg")}
        test_names = [row["Image"] for row in testing]
        available = [n for n in test_names if n in members]
        if len(test_names) != 96 or not available or (len(available) != 96 and not args.public):
            raise SystemExit(f"{len(available)} of 96 expected images are available.")
        files = [members[row["Image"]] for row in training] + [members[n] for n in available]
        key = hashlib.sha256(repr([(n, archive.getinfo(n).CRC) for n in files]).encode()).hexdigest()[:16]
        features = {}
        for label, model in MODELS.items():
            cache = args.cache / f"{label}-{key}.npz" if args.cache else None
            if cache and cache.exists():
                with np.load(cache) as values:
                    features.update(dict(values))
                continue
            source = str(args.model_root / model.split("/")[1]) if args.model_root else model
            values = extract(archive, files, label, source, None if args.model_root else REVISIONS[label])
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache, **values)
            features.update(values)
    ages = np.array([float(row["Age"]) for row in training])
    models, _ = candidates(features, ages)
    fit = np.arange(len(ages))
    check = np.arange(len(ages), len(ages) + len(available))
    estimates = np.mean([run_model(m[5], ages, fit, check, m[3], m[4]) for m in models], axis=0)
    by_name = dict(zip(available, estimates))
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Image", "Age"])
        writer.writerows((name, f"{by_name.get(name, ages.mean()):.2f}") for name in test_names)
    print(f"CSV complete, {len(available)} actual images, {len(test_names)} rows.", flush=True)


if __name__ == "__main__":
    main()


